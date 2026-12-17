# Provider Selection Guide

`llmserde` starts from one canonical `ChatRequest` and only widens the provider surface when a backend exposes recurring extras that are worth typing.

## Pick The Smallest Surface

| Target | Use | Why |
|---|---|---|
| OpenAI and selected compatible Chat routes | `providers::openai::OpenAi` | A starting point for documented request/response shapes, not universal feature or continuation compatibility. Evaluate each endpoint/model combination. |
| vLLM | `providers::vllm::Vllm` | Normalizes native `reasoning`, checks alias conflicts, and emits the native spelling in request history. Server-specific knobs can ride in `ChatRequest::extra`. |
| llama.cpp | `providers::llama_cpp::LlamaCpp` when you need typed extras | llama.cpp adds recurring request and response fields such as `chat_template_kwargs`, `reasoning_format`, and typed timings. |
| Ollama (OpenAI-compatible) | `providers::ollama::OllamaOpenAi` | `/v1/chat/completions`; maps native `reasoning` to the canonical channel and back for assistant history. SSE evidence is separate from native NDJSON. |
| Ollama (native) | `providers::ollama::OllamaChat` | `/api/chat`, with typed `think`, `options`, `format` and `keep_alive`. |
| Anthropic, Google, Mistral native surface | Their typed provider modules | Their wire formats or semantics diverge enough that pretending they are OpenAI-shaped loses information. |

## One Canonical Request

For hosted OpenAI-compatible APIs and local vLLM, the starting point is the same canonical request:

```rust
use llmserde_providers::convert::IntoProviderRequest;
use llmserde_providers::providers::openai::OpenAi;
use llmserde_providers::types::{ChatRequest, Content, Message, ResponseFormat, Role};

let request = ChatRequest {
    model: "YOUR_MODEL".into(),
    messages: vec![Message {
        role: Role::User,
        content: Content::Text(
            "Return a JSON object with exactly two fields: backend and status.".into(),
        ),
        ..Default::default()
    }],
    temperature: Some(0.0),
    max_tokens: Some(256),
    response_format: Some(ResponseFormat::JsonObject),
    ..Default::default()
};

let native = OpenAi::into_provider_request(&request).expect("supported request");
let body = serde_json::to_string(&native).unwrap();
```

These are candidate Chat routes for this request shape, not a live support matrix.
Schema enforcement, reasoning and tool continuation need route-specific evidence:

| Backend | Base URL | Extra HTTP notes |
|---|---|---|
| OpenAI | `https://api.openai.com/v1` | Standard Bearer auth |
| DeepSeek | `https://api.deepseek.com/v1` | Standard Bearer auth |
| OpenRouter | `https://openrouter.ai/api/v1` | Optional `HTTP-Referer` and `X-OpenRouter-Title` headers |
| Groq | `https://api.groq.com/openai/v1` | Standard Bearer auth |
| xAI | `https://api.x.ai/v1` | Stay on `/chat/completions`; xAI's `/responses` API is separate |
| Together AI | `https://api.together.ai/v1` | Model IDs stay Together-native |
| Cohere compatibility API | `https://api.cohere.ai/compatibility/v1` | Treat it as a subset; unsupported OpenAI fields are rejected |
| vLLM | `http://localhost:8000/v1` | Use `Vllm`, not the generic marker, for its reasoning mapping |

## One Canonical Stream Pipeline

When the backend streams over SSE, keep the composition the same across providers:

```rust,ignore
let mut parser = SseFrameParser::with_capacity(4096);
let mut assembler = SseEventAssembler::new();
let mut decoder = GenericStreamDecoder::<Provider>::new();
let mut accumulator = StreamAccumulator::new();

parser.push(bytes_as_str);
parser.drain_assembled(&mut assembler, |event| {
    if let Some(chunk) = decoder.decode_data(&event.data, event.event_type.as_deref())? {
        accumulator.push(&chunk);
    }
});
```

Use this pipeline when you need canonical deltas and a final `ChatResponse`.
Do not build transcript repair, heartbeat logic, or UI stream-state handling into the provider layer.

## When `ChatRequest::extra` Is Enough

If the backend is still OpenAI-compatible and the extra knobs are occasional rather than structural, keep using `OpenAi` and add the backend-specific keys to `ChatRequest::extra`.

```rust
use serde_json::json;

let mut request = request;
request.extra.insert("top_k".into(), json!(40));
request.extra.insert("reasoning_effort".into(), json!("high"));
```

This is the right fit for cases such as:

1. vLLM sampling or parser options, with the `Vllm` codec for native reasoning.
2. Together AI runtime keys such as `chat_template_kwargs` or `reasoning_effort`.
3. Gateway-specific vendor knobs that do not justify a typed wrapper.

## When To Switch To `LlamaCpp`

Use `providers::llama_cpp::LlamaCpp` when the request or response repeatedly depends on llama.cpp-specific fields.

```rust
use llmserde_providers::convert::IntoProviderRequest;
use llmserde_providers::providers::llama_cpp::LlamaCpp;
use serde_json::json;

let mut request = request.clone();
request.extra.insert(
    "chat_template_kwargs".into(),
    json!({"enable_thinking": false}),
);
request.extra.insert("timings_per_token".into(), json!(true));

let native = LlamaCpp::into_provider_request(&request);
```

Reach for `LlamaCpp` when you care about:

1. `chat_template_kwargs`
2. `reasoning_format`
3. `parse_tool_calls`
4. `parallel_tool_calls`
5. typed timing metadata in responses

## Which Ollama Adapter

Ollama exposes two different APIs, and the crate has one adapter for each
rather than a single type that mixes them.

Use **`OllamaOpenAi`** when you are simply talking to a local model through the
OpenAI-compatible surface. It targets `/v1/chat/completions`, takes the
canonical request, and streams SSE. It maps Ollama's `reasoning` into canonical
`reasoning_content` and emits `reasoning` for assistant history. Conflicting
non-null aliases fail rather than silently selecting a value. Clear retained
`extra["reasoning"]` before editing or removing canonical reasoning. Native
`think`, `options`, `format` and `keep_alive` belong to the separate native API.

Use **`OllamaChat`** when you need the local runtime controls. It targets the
native `/api/chat`, streams NDJSON rather than SSE, and is where `think`,
`options`, `format` and `keep_alive` actually live.

```rust
use llmserde_providers::convert::IntoProviderRequest;
use llmserde_providers::providers::ollama::{OllamaChat, OllamaChatRequest, OllamaOptions};

let mut native: OllamaChatRequest = OllamaChat::into_provider_request(&request)?;
native.think = Some(false);
native.options = Some(OllamaOptions {
    temperature: Some(0.1),
    num_ctx: Some(4096),
    ..OllamaOptions::default()
});
# Ok::<(), llmserde_providers::convert::ConvertError>(())
```

Neither is the right choice for a hosted OpenAI-compatible gateway — use
`providers::openai::OpenAi` with the gateway's base URL for that.

## Example Entry Points

Hosted OpenAI-compatible examples:

1. `cargo run --example deepseek_openai_compatible`
2. `cargo run --example openrouter_openai_compatible`
3. `cargo run --example groq_openai_compatible`
4. `cargo run --example xai_openai_compatible`
5. `cargo run --example together_openai_compatible`
6. `cargo run --example cohere_openai_compatible`

Local OpenAI-compatible and typed compatibility examples:

1. `cargo run --example vllm_openai_compatible`
2. `cargo run --example llama_cpp_compat`
3. `cargo run --example qwen3_schemas --features "ollama,schema"`

## Rule Of Thumb

1. Start with `ChatRequest`.
2. Use `OpenAi` for hosted gateways and simple local OpenAI-compatible servers.
3. Add backend-specific keys to `ChatRequest::extra` before inventing a new typed wrapper.
4. Use `GenericStreamDecoder` + `StreamAccumulator` for streaming; treat `ChatStreamChunk` as delta-only canonical output.
5. Switch to `LlamaCpp` or `Ollama` only when their typed extras are part of the behavior you actually need.

## OpenRouter stream errors

The existing `OpenAi` codec recognizes the documented top-level error object
combined with an `error` finish reason in a Chat stream. It returns
`ConvertError::ProviderError`, retaining at most 128 bytes of string error code
and 4096 bytes of message at UTF-8 boundaries. The generic decoder latches
failure; a later success event or `[DONE]` cannot clear it. This is diagnostic
handling, not broader reasoning, routing or continuation compatibility.

`tests/openrouter_errors.rs` uses synthetic cases derived from
[OpenRouter's streaming contract](https://openrouter.ai/docs/api_reference/streaming),
reviewed 2026-10-09. It also checks the content-free usage frame repeating a
normal finish reason. Error cases remain regression tests: corpus format v1
does not represent expected decoder failures. HTTP and byte-framing checks
belong to client, not a new adapter or transport here.
