# Compatibility Matrix

<!-- Versioned compatibility matrix. -->

**Matrix version:** `0.1.0` · Verified by replaying the conformance corpus (30 cases, 27 pass, 3 unsupported by the reference replay)

Each row states which vendor API version and surface the adapter targets, and
what proves it. "Proof" names the conformance case that would fail if the
contract moved — not a claim, a file you can run.

| Provider | API surface | Vendor API version | Adapter | Proof |
|---|---|---|---|---|
| OpenAI | Chat Completions | `v1` | `providers::openai::OpenAi` | `conformance/transcripts/openai/*.json` |
| OpenAI | Responses (native items, lifecycle and streaming events) | `v1` | `responses::{Response, ResponseStreamEvent, ResponseAccumulator}` (feature `openai-responses`) | `conformance/transcripts/openai_responses/*.json` |
| Anthropic | Messages + streaming | `2023-06-01` | `providers::anthropic::Anthropic` | `conformance/transcripts/anthropic/*.json` |
| Google Gemini | `generateContent` | `v1beta` | `providers::google::Google` | `conformance/transcripts/google/*.json` |
| Mistral | Chat Completions | `v1` | `providers::mistral::Mistral` | `conformance/transcripts/mistral/*.json` |
| Ollama | OpenAI-compatible | `/v1` | `providers::ollama::OllamaOpenAi` | Adapter regressions; no dedicated authoring-corpus case. Native NDJSON cases are not evidence for this surface. |
| Ollama | Native chat | `/api/chat` | `providers::ollama::OllamaChat` | `conformance/transcripts/ollama/native_stream.json` |
| llama.cpp | OpenAI-compatible server | `/v1` | `providers::llama_cpp::LlamaCpp` | `conformance/transcripts/llama_cpp/*.json` |
| vLLM | Chat Completions + reasoning fields | `/v1` (contract source pinned below) | `providers::vllm::Vllm` | `conformance/transcripts/vllm/*.json`, `tests/vllm_provider_tests.rs` (synthetic offline fixtures, not live server verification) |

Schema dialects: JSON Schema **2020-12** for structured output, and the strict
constrained-output subset described in `llmserde-jsonschema`. GBNF output
targets llama.cpp's grammar syntax and is verified by an executable interpreter,
not by inspection.

Drift is checked daily by `scripts/check-vendor-contracts.py` (see the
`vendor-canary` workflow), which opens an issue if a field the decode depends on
disappears from a vendor's published contract.

---

`llmserde-providers` uses three integration modes:

- Typed provider: the backend has its own request/response module with conversion logic.
- Typed compatibility module: the backend is mostly OpenAI-compatible but exposes enough extra fields to justify a small typed wrapper.
- Documented target: the backend is intentionally served through an existing provider module and only needs documentation, examples, and tests.

For caveats that do not fit cleanly into a matrix, see [Backend Quirks](BACKEND_QUIRKS.md).

## Backend Matrix

| Backend | llmserde integration | Feature | Module / type | Default base URL | Notes |
|---|---|---|---|---|---|
| OpenAI | Typed provider | `openai` | `providers::openai::OpenAi` | `https://api.openai.com/v1` | Canonical OpenAI wire format |
| OpenAI Responses | Typed protocol family | `openai-responses` | `responses::*` | `https://api.openai.com/v1` | Native Responses request, output items and stream events; a separate family from Chat, not a `ProviderClient` |
| DeepSeek | Documented OpenAI-compatible target | `openai` | `providers::openai::OpenAi` | `https://api.deepseek.com/v1` | Select a model and check thinking mode before forcing a tool |
| OpenRouter | Documented OpenAI-compatible target | `openai` | `providers::openai::OpenAi` | `https://openrouter.ai/api/v1` | Gateway model IDs are usually `provider/model`; optional gateway headers may be useful |
| Groq | Documented OpenAI-compatible target | `openai` | `providers::openai::OpenAi` | `https://api.groq.com/openai/v1` | Hosted low-latency OpenAI-compatible API |
| xAI | Documented OpenAI-compatible target | `openai` | `providers::openai::OpenAi` | `https://api.x.ai/v1` | Use the `/v1/chat/completions` surface; xAI's separate `/v1/responses` API is outside the crate's current scope |
| Together AI | Documented OpenAI-compatible target | `openai` | `providers::openai::OpenAi` | `https://api.together.ai/v1` | Model IDs stay Together-native; extra runtime knobs can flow through `ChatRequest::extra` |
| Cohere | Documented OpenAI-compatible target | `openai` | `providers::openai::OpenAi` | `https://api.cohere.ai/compatibility/v1` | Compatibility endpoint; not every OpenAI request parameter is supported |
| vLLM | Dedicated compatibility adapter | `openai` | `providers::vllm::Vllm` | `http://localhost:8000/v1` | Native reasoning mapping in both directions; server parameters flow through `ChatRequest::extra` |
| llama.cpp | Typed compatibility module | `openai` | `providers::llama_cpp::LlamaCpp` | `http://localhost:8080/v1` | Typed request extras, stream wrapper, and response timings. Note: there is no separate `llama-cpp` feature — `llama_cpp` is compiled under the `openai` feature. |
| Anthropic | Typed provider | `anthropic` | `providers::anthropic::Anthropic` | `https://api.anthropic.com/v1` | Messages API conversion |
| Google Gemini | Typed provider | `google` | `providers::google::Google` | `https://generativelanguage.googleapis.com` | Signed text and complete function calls require the intact assistant history. Partial arguments and compound media are unsupported. Vertex routing and authentication are separate. |
| Mistral | Typed provider for canonical subset | `mistral` | `providers::mistral::Mistral` | `https://api.mistral.ai/v1` | Text and thinking lists are decoded separately. Retain the original payload for exact continuation. |
| Ollama (OpenAI-compatible) | Dedicated compatibility adapter | `ollama` | `providers::ollama::OllamaOpenAi` | `http://localhost:11434/v1` | Native `reasoning` mapping in both directions; not the native `/api/chat` controls |
| Ollama (native) | Dedicated adapter | `ollama` | `providers::ollama::OllamaChat` | `http://localhost:11434` | `/api/chat`, NDJSON streaming, `think`/`options`/`format`/`keep_alive` |

## Capability Matrix

### Request control support

This table lists the explicit request controls modelled by this crate on each
wire surface.

| Wire surface | Explicit controls |
|---|---|
| Hosted OpenAI Chat Completions | Root `store` boolean |
| Hosted OpenAI Responses | Root `store` boolean |
| OpenRouter Chat Completions | `provider.data_collection` (`"allow"` or `"deny"`), `provider.zdr` boolean |
| Anthropic Messages, Gemini, Mistral, llama.cpp, vLLM | None modelled by this crate |
| Ollama compatible `/v1/chat/completions`, native `/api/chat` | None modelled by this crate on either route |
| Other compatible endpoints, including DeepSeek, Groq, xAI, Together, Cohere and oMLX | None modelled by this crate |

`ProviderMeta::serves_surface(surface)` declares which closed Chat surfaces
a codec serves. It defaults to `false`. Of the built-in markers, only `OpenAi`
opts in, for `OpenAiChat` and `OpenRouterChat`. On either surface both the
surface and `ProviderMeta::supported_controls(surface)` must list each
requested control. The native `ResponseRequest` builders accept only
`OpenAiResponses`. Query `WireSurface::OpenAiResponses.supported_controls()`
for its control fields.

The `with_*_controls` and `checked_*_body` builders return `UnsupportedFeature`
for an unsupported pairing even with empty controls. Use `WireSurface::Other`
for an unspecified endpoint. Both builder families and the closed byte checker
refuse that surface. The [request fixtures](tests/fixtures/wire_controls)
exercise each pairing offline.

### Modeled adapter capabilities

This table describes what `llmserde` models today, not every feature a backend may support outside the crate.

| Backend | Structured output | Tool calling | Streaming | Reasoning fields | Multimodal | Notes |
|---|---|---|---|---|---|---|
| OpenAI | Canonical | Canonical | Canonical chunk types | Canonical `reasoning_content` field when emitted | Canonical content parts | Base model for compatible targets |
| DeepSeek | Canonical via `OpenAi` | Canonical via `OpenAi` | Canonical via `OpenAi` | Canonical via `OpenAi` | Canonical via `OpenAi` | Documented target, no separate module |
| OpenRouter | Canonical via `OpenAi` | Canonical via `OpenAi` | Canonical via `OpenAi` | Depends on routed model behavior | Depends on routed model behavior | Check has_invalid_reasoning_details before continuing an accumulated tool turn |
| Groq | Canonical via `OpenAi` | Canonical via `OpenAi` | Canonical via `OpenAi` | Depends on model behavior | Canonical via `OpenAi` | Keep coverage model-specific |
| xAI | Canonical via `OpenAi` | Canonical via `OpenAi` | Canonical via `OpenAi` | Depends on model behavior and whether you stay on chat completions | Canonical via `OpenAi` | `llmserde` currently targets `/v1/chat/completions`, not xAI's separate Responses API |
| Together AI | Canonical via `OpenAi` | Canonical via `OpenAi` | Canonical via `OpenAi` | Depends on model behavior; provider-specific knobs can ride in `ChatRequest::extra` | Depends on model family | `chat_template_kwargs`, `reasoning`, and `reasoning_effort` are model-specific runtime controls |
| Cohere | Canonical via `OpenAi` | Canonical via `OpenAi` | Canonical via `OpenAi` | Compatibility layer exposes `reasoning_effort`, but accepted values are narrower | Depends on compatibility/model support | `parallel_tool_calls` is not supported on the compatibility endpoint |
| vLLM | Canonical `response_format`; server extras | Canonical tools and tool choice | Native chunks → canonical deltas | Native `reasoning` ↔ canonical `reasoning_content` | Canonical subset; template-dependent | Model/server configuration determines enforcement; no coverage of other APIs |
| llama.cpp | Typed `response_format` normalization | Canonical tools plus typed control flags | Typed stream wrapper -> canonical chunk | Typed `reasoning_format` request control | Canonical OpenAI-style content | Also exposes typed response timings |
| Anthropic | Converted to native Messages schema | Converted to `tool_use` / `tool_result` blocks | Native stream events -> canonical chunks | Canonical `reasoning_content` field | Native image blocks | Most divergent wire format in the crate |
| Google | GenerateContent v1beta responseFormat.text | Converted to `functionCall` / `functionResponse` parts | Native stream events -> canonical chunks | No dedicated typed reasoning controls | Native inline parts | `system_instruction` support |
| Mistral | Canonical subset | Canonical subset | Plain strings and text or thinking lists | Thinking text goes to reasoning_content | Canonical subset | Reference chunks inside thinking are unsupported |
| Ollama (OpenAI-compatible) | Canonical plus `ResponseFormat` | Canonical tools | OpenAI-compatible SSE chunks | Native `reasoning` ↔ canonical `reasoning_content` | Canonical OpenAI-style content | Equal aliases count once; conflicting non-null aliases fail |
| Ollama (native) | `OllamaChatRequest` | Canonical tools; `arguments` re-encoded object<->string both ways | NDJSON lines, one object each, whole tool calls per line | Typed `think` flag | `OllamaChatResponse` with `thinking` | Typed `options`, `format`, `keep_alive`; `{"error":…}` lines surface as `ConvertError::ProviderError` |

For streaming, the recommended pipeline is:

```text
SseFrameParser + SseEventAssembler
  -> GenericStreamDecoder
  -> ChatStreamChunk (delta-only canonical output)
  -> StreamAccumulator
  -> ChatResponse
```

### Declared streaming semantics

`GenericStreamDecoder` produces delta-only output whatever a provider sends,
which means it has to be *told* what each provider sends. Both properties are
declared on `FromProviderStreamEvent` rather than inferred from the payload —
inferring is what produces silently-wrong text, because a legitimate repeat
looks exactly like a resend.

| Provider | `text_semantics()` | `tool_call_semantics()` |
|---|---|---|
| OpenAI, Ollama (OpenAI-compatible), Mistral, llama.cpp, vLLM | `Delta` | `Fragmented` |
| Anthropic | `Delta` | `Fragmented` |
| Google Gemini | `Delta` | `Complete` (each supported function call carries its arguments together) |
| Ollama (native `/api/chat`) | `Delta` | `Complete` |

Gemini was declared `Snapshot` here on the reasoning that each chunk is a whole
`GenerateContentResponse`. The envelope repeats; the text inside it does not.
Google's own SDKs concatenate — `python-genai` prints `chunk.text` with
`end=''` — so differencing dropped any chunk identical to the one before, and a
model emitting `"ha"` twice returned `"ha"`. `Snapshot` remains supported for
gateways that genuinely behave that way.

The opt-in harnesses in `tests/ollama_live_tests.rs`, `tests/ollama_model_matrix_tests.rs` and `tests/openai_hosted_compatible_live_tests.rs` can exercise configured local and hosted endpoints. Ordinary test runs skip them. A deployment result needs a dated execution identifying the server, model and source revisions. The [surface registry](conformance/provider-registry.json) lists the recorded observations. Long-running provider stress workloads live in `benches/live_stress.rs`.

## OpenAI-Compatible Targets

### Gemini continuation

The [GenerateContent signature guide](https://ai.google.dev/gemini-api/docs/thought-signatures?generate-content=true)
requires exact signatures on supported tool turns. Keep the complete assistant
message, including `google_parts` and `google_call_ids`. Consume the full stream
before replay. A signature can arrive on an empty final text Part. Supply a
matching `name` and `tool_call_id` on each tool result, in call order.
Native signatures are opaque. Their authenticity and the completeness of the
conversation cannot be checked locally. Explicit request-level `cacheControl`,
`cache_control` and `store` are rejected because these settings cannot be sent
through this adapter.

### DeepSeek

Use the OpenAI provider types and point your HTTP client at `https://api.deepseek.com/v1`.

```rust
use llmserde_providers::convert::{IntoProviderRequest, ProviderMeta};
use llmserde_providers::providers::openai::OpenAi;
use llmserde_providers::types::{ChatRequest, Content, Message, Role};

let request = ChatRequest {
    model: "YOUR_DEEPSEEK_MODEL".into(),
    messages: vec![Message {
        role: Role::User,
        content: Content::Text("Say hello".into()),
        ..Default::default()
    }],
    ..Default::default()
};

let native = OpenAi::into_provider_request(&request).expect("supported request");
let base_url = "https://api.deepseek.com/v1";
let path = OpenAi::chat_completions_path();
let body = serde_json::to_string(&native).unwrap();
```

[DeepSeek tool choice](https://api-docs.deepseek.com/api/create-chat-completion/)
requires non-thinking mode for a named or required function. Set
`request.extra.insert("thinking".into(), serde_json::json!({"type":"disabled"}))`
on a mutable request before conversion when you need that behavior.

### OpenRouter

Use the OpenAI provider types and point your HTTP client at `https://openrouter.ai/api/v1`. Choose a current gateway-prefixed model. Set `provider.require_parameters` to true to limit routing to providers supporting the requested controls. Optional `HTTP-Referer` and `X-OpenRouter-Title` headers identify the application.

### Groq

Use the OpenAI provider types and point your HTTP client at `https://api.groq.com/openai/v1`. Keep smoke tests model-specific because JSON mode and tool-calling behavior remain model-dependent even behind the compatible gateway.

### xAI

Use the OpenAI provider types and point your HTTP client at `https://api.x.ai/v1`. xAI documents OpenAI REST compatibility on `/v1/chat/completions`; this crate currently models that chat-completions surface, not xAI's separate `/v1/responses` API.

For both [Groq](https://console.groq.com/docs/api-reference) and
[xAI Chat](https://docs.grok.com/developers/rest-api-reference/inference/chat-completions),
use `max_completion_tokens` via extras and leave `max_tokens` unset.

### Together AI

Use the OpenAI provider types and point your HTTP client at `https://api.together.ai/v1`. Keep model IDs Together-native, and pass Together-specific runtime keys such as `chat_template_kwargs`, `reasoning`, or `reasoning_effort` through `ChatRequest::extra` when a specific model needs them.

### Cohere

Use the OpenAI provider types and point your HTTP client at `https://api.cohere.ai/compatibility/v1`. Treat the compatibility endpoint as a common subset: not every OpenAI request field is supported, `reasoning_effort` is currently limited to `none` and `high`, and `parallel_tool_calls` is unsupported. The [supported parameter list](https://docs.cohere.com/docs/compatibility-api) includes `tools` and omits `tool_choice`. Allow a text answer.

### vLLM

Use `providers::vllm::Vllm` for `/v1/chat/completions`, under the existing
`openai` feature; there is no separate `vllm` feature. Its default server URL is
`http://localhost:8000/v1`. Canonical `response_format`, tools and tool choice
keep their OpenAI-shaped encoding. vLLM-specific controls pass through
`ChatRequest::extra`; support still depends on your server, model and template.

```rust
use llmserde_providers::convert::IntoProviderRequest;
use llmserde_providers::providers::vllm::Vllm;
use llmserde_providers::types::{ChatRequest, Content, Message, Role};
use serde_json::json;

let mut request = ChatRequest {
    model: "Qwen/Qwen3-Coder-30B-A3B-Instruct".into(),
    messages: vec![Message {
        role: Role::User,
        content: Content::Text("Reply with ok".into()),
        ..Default::default()
    }],
    ..Default::default()
};
request.extra.insert("top_k".into(), json!(40));
request.extra.insert("structured_outputs".into(), json!({"choice": ["ok"]}));

let native = Vllm::into_provider_request(&request).unwrap();
let base_url = "http://localhost:8000/v1";
let body = serde_json::to_string(&native).unwrap();
```

The [vLLM reasoning contract](https://docs.vllm.ai/en/latest/features/reasoning_outputs/)
renamed `reasoning_content` to `reasoning`. This adapter maps native
`message.reasoning` and `delta.reasoning` to canonical `reasoning_content`,
retaining the original `reasoning` JSON in the message/delta `extra` map.
The legacy spelling is also accepted. Equal non-null strings map once; unequal
strings and malformed reasoning values are rejected, while null/absent fields
supply no text. Outgoing messages emit `reasoning`; conflicting retained native
extras also fail. Clear a received message's retained `extra["reasoning"]` when
editing or removing its canonical reasoning.

Converted response/chunk extras are inspectable, but `StreamAccumulator` only
assembles modeled fields—it does not archive arbitrary native metadata. Retain
wire JSON/events separately when that evidence matters. Conversion does not
validate tool arguments or certify output. Other vLLM endpoints are outside this
adapter's scope.

Initial implementation reviewed vLLM source revision
[`d1f63f2af98540082473cfa4aed3e55eb21dce8b`](https://github.com/vllm-project/vllm/tree/d1f63f2af98540082473cfa4aed3e55eb21dce8b):
[`chat_completion/protocol.py`](https://github.com/vllm-project/vllm/blob/d1f63f2af98540082473cfa4aed3e55eb21dce8b/vllm/entrypoints/openai/chat_completion/protocol.py),
[`generate/base/protocol.py`](https://github.com/vllm-project/vllm/blob/d1f63f2af98540082473cfa4aed3e55eb21dce8b/vllm/entrypoints/generate/base/protocol.py), and
[`chat_utils.py`](https://github.com/vllm-project/vllm/blob/d1f63f2af98540082473cfa4aed3e55eb21dce8b/vllm/entrypoints/chat_utils.py).
Offline conversion/stream tests and synthetic conformance cases exercise this
contract; they are not a live vLLM server or model compatibility claim.

## llama.cpp Extras

`providers::llama_cpp::LlamaCpp` exists because llama.cpp exposes useful additions on top of the OpenAI-compatible chat endpoint:

> **Feature note:** `providers::llama_cpp` is gated behind the `openai` feature.
> Enable it with `--features openai` or `--features all-providers`.
> There is no separate `llama-cpp` feature flag.

- `chat_template_kwargs`
- `reasoning_format`
- `thinking_forced_open`
- `parse_tool_calls`
- `parallel_tool_calls`
- `timings_per_token` request flag
- `timings` in typed responses

Use `LlamaCppRequest` when you need these fields, and `LlamaCppChatResponse` when you want typed access to timing metadata before converting back to canonical `ChatResponse`.
