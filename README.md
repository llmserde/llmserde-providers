# llmserde-providers

Use one Rust `ChatRequest` with different model providers. This crate converts
requests to each provider’s format and decodes replies and stream events into
shared Rust types. OpenAI Responses has its own request and event types.

[Pick an adapter](PROVIDER_SELECTION.md) · [Check compatibility](COMPATIBILITY.md) · [Try the LLMSerde parser](https://llmserde.org/#try)

## Install

In a Rust project, add the [published crate](https://crates.io/crates/llmserde-providers/0.1.0).

```sh
cargo add 'llmserde-providers@=0.1.0'
```

Save this as `src/main.rs` and run `cargo run`. It builds and prints an OpenAI
Chat Completions request locally. No API key is needed.

```rust
use llmserde_providers::{convert::IntoProviderRequest, providers::openai::OpenAi};
use llmserde_providers::types::{ChatRequest, Content, Message, Role};

fn main() {
    let mut request = ChatRequest { model: "example".into(), ..Default::default() };
    let content = Content::Text("Hello".into());
    request.messages.push(Message { role: Role::User, content, ..Default::default() });
    let body = OpenAi::into_provider_request(&request).unwrap();
    println!("{body:?}");
}
```

[API documentation](https://docs.rs/llmserde-providers/0.1.0/llmserde_providers/) · [LLMSerde quickstarts](https://llmserde.org/getting-started.html)

## Scope

Use [llmserde-client](https://github.com/llmserde/llmserde-client) or your own
HTTP client for authentication and transport. To parse JSON from the model’s
answer, pass the completed text to [llmserde](https://github.com/llmserde/llmserde).
Your application manages conversation history, retries and tool execution.

A proprietary runtime also uses these adapters. [The contribution rules](SCOPE.md)
keep runtime dependencies and application policy out of this crate.

## Implemented adapter surfaces

The [compatibility matrix](COMPATIBILITY.md#modeled-adapter-capabilities)
lists request, tool, streaming and multimodal capabilities by adapter.
The [support policy](https://github.com/llmserde/llmserde/blob/main/docs/SUPPORT.md)
distinguishes implemented codecs from tested deployments. The initial release
prioritizes OpenAI Chat, OpenAI Responses and Anthropic.

- Choose a [Cargo feature](#cargo-features) for native APIs.
- For vLLM, llama.cpp and [OpenAI-compatible gateways](#openai-compatible-gateways),
  start with the default `openai` feature.
- For cross-provider tests, [run the conformance cases](#conformance-cases).

### Before continuing a turn

Check the final stop reason, refusals and stream errors before using a reply.

- [Gemini GenerateContent](https://ai.google.dev/api/generate-content) uses
  `generationConfig.responseFormat.text` for JSON output. Blocked prompts
  fail conversion. Filtered candidates retain a filter stop reason. Inspect
  safety ratings on the original choices or events before accumulation.
- [Mistral Chat](https://docs.mistral.ai/inference/conversations/reasoning)
  can mix thinking and answer text in a single event. Parse only the answer.
  Save the native frames for exact replay of annotated thinking blocks.
- [OpenRouter Chat](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens)
  uses ordered reasoning details. Check
  `has_invalid_reasoning_details(choice_index)` before consuming a stream.
  Qwen's opaque continuation has its own check,
  `has_invalid_encrypted_content(choice_index)`. If either applicable check
  fails, stop and inspect the original frames.
- Anthropic Messages accepts schema and effort in one `output_config`.
  Specify the format in one place. Competing definitions fail conversion.

## Conformance cases

The [shared corpus](conformance/README.md) pairs provider payloads with expected
results derived from vendor contracts. Run the reference decoder with Python
3.10 or later from this repository. It needs no Rust build or provider account.

```sh
python3 conformance/examples/replay.py
```

Check the number of unsupported cases alongside the passing count. To test
your own decoder, use the [case schema](conformance/case.schema.json),
[hashed index](conformance/index.json) and [replay example](conformance/examples/replay.py).
The [standalone distribution](https://github.com/llmserde/llmserde-conformance)
includes the cases and build provenance. [Contribute new cases here](CONTRIBUTING.md).

## OpenAI-compatible gateways

oMLX Chat also reuses `providers::openai::OpenAi`; it does not need vLLM's
reasoning-field conversion. Message `content` may be absent or null; both decode
to `Content::None`, while malformed values remain errors. Canonical encoding
emits null and does not preserve original field presence. Keep the original
payload for that purpose. The [oMLX integration guide](https://github.com/llmserde/llmserde-client/blob/main/docs/OMLX.md)
identifies source-derived wire and loopback evidence separately from live
deployment verification (not run). No HTTP or oMLX dependency enters this crate.

For these Chat endpoints, use `providers::openai::OpenAi` and set the base URL in your HTTP client.

| Target | Endpoint | Notes |
|---|---|---|
| DeepSeek | `https://api.deepseek.com/v1` | Compatible Chat endpoint; provider/model-specific differences apply |
| OpenRouter | `https://openrouter.ai/api/v1` | Model IDs usually `provider/model` |
| Groq | `https://api.groq.com/openai/v1` | Low-latency inference |
| xAI | `https://api.x.ai/v1` | Grok models |
| Together AI | `https://api.together.ai/v1` | Extra knobs via `ChatRequest::extra` |
| Cohere | `https://api.cohere.ai/compatibility/v1` | Subset of OpenAI parameters |

vLLM has a dedicated `providers::vllm::Vllm` adapter under `openai`, with
`http://localhost:8000/v1` as its default URL. It shares the Chat Completions
shape but maps native `message.reasoning` and `delta.reasoning` into canonical
`reasoning_content`, so reasoning reaches callers and the stream accumulator.
Outgoing message history uses vLLM's current `reasoning` spelling. Legacy
`reasoning_content` is accepted on input; conflicting values fail explicitly.
Server controls such as `top_k`, `chat_template_kwargs`, `include_reasoning` and
`structured_outputs` still pass through `ChatRequest::extra`.

Native extras remain inspectable in converted responses/chunks. An accumulated
response is not a complete native transcript: capture original JSON/events for
wire replay. This is a tested Chat Completions adapter, not coverage of all vLLM
APIs, models or templates. See [the vLLM contract and example](COMPATIBILITY.md#vllm).

## Conversion flow

```text
ChatRequest ──→ IntoProviderRequest  ──→ provider-native JSON ──→ HTTP
HTTP        ──→ provider-native JSON ──→ FromProviderResponse ──→ ChatResponse
SSE bytes    ──→ llmserde::SseFrameParser + SseEventAssembler
             ──→ GenericStreamDecoder ──→ ChatStreamChunk (delta-only)
             ──→ StreamAccumulator ──→ ChatResponse
```

The low-level traits (`IntoProviderRequest`, `FromProviderResponse`,
`FromProviderStreamEvent`, `ProviderMeta`) are in `llmserde_providers::convert`.
The stream pipeline lives in `llmserde_providers::stream`.

## Checking request controls on the final body

Use `WireSurface::checked_chat_body` or `WireSurface::checked_response_body`
to apply controls and obtain the exact bytes that passed the check. The
supported controls are root `store` on hosted OpenAI Chat and Responses, and
`provider.data_collection` and `provider.zdr` on OpenRouter Chat.

```rust
use llmserde_providers::{ConvertError, IntoProviderRequest, providers::openai::OpenAi, types::ChatRequest};
use llmserde_providers::wire_controls::{DataCollection, WireControls, WireSurface};

fn openrouter_body(
    request: &ChatRequest,
    bound_model: &str,
) -> Result<Vec<u8>, ConvertError> {
    let surface = WireSurface::OpenRouterChat;
    let required = WireControls::default()
        .with_data_collection(DataCollection::Deny)
        .with_zdr(true);
    let native = OpenAi::into_provider_request(request)?;
    surface.checked_chat_body::<OpenAi>(&native, required, Some(bound_model))
}
```

The deployment selects the surface for its actual destination and sends the
returned bytes on each attempt. The closed check does not interpret the meaning
of a model identifier on any surface. The deployment pins it with
`check_request_for_model` or the checked builder's `model_pin`.

The checker requires 1–128 bytes for the decoded `model`. On OpenRouter
Chat it accepts exactly `author/slug`, each segment matching ASCII
`[a-z0-9]+([._-][a-z0-9]+)*`, with author distinct from `openrouter`. On the hosted
OpenAI surfaces it accepts visible ASCII (`0x21..=0x7E`) except `"`, `\`,
`?`, `#` and `%`. A colon is allowed in a fine-tuned identifier.

For further edits, the lower-level `with_chat_controls` and
`with_response_controls` builders expose the native serialization. Serialize
directly to bytes and call `check_request` or `check_request_for_model` on the
final buffer. The Chat builder refuses an existing root `store` or `provider`
when applying a control at that key. Other flattened fields can still collide,
and an intermediate JSON value can erase evidence of those duplicates.
The check refuses duplicates, unlisted fields, and missing or differing
required values. With no requirements, it checks only the closed shape and
types of any controls present. See the
[surface matrix](COMPATIBILITY.md#request-control-support) and the
[request allowlist](src/wire_controls/mod.rs).

## Streaming contract

- `ChatStreamChunk` emitted by the stream layer is canonical **delta-only** output.
- `FromProviderStreamEvent` stays single-event and stateless.
- `GenericStreamDecoder` is the stateful normalization layer. Each provider *declares* whether its text arrives as increments or as full-so-far snapshots (`FromProviderStreamEvent::text_semantics`) and whether its tool calls arrive fragmented or whole (`tool_call_semantics`); the decoder is what acts on those declarations. Nothing is inferred from the payload.
- `reasoning_content` is the canonical reasoning surface. Provider transcript blocks such as `thinking`, `redacted_thinking`, and signatures are not promoted to separate canonical content types.
- `Role::Tool` plus canonical `ToolCall` remains the only tool-call/result surface. Transcript/event UIs belong downstream.
- Anthropic server-tool blocks and results remain native protocol data, distinct from caller `tool_calls`. Provider errors return bounded diagnostics; a failed generic decoder cannot resume or become complete.
- Metadata-only deltas, including OpenAI refusals, remain observable chunks. Delta decoding retains tool identity but does not retain generated text, reasoning, or argument history; accumulation remains the caller's explicit choice. Contradictory IDs at one tool index and Anthropic argument deltas without an identified start are rejected. Native Anthropic blocks cannot be replaced or mutated after closing, and Responses lifecycle snapshots must retain response identity and agree with their terminal event. These checks do not constitute full provider state-machine validation.

## Tool calling

```rust
use llmserde_providers::types::{
    ChatRequest, Content, FunctionDef, Message, Role, ToolChoice, ToolChoiceMode,
    ToolDefinition, ToolType,
};
use serde_json::json;

let request = ChatRequest {
    model: "gpt-4o".into(),
    messages: vec![Message {
        role: Role::User,
        content: Content::Text("What's the weather in Paris?".into()),
        ..Default::default()
    }],
    tools: vec![ToolDefinition {
        r#type: ToolType::Function,
        function: FunctionDef {
            name: "get_weather".into(),
            description: Some("Get current weather for a city".into()),
            parameters: json!({"type": "object", "properties": {"city": {"type": "string"}}}),
            strict: false,
        },
    }],
    tool_choice: Some(ToolChoice::Mode(ToolChoiceMode::Auto)),
    ..Default::default()
};
```

Use `Role::Tool` for ordinary client tool results. For continuation, keep the
returned assistant message and its provider metadata intact. For Gemini, return
each result with the matching call ID and name in call order. For native Ollama,
preserve the recorded IDs so the adapter can distinguish them from local
fallbacks. Keep these provider-specific extras out of unrelated requests.
Anthropic asynchronous `tool_result` extensions round-trip as opaque native
blocks. The application manages the wait tool and lifecycle.

### Anthropic native tools and replay

Use `providers::anthropic::set_anthropic_tools(&mut request, tools)` or the
explicit `request.extra["anthropic_tools"]` array for native tool definitions,
including versioned server tools. Conversion appends these to canonical function
definitions in a single wire `tools` array. `extra["tools"]` is rejected to avoid
a duplicate wire key. Native definitions are protocol configuration; llmserde
does not execute tools or establish provider-side enforcement.

Anthropic response conversion captures the original parsed content array as
`message.extra["anthropic_content"]`, including server-tool/result blocks,
citations, signatures and unknown block fields. Native `AnthropicResponse`
serialization also retains original block JSON while its typed content is
unchanged. Editing native typed content selects the edited representation;
unknown fields absent from that representation are then outside its preservation
scope. These guarantees concern JSON values, not original wire bytes.

The canonical snapshot is the **authoritative replay source** when present.
Before editing canonical text or caller-tool fields, clone the message if you
need its original evidence and call
`providers::anthropic::clear_anthropic_content(&mut message)`. This explicitly
discards the native snapshot and related incomplete/unapplied evidence so replay
uses the canonical fields instead.

Stream chunks carry the parsed event at `delta.extra["anthropic_event"]`.
`StreamAccumulator` assembles indexed native blocks into `anthropic_content`;
server arguments never enter caller `tool_calls`. The decoder retains only block
classification/identity, while explicit accumulation retains generated content.
Malformed or partial native input and effects that cannot be applied retain
`anthropic_partial_blocks` / `anthropic_unapplied_events` evidence and mark
`anthropic_content_incomplete`; replay refuses that reconstruction. Receipt of a
terminal event does not prove complete native reconstruction or model success.
`StreamAccumulator` also concatenates refusal text into `message.extra["refusal"]`.
Other provider extras remain observable on chunks; no generic merge semantics or
universal no-loss claim is implied for accumulated responses.

## Structured output with JSON Schemas

Enable the `schema` feature to generate `ResponseFormat::JsonSchema` from Rust types:

```toml
llmserde-providers = { version = "=0.1.0", features = ["all-providers", "schema"] }
```

```rust
use llmserde_providers::schema::{
    attach_guided_grammar, attach_guided_json, structured_output_for, GrammarMode,
};
use llmserde_providers::types::ChatRequest;
use schemars::JsonSchema;
use serde::Deserialize;

#[derive(Deserialize, JsonSchema)]
struct Sentiment { label: String, confidence: f64 }

// `strict` requests provider enforcement of the emitted schema. Normalization
// may strengthen or weaken the original constraints; validate against the
// original application schema separately.
let format = structured_output_for::<Sentiment>("sentiment", Some("Classify sentiment"), true)?;

let mut request = ChatRequest {
    response_format: Some(format),
    ..ChatRequest::default()
};
attach_guided_json(&mut request)?;            // legacy guided_json; check server/version support
let compiled = attach_guided_grammar(&mut request, GrammarMode::Approximate)?;
// Inspect compiled.map(|output| output.issues); approximation is explicit.
# Ok::<(), Box<dyn std::error::Error>>(())
```

`attach_guided_json` and `attach_guided_grammar` intentionally retain their
legacy wire keys for older compatible backends. [vLLM removed those keys in
v0.12.0](https://docs.vllm.ai/en/stable/features/structured_outputs/); current
requests use `response_format` or nested `structured_outputs.json` /
`structured_outputs.grammar` in `ChatRequest::extra`. These helpers do not migrate
requests automatically. Choose the server-supported schema/grammar form and
keep your original schema for local instance validation.

For example, making an optional property required excludes objects that the
original schema allowed. A provider can enforce the emitted schema perfectly
even when the two schemas differ.

## Cargo features

OpenAI Chat is enabled by default. To build only the Anthropic adapter,
use this dependency entry in `Cargo.toml`.

```toml
llmserde-providers = { version = "=0.1.0", default-features = false, features = ["anthropic"] }
```

| Feature | Adds |
|---|---|
| `openai` | OpenAI types + llama.cpp and vLLM compatibility modules (default) |
| `anthropic` | Anthropic Messages API adapter |
| `google` | Gemini generateContent adapter (Vertex routing and credentials are separate) |
| `mistral` | Mistral La Plateforme adapter |
| `ollama` | Ollama adapters: `OllamaOpenAi` (`/v1`) and `OllamaChat` (native `/api/chat`) |
| `openai-responses` | OpenAI Responses API adapter, a separate protocol family from Chat Completions |
| `all-providers` | All six provider feature groups (`openai` also exposes llama.cpp and vLLM) |
| `schema` | `structured_output_for<T>()` via `schemars` + `llmserde-jsonschema` |

MSRV: **1.88**

## Stability policy

Provider APIs gain fields continuously. Two mechanisms keep that from forcing a
major version every time a vendor ships something.

**Retention depends on the path.** Many native response types have a
`#[serde(flatten)] extra` map. Some enums preserve unknown values as JSON.
Canonical conversion and stream accumulation retain selected fields. For
example, Gemini's service tier remains in native usage and the canonical
view contains the token counts. See [retention by path](PROVIDER_MAINTENANCE.md#preservation-depends-on-the-path)
for the scope of each guarantee.

```rust
# use llmserde_providers::types::ChatResponse;
# let response = ChatResponse::default();
if let Some(tier) = response.extra.get("service_tier") {
    // available without waiting for this crate to model it
}
```

**Types are marked by direction of use.**

| Direction | Marked | Why |
|---|---|---|
| **Every enum** | `#[non_exhaustive]` | Each models a vendor-owned vocabulary that gains variants; costs a wildcard match arm and nothing on construction |
| **Received structs** — responses, streaming chunks, usage, provider-native response bodies | `#[non_exhaustive]` | New fields arrive without warning; adding them must not be a breaking change |
| **Errors** — `ConvertError`, `StreamError` | `#[non_exhaustive]` | New failure modes must not be a breaking change |
| **Constructed structs** — `ChatRequest`, `Message`, `ToolDefinition`, provider request bodies | exhaustive | You build these; struct literals and `..Default::default()` keep working |

`tests/type_policy.rs` enforces this by reading the crate's own source, so a new
public type fails the suite until it is classified. See [provider maintenance](PROVIDER_MAINTENANCE.md) for the review process.

`#[non_exhaustive]` on a struct means you cannot build it with a struct literal
from outside the crate. Every affected type has a constructor covering the
fields providers always supply, with the optional ones assigned afterwards:

```rust
use llmserde_providers::types::{ChatResponse, Choice, Message, Role, Content, TokenUsage};

let mut response = ChatResponse::new(
    "gpt-4o-mini",
    vec![Choice::new(0, Message {
        role: Role::Assistant,
        content: Content::Text("hi".to_owned()),
        ..Message::default()
    })],
);
response.id = Some("resp_1".to_owned());
response.usage = Some(TokenUsage::new(2, 3, 5));
```

For streaming: `ChatStreamChunk::new`, `StreamChoice::new`,
`StreamDelta::text`, `StreamToolCallDelta::new`, and `Default` on every delta
type. Provider-native bodies deserialize as usual — `serde_json::from_value` is
unaffected by `#[non_exhaustive]`.

On enums, `#[non_exhaustive]` only requires a wildcard arm when you match; you
can still construct any variant. Match `FinishReason` and the provider stream
event enums with a `_ =>` arm.

## Reference docs

- [Compatibility Matrix](COMPATIBILITY.md)
- [Backend Quirks](BACKEND_QUIRKS.md)
- [Keeping up with providers](PROVIDER_MAINTENANCE.md) — the vendor canary, the drift report, and the type policy
- [Provider Selection Guide](PROVIDER_SELECTION.md)
- [Architecture](https://github.com/llmserde/llmserde/blob/main/docs/ARCHITECTURE.md)
- [Benchmarks](https://github.com/llmserde/llmserde/blob/main/docs/BENCHMARKS.md)

## Contributing and security

[Contributing](CONTRIBUTING.md) covers running tests, reporting a decoding
difference and submitting a case. Ask questions at [hello@llmserde.org](mailto:hello@llmserde.org).
Report suspected vulnerabilities [privately](SECURITY.md) to [security@llmserde.org](mailto:security@llmserde.org).

### Package test scope

The crate archive includes offline provider, wire-contract, and conformance
tests. Four live endpoint harnesses (`ollama_live_tests`,
`openai_compatible_live_tests`, `ollama_model_matrix_tests`, and
`openai_hosted_compatible_live_tests`) remain in the source repository and source
CI only. The [hosted completion controls](tests/hosted_completion.rs)
exercise the same reply checks in the packaged crate using synthetic JSON.
They need no credentials or network. A passing result says nothing about a
particular hosted model.

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
