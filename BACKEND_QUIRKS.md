# Backend Quirks

Portability is limited by backend behavior. This page maps behaviors to practical decisions.

## Gateway Headers & Model Naming

| Backend | What varies | Decision |
|---|---|---|
| OpenAI-compatible gateways | Model IDs are gateway-specific aliases. | Treat `ChatRequest.model` as opaque routing. No vendor normalization. |
| OpenRouter | Model IDs are `provider/model`; headers influence attribution. | Keep model routing gateway-native. Optional `HTTP-Referer`/`X-Title` in calling HTTP layer. |
| xAI | Both OpenAI-compatible route and separate Responses API exist. | Use `providers::openai::OpenAi` for `/v1/chat/completions`. Other endpoints out of scope. |
| Anthropic | Requests require `anthropic-version` header. | Use `ProviderMeta::extra_headers()` instead of manual re-derivation. |
| Google | Model name is part of the request URL path. | Keep canonical model string available to HTTP layer for URL expansion. |
| Ollama | Model tags include `:latest` and vary by family. | Check `/api/tags` before assuming a model exists. |

**Rule:** Model string stays gateway-native; canonical type just routes it.  
**Header flow:** Use provider `extra_headers()` where available, HTTP client layer for the rest.

## Request controls on shared codecs

The `OpenAi` Chat marker also serves gateways. Select the wire surface from
the configured destination. These field references were retrieved 2026-11-21.

| Destination | Wire shape and check |
|---|---|
| Hosted OpenAI Chat | Optional root boolean `store`. [Chat Completions create](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) |
| Hosted OpenAI Responses | Optional root boolean `store`. [Responses create](https://developers.openai.com/api/reference/resources/responses/methods/create) |
| OpenRouter Chat | The closed `provider` object accepts `data_collection` (`"allow"` or `"deny"`) and `zdr` (boolean). [Provider routing](https://openrouter.ai/docs/guides/routing/provider-selection.md), [ZDR field](https://openrouter.ai/docs/guides/features/zdr.md) |
| OpenRouter Chat schema | `ChatRequest` has no root `store`. Nulls in `ProviderPreferences` are outside the closed check. [OpenAPI](https://openrouter.ai/openapi.json) |
| OpenRouter Chat model | The references show colon-suffixed variants, `openrouter/auto`, `@preset/…` references alone or appended to a model, and a root `preset` field. The closed check accepts only plain `author/slug` up to 128 bytes, both segments matching ASCII `[a-z0-9]+([._-][a-z0-9]+)*`, with author distinct from `openrouter`. Root `preset` is unlisted. [Model variants](https://openrouter.ai/docs/guides/routing/model-variants/overview.md), [Auto Router](https://openrouter.ai/docs/guides/routing/routers/auto-router.md), [Presets](https://openrouter.ai/docs/guides/features/presets.md) (retrieved 2026-11-21) |

Omission never satisfies a required control.

When a reference changes, recheck the exact create body and its nested types,
then run the request fixture test with `all-providers`. The review procedure
and follow-up routing fields are in [Provider Maintenance](PROVIDER_MAINTENANCE.md#review-of-request-controls).

## Chat Templates

| Backend | What varies | Decision |
|---|---|---|
| vLLM | Tool calling, reasoning, role formatting depend on configured template and server flags. | Use `providers::vllm::Vllm` for Chat Completions. Non-standard knobs via `ChatRequest::extra`. Smoke-test each model/template pair. |
| Together AI | OpenAI route exposes `chat_template_kwargs` and other runtime controls. | Keep canonical request shape. Route Together-specific keys through `ChatRequest::extra` and validate per-model. |
| llama.cpp | Chat templates are explicit and tunable. | Use `LlamaCppRequest.chat_template_kwargs` when needed. Don't assume one template fits all models. |
| Ollama | Prompt wrapping and tool behavior vary by model tag even though endpoint shape is stable. | Keep coverage model-specific. May need `think: Some(false)` for text-only flows. |
| Anthropic / Google | No local template layer exposed. | Use typed provider modules. Don't force OpenAI assumptions onto native APIs. |

**Rule:** Start with canonical shape. Use provider-specific request types only for template/runtime overrides.

## Reasoning Fields

| Backend | What to expect | Decision |
|---|---|---|
| OpenAI-compatible | Some emit explicit reasoning, others inline it, some suppress it. | Treat `reasoning_content` as best-effort, not guaranteed. |
| vLLM | Current native field is `reasoning`; older servers used `reasoning_content`. | `Vllm` maps either into canonical reasoning, rejects conflicting non-null values, and emits `reasoning` in request history. Capture wire events separately if native metadata matters after accumulation. |
| Cohere | Compatibility endpoint accepts `reasoning_effort` but narrower value set than OpenAI-compatible. | Validate behavior with live smoke test before depending on it. |
| llama.cpp | Reasoning style is explicitly tunable. | Use `LlamaCppRequest.reasoning_format` when needed. |
| Ollama compatible | Ollama 0.33.3 emits `reasoning` in messages and deltas. | `OllamaOpenAi` maps it to the canonical channel and back for assistant history; conflicts fail. This is distinct from reasoning controls and native NDJSON. |
| Ollama native | `/api/chat` carries reasoning as `thinking`. | `OllamaChat` translates native thinking separately from answer text; `think: Some(false)` disables thinking when the model supports it. |
| Anthropic / OpenAI | Reasoning may arrive in dedicated fields or blocks. | Preserve raw provider JSON if you need exact vendor behavior. |
| Google / Mistral | No dedicated typed reasoning controls here. | Model-dependent; validate with backend-specific smoke tests. |

**Rule:** Reasoning is model/backend-dependent. Smoke-test before shipping.

## JSON Schema

| Backend | What differs | Decision |
|---|---|---|
| OpenAI / DeepSeek / vLLM / Mistral / Ollama | Accept canonical `ResponseFormat::JsonObject`/`JsonSchema` but enforcement varies. | Treat structured output as a contract to verify in responses. |
| llama.cpp | `JsonSchema` normalized to raw `schema` instead of OpenAI's nested wrapper. | Use `LlamaCppRequest` to inspect/serialize exact payload. |
| Google | GenerateContent v1beta uses `generationConfig.responseFormat.text` with `mimeType: APPLICATION_JSON` and optional `schema`. | Read all Parts. Reject blocked prompts, content filtering and incomplete streams even if text looks valid. |
| Anthropic | `JsonSchema` maps to the typed `output_config.format` wrapper; schema-less `JsonObject` is rejected. | Inspect the native request and validate the original schema separately; do not apply another provider's schema subset universally. |

**Rule:** Always verify structured output after response. Never trust enforcement alone.

## Tool Calling

| Backend | What differs | Decision |
|---|---|---|
| OpenAI-compatible | `required` and `auto` modes not enforced equally. | Keep backend-specific live tests per model/server combo. |
| Cohere | Compatibility endpoint doesn't support `parallel_tool_calls`. | Use the common subset. Test before shipping. |
| vLLM | Depends on server config, parser plugins, or template support. | Plain text output? Check template and parser config first. |
| llama.cpp | Tool extraction is configurable. | Validate `parse_tool_calls` and `parallel_tool_calls` explicitly. |
| Ollama | Heavy model-family dependency. | An ignored live test is only a test definition. Claims need recorded execution with server/model identity; distinguish compatible SSE from native NDJSON. |
| Anthropic | Tool results flow as `tool_result` blocks inside user messages. | Preserve canonical `Role::Tool` flow. Provider conversion handles wire mapping. |
| Google | Tool results map to `functionResponse` parts. Tool choice becomes `AUTO`/`ANY`/`NONE`. | Treat Google as native tool provider, not OpenAI+fields. |

**Rule:** Tool calling is model/template-dependent. Always test locally before shipping.

## Streaming Boundaries

| Concern | Owner | Decision |
|---|---|---|
| SSE framing and multi-line event assembly | `llmserde` | Keep protocol-neutral parsing in `SseFrameParser` and `SseEventAssembler`. |
| Provider event normalization | `llmserde-providers` | Emit canonical delta-only `ChatStreamChunk` values via `GenericStreamDecoder`. |
| Snapshot-to-delta conversion | `llmserde-providers` | Apply only where the adapter declares snapshots. Google text is incremental; a whole response envelope does not make its text a snapshot. |
| Response reassembly | `llmserde-providers` | Use `StreamAccumulator` to build `ChatResponse` from canonical deltas. |
| Liveness timers, reconnect orchestration, replay, transcript repair | downstream runtime | Keep these out of both crates. |
| UI stream modes, trace adapters, transcript events | downstream app | Keep app-specific state and rendering models out of canonical types. |

**Rule:** `llmserde` owns protocol, `llmserde-providers` owns semantic normalization, and transcript/runtime behavior stays downstream.

Native JSON decoding, canonical conversion, accumulation and next-request
serialization have separate retention contracts. An `extra` map on a native
type does not promise that those fields survive conversion or accumulation.
Keep original events when opaque state matters; consult
[the retention table](PROVIDER_MAINTENANCE.md#preservation-depends-on-the-path).

---

## Decision Framework

1. **Start canonical** — Use `ChatRequest` and the smallest provider surface that matches the backend.
2. **Smoke-test** — Add live tests before adding typed modules.
3. **Extend strategically** — Use typed compatibility modules only when repeated `ChatRequest::extra` becomes unwieldy.
