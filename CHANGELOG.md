# Changelog

All notable changes to `llmserde-providers` are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0](https://crates.io/crates/llmserde-providers/0.1.0)

### Fixed

- Combine Anthropic schema and effort in a single output configuration.
- Emit Gemini v1beta JSON response formats, surface prompt blocks and filtered
  candidates, and handle usage-only events and complete argumentless calls.
- Decode Mistral thinking lists in full replies and streaming deltas separately
  from the answer. Preserve annotated blocks on individual messages and deltas.
- Reconstruct ordered OpenRouter reasoning details on tool continuations.
  Inspect `has_invalid_reasoning_details` before consuming a stream.
- Require completed outputs in the hosted Chat smoke tests.

- Preserve extended Anthropic tool results and schema-bearing JSON-object
  response formats as opaque JSON. Reject unsupported Google cache and logging
  settings explicitly.
- Keep signed Gemini text and complete function calls in ordered history.
  Preserve native Ollama tool IDs on replay, retaining local IDs for older replies.
  Accumulate a complete Qwen encrypted continuation per choice and expose a
  conflict check for inconsistent frames.

- Ollama's compatible Chat adapter maps native `reasoning` into the canonical
  channel before accumulation and emits the native spelling for assistant
  history. Equal aliases are not duplicated; conflicting or malformed values
  fail. Native Ollama and generic OpenAI conversion are unchanged. Tests cover
  response/delta conversion, accumulation, edits and continuation request shape.
- OpenAI-compatible Chat streaming recognizes OpenRouter's documented
  top-level error object with an `error` finish reason, returning a bounded
  provider diagnostic through the existing permanent decoder failure latch.
  Synthetic regressions cover error-first/partial-output paths, UTF-8 bounds,
  false positives and repeated-finish usage frames; no live route is claimed.
- Canonical message decoding accepts omitted `content` as `Content::None`, as
  needed by oMLX tool-only and reasoning-only Chat replies. Explicit null,
  empty text and content arrays remain distinct; malformed values still fail.
  Re-serialization emits null for absent content, not an exact field-presence
  replay. Source-derived regression cases do not establish live oMLX support.

### Added

- Typed wire controls for hosted OpenAI Chat and Responses (`store`) and
  OpenRouter Chat (`provider.data_collection`, `provider.zdr`). Checked
  builders return serialized bytes after checking the closed shape, duplicate
  members, control types and required values. The check bounds the decoded
  model to 1–128 bytes. On OpenRouter Chat it requires `author/slug`,
  each ASCII segment matching `[a-z0-9]+([._-][a-z0-9]+)*` and author distinct from
  `openrouter`. On hosted OpenAI it accepts visible ASCII (`0x21..=0x7E`)
  except `"`, `\`, `?`, `#` and `%`. Callers can pin an exact
  model on every supported surface.
- Canonical chat types (`ChatRequest`, `ChatResponse`, `ChatStreamChunk`,
  `Message`, `ToolCall`, `TokenUsage`, etc.) and the conversion traits
  (`IntoProviderRequest`, `FromProviderResponse`, `FromProviderStreamEvent`,
  `ProviderMeta`) in `llmserde_providers::convert`.
- Provider adapters for OpenAI, Anthropic, Google Gemini, Mistral, Ollama
  (OpenAI-compatible `/v1` and native `/api/chat`), llama.cpp and vLLM, plus
  documented OpenAI-compatible targets for DeepSeek, OpenRouter, Groq, xAI,
  Together AI and Cohere.
- Dedicated `providers::vllm::Vllm` Chat Completions adapter under `openai`:
  native `reasoning` maps to canonical `reasoning_content` in responses and
  streaming deltas; request history emits the current native spelling.
  Legacy spelling and equal aliases are accepted, while conflicting non-null
  values and malformed native fields fail explicitly. Request extras, tools
  and response formats keep their shared wire shape. Native extras remain
  inspectable in converted responses/chunks; accumulation is not a complete
  native transcript archive. Covered by offline tests, synthetic conformance
  cases and the existing provider-deserialization fuzz target—not live vLLM
  server/model verification or support for every vLLM API.
- The OpenAI Responses protocol family (`openai-responses` feature):
  `Response`, `ResponseStreamEvent` and `ResponseAccumulator`, modeling the
  ordered `output` array, conversation state and lifecycle/status semantics as
  a surface separate from Chat Completions. The spine is modeled exactly;
  built-in-tool output items and streaming events outside that spine are
  preserved verbatim rather than dropped or flattened to a tag.
- Stateful stream decoding: `GenericStreamDecoder` normalizes each provider's
  declared `text_semantics` (`Delta` or `Snapshot`) and `tool_call_semantics`
  (`Fragmented` or `Complete`) into delta-only `ChatStreamChunk` values, and
  `StreamAccumulator` reassembles a `ChatResponse` from them. Nothing is
  inferred from the payload.
- `extra` maps (`#[serde(flatten)]`) on every received type, so provider
  fields with no canonical equivalent — `refusal`, `system_fingerprint`,
  `service_tier`, per-choice `logprobs`, `cache_read_input_tokens`,
  `thoughtSignature`, and others — survive a round trip instead of being
  discarded. Every public enum and every received struct is
  `#[non_exhaustive]`; constructed request types stay exhaustive. The policy
  is enforced by `tests/type_policy.rs`, which derives the set of received
  types from the crate's own source rather than a hand-maintained list.
- Optional `schema` feature: `structured_output_for<T>()`,
  `attach_guided_json`, `attach_guided_grammar`, `attach_gbnf_grammar_as`, and
  re-exported `gbnf_for` / `GrammarError` from `llmserde-jsonschema`.
- Anthropic: a thinking block's `signature` and a text block's `citations`
  survive decoding and replay; `ChatRequest.response_format` maps to
  `output_config.format`; `FunctionDef.strict` reaches the provider's native
  `strict` flag; the parsed native content array — including server-tool
  blocks, results, citations and signatures — is retained on
  `message.extra["anthropic_content"]`, with
  `providers::anthropic::clear_anthropic_content` to discard it explicitly in
  favor of the canonical, editable fields.
- Ollama native adapter: tool calls are decoded from and re-encoded into
  NDJSON `message.tool_calls`, converting arguments between Ollama's JSON
  object and the canonical JSON string in both directions; an `{"error": …}`
  NDJSON line surfaces as `ConvertError::ProviderError` instead of decoding
  into an empty, silently-dropped response.
- Google: `GoogleContent::role` is `Cow<'static, str>` with an `extra` map for
  unknown keys, and an unrecognised `Role` decodes to `Role::Other(String)`
  rather than failing the whole response.
- Catch-all wire variants (`AnthropicContentBlock::Unknown`,
  `AnthropicStreamEvent::Unknown`, `AnthropicDelta::Unknown`,
  `ResponseFormat::Other`) are `#[serde(untagged)] Unknown(serde_json::Value)`
  / `Other(serde_json::Value)`, so an unrecognised block or format keeps its
  original payload rather than just its tag.
- Provider-native wire types (`OpenAiChatRequest`, `OpenAiChatResponse`,
  `OpenAiStreamChunk` and the Mistral / `OllamaOpenAi` equivalents) are
  `#[serde(transparent)]` newtypes over the canonical types, so the direction
  of travel between native and canonical is visible in a signature.

### Contracts

- MCP-boundary handling (`conformance/boundary/`) models dispatch, interaction
  and completion of a proposed tool call as separate facts: `admission`,
  `dispatch`, `interaction`, `result` and `outcome`, each with a closed
  vocabulary, so a delivered-but-unfinished call (MCP 2026-07-28
  `resultType: input_required`) and a tool-reported error result
  (`resultType: complete`, `isError: true`) are distinguishable from a refused
  dispatch and from each other. `response.result_type` carries only the two
  real MCP values; failure lives in the separate `response.is_error`.
- `GenericStreamDecoder` carries provider-aware stream completion policies for
  Anthropic and Google, validates Responses terminal status, response
  identity and terminal monotonicity before accepting a final snapshot, and
  preserves sparse Chat choice identity instead of emitting fabricated empty
  choices.
- Anthropic content-block finality is enforced in both the crate and the
  independent reference replay: a duplicate or post-terminal native event is
  preserved as incomplete evidence rather than replacing an already-observed
  block.
- `--require-complete` has one meaning across replay and report validation:
  every case in the explicitly selected protocol scope must pass.

### Evidence

- The conformance corpus (`conformance/`) contains 30 cases
  spanning OpenAI Chat, OpenAI Responses, Anthropic, Google, Mistral, Ollama,
  llama.cpp and vLLM, each naming `protocol` and `implementation` separately (a
  protocol identity exists because the wire contract differs, not because the
  vendor differs, so Mistral is `openai_chat` evidence), validated against
  [`case.schema.json`](conformance/case.schema.json), indexed with per-case
  SHA-256 hashes in [`index.json`](conformance/index.json). Packaging includes
  the corpus, and release tooling prepares a checksummed
  `llmserde-conformance-<version>.tar.gz` asset. Release and
  [`mirror`](https://github.com/llmserde/llmserde-conformance) publication
  remain separate actions. The two added vLLM cases are synthetic contract
  fixtures, not captured live traffic.
- [`conformance/examples/replay.py`](conformance/examples/replay.py) is an
  independent, language-neutral Python reference decoder with no knowledge of
  this crate's implementation; it reports 27 passes and 3 unsupported cases
  (Google, two cases; native Ollama, one) out of 30, and runs in CI so that
  claim is checked rather than asserted.
- [`conformance/boundary/`](conformance/boundary/README.md) is a sibling,
  nine-case suite that records host decisions about a proposed tool call
  rather than observations about a vendor payload. It has its own case
  schema, its own generated index, a Rust replay
  (`tests/boundary_tests.rs`) and a Python replay
  (`examples/replay.py --suite boundary`); corpus v1 and every report made
  against it are unaffected.
- [`conformance/report.schema.json`](conformance/report.schema.json) defines a
  closed status vocabulary (`pass` / `fail` / `unsupported` / `not_run`) and a
  closed fidelity vocabulary (`exact` / `canonicalized` / `lossy` /
  `unknown`), and requires `detail` on anything short of an exact pass.
- The vendor canary (`scripts/check-vendor-contracts.py`) fetches each of the
  providers' own published contracts and fails the check if a field the
  decode depends on has disappeared; it runs offline against a committed
  baseline in pull-request CI and live, daily, as the `vendor-canary`
  workflow. Drift — fields a vendor now publishes that this crate does not
  model — is tracked separately in the committed
  `conformance/vendor-contracts.json`, updated only by `--update-baseline`.

### Tooling

- `scripts/build-conformance-index.py --check` (and `--suite boundary`) fail
  CI when a case is added or edited without a matching, up-to-date index
  entry.
- CI workflow actions and the release SBOM generator are pinned to fixed
  references rather than movable tags or branches.
- [`SCOPE.md`](SCOPE.md) states what belongs in this crate — no type exists
  here because one downstream consumer wants it — and `deny.toml` bans the
  proprietary sibling crates by name as the mechanical half of that rule.
