# Keeping up with providers

This crate models provider wire formats. Those formats change without
notice, without versioning, and without changelogs anyone can subscribe to.
Nothing here is ever finished.

That is not a defect in the design — it is the job. This document is how the
job is done so that it stays a routine chore rather than an emergency, and so
that a second maintainer can pick it up from reading rather than archaeology.

---

## The two failure modes

Every provider change lands in one of two buckets, and each has its own defence.

| A vendor… | breaks us by | defence |
|---|---|---|
| **adds** a field or a variant | our types dropping it, or our `enum` growing being a breaking change for callers | `extra` maps + `#[non_exhaustive]` |
| **removes or renames** a field we read | our decode failing, or silently producing wrong values | the vendor canary's required-field list |

Additions are constant and quiet. Removals are rare and loud. The tooling is
designed to flag both kinds of changes for review. A missing required field also blocks baseline updates.

---

## Defence 1: native field retention

### Preservation depends on the path

| Path | Scope and limits |
|---|---|
| Native JSON → native type → JSON | Tests compare JSON values, including tested unknown fields and presence distinctions. They do not establish original wire-byte, whitespace, key-order or escape preservation. |
| Native response → canonical response | A projection onto modeled fields. Native data retained by a specific adapter or the client's `raw` field has its own serialization contract; arbitrary native metadata is not promised in the canonical result. |
| Events → `StreamAccumulator` → response | Assembles modeled text, reasoning, tool calls, usage and refusal. With `anthropic`, it also reconstructs native content from `anthropic_event`. Arbitrary event/chunk/choice metadata is not generically merged or guaranteed preserved. |
| vLLM response/event → canonical view | Maps native `reasoning` to `reasoning_content`, retaining the native extra. Legacy/equal aliases are accepted; conflicting non-null values fail. Request history emits the current spelling. This is semantic conversion, not original wire replay. |
| Ollama compatible response/event → canonical view | Maps `reasoning` to `reasoning_content` using the same explicit alias policy as vLLM. Assistant history emits `reasoning`; clear the retained native extra before editing/removing canonical reasoning. Native `/api/chat` remains a separate adapter with `thinking` and NDJSON semantics. |
| Google assistant turn → next request | Preserve ordered signed text and complete function Parts, including a final empty text delta. Keep the intact assistant message and matched tool results. Partial arguments, compound media and arbitrary metadata remain outside this path. |
| Native Ollama tool calls | Replay native IDs with linked tool results. Preserve `ollama_native_tool_ids` locally and remove provider-specific metadata before changing providers. Calls without native IDs retain synthetic IDs locally. |
| Qwen encrypted thinking | Retain one complete, opaque `encrypted_content` per choice. Check `has_invalid_encrypted_content` before finishing. A conflict suppresses the value. |
| Anthropic assistant turn → next request | The retained `anthropic_content` snapshot supports continuation, including server tools, signatures and citations. Incomplete or unapplied native events prevent replay. Explicitly clearing this snapshot selects the canonical edited view and relinquishes its native retention. |

Unknown event semantics do not justify guessing whether an extra field should
be appended, replaced or merged. Native JSON equality tests are narrower than
end-to-end stream or continuation tests. Server-executed tools remain protocol
data, distinct from caller-executed tool calls.

### `extra` maps

Received types that support unknown-field retention carry a `#[serde(flatten)]` map:

```rust
#[serde(flatten)]
pub extra: serde_json::Map<String, serde_json::Value>,
```

An unknown field on such a type lands there and survives its tested native round-trip.
`tests/lossless_response_tests.rs` asserts JSON-value equality between the
wire JSON and what comes back out, for the canonical response, the assistant
message, streaming chunks, and the Anthropic and Google native bodies.

This is why an unmodelled vendor addition is *invisible but present* rather
than lost. A caller who needs it can read `response.extra["service_tier"]`
today, without waiting for a release.

`tests/type_policy.rs::every_received_type_can_absorb_unknown_fields` fails if
a received type has no map. It derives that set from the source rather than
listing it: **`#[non_exhaustive]` on a struct is this crate's marker for "a
provider sends this", and a type a provider sends must be able to hold a field
the crate has not modelled.** The two guards therefore read the same source of
truth, and a *new* received type cannot slip past. It used to check a hard-coded
list of fourteen names, so the answer to "does this new type drop vendor data?"
depended on someone having remembered to add it.

The handful of marked types nothing is ever decoded into are listed in
`NO_EXTRA_BY_DESIGN` with the reason.

### `#[non_exhaustive]`

The policy, enforced by `tests/type_policy.rs`:

- **Every public enum** is `#[non_exhaustive]`. Every enum here models a
  vendor-owned vocabulary — roles, finish reasons, content-part kinds, tool
  types — and all of them gain variants. On an enum the attribute costs a
  wildcard match arm and *nothing* on construction, so there is no reason not
  to.
- **Public structs** are marked when they are **received**: responses, stream
  chunks, usage, provider-native response bodies. Marking a struct forbids
  struct literals from outside the crate, so types callers **build** stay
  exhaustive and are listed in `EXHAUSTIVE_BY_DESIGN` with a reason.

An audit once found 76 public types and zero `#[non_exhaustive]`. That was not
a decision anyone made — it was one nobody was prompted to make. A new public
type now fails `type_policy` until it is classified. **The failure is the
prompt.** Do not silence it by adding to the allowlist without reading the
reason column.

---

## Defence 2: removals fail loudly

`scripts/check-vendor-contracts.py` fetches each vendor's own published
contract and checks that every field this crate's decode depends on is still
there. If one disappears, the run fails.

| Vendor | Source | Why this source |
|---|---|---|
| OpenAI | `openai/openai-openapi` → `openapi.yaml` | An actual OpenAPI document |
| Anthropic | `anthropic-sdk-python` → `types/message.py`, `usage.py`, `raw_message_delta_event.py` | Pydantic models the API conforms to |
| Google | `googleapis/go-genai` → `types.go` | Go structs with `json` tags |
| Google REST | [GenerateContent v1beta discovery](https://generativelanguage.googleapis.com/$discovery/rest?version=v1beta) | Checks nested response format, JSON MIME support, signed Parts and call arguments independently of SDK releases |
| Ollama | `ollama/ollama` → `docs/api.md` | The native `/api/chat` reference |
| Mistral | `mistralai/client-python` → generated `docs/models/*.md` | The SDK is code-generated; the docs are the stable artefact |
| llama.cpp | `ggml-org/llama.cpp` → `tools/server/README.md` | No machine-readable schema exists; the documented fields are the contract |
| vLLM | `vllm-project/vllm` → Chat Completions, base generation and engine protocol models | Scoped Python response/delta/usage classes; `reasoning` has an explicit canonical mapping |

Mistral and llama.cpp publish nothing machine-readable, which is why they were
unwatched for a while. Neither is exempt any more: both are parsed from the
stable documentation URLs above.

Run it three ways:

```sh
python3 scripts/check-vendor-contracts.py                   # live; the daily canary
python3 scripts/check-vendor-contracts.py --offline         # baseline only; PR CI
python3 scripts/check-vendor-contracts.py --update-baseline # accept reviewed drift
```

The live run is `.github/workflows/vendor-canary.yml`, scheduled daily. The
offline run is in `ci.yml`, so a pull request never depends on third-party
hosts being reachable.

---

## The drift report: what changed upstream

The same script answers the slower question — *what have they added since we
last looked?* — against `conformance/vendor-contracts.json`, which is committed.

**Only `--update-baseline` writes.** The check used to rewrite the baseline on
every run, which meant it absorbed the drift it had just reported: the next run
found nothing new, and the report existed only in the output of the one run
nobody read. A check that edits what it checks against is not a check.

The routine, after the canary reports drift:

```sh
python3 scripts/check-vendor-contracts.py               # names the new fields, exits 1
# decide promote-or-leave per field, below
python3 scripts/check-vendor-contracts.py --update-baseline
git diff conformance/vendor-contracts.json              # review before committing
```

The diff is a precise list of what each vendor added or removed. **This is the
routine.** It turns an unbounded "keep up with provider APIs" task into reviewing a
diff — and the canary stays red until someone has done it.

### Scoping is what makes it usable

Every one of those documents covers the vendor's entire product — fine-tuning,
batch, realtime, vector stores, Vertex tuning pipelines. Extracting field names
from the whole document produces 650+ results for OpenAI and 690+ for Google,
and the signal drowns. Each vendor therefore declares in `SCOPES` how to slice
its document down to the chat-completion response surface first:

- **OpenAI** — the `CreateChatCompletionResponse`,
  `CreateChatCompletionStreamResponse`, `ChatCompletionResponseMessage`,
  `ChatCompletionStreamResponseDelta` and `CompletionUsage` schema blocks.
- **Google** — the `GenerateContentResponse`, `Candidate`, `Content`, `Part`
  and `GenerateContentResponseUsageMetadata` Go structs.
- **Ollama** — the *Generate a chat completion* section.
- **llama.cpp** — the `POST /completion` section.
- **Anthropic, Mistral** — already one type per file; no slicing needed.
- **vLLM** — the Chat Completions response/message/choice/stream classes,
  `DeltaMessage` and `UsageInfo`; request controls and unrelated APIs are excluded.

Each result covers only the types or documentation sections listed above.

The scheduled comparison watches moving upstream branches. Its field-name
inventory pools Rust declarations across adapters. A matching spelling can
therefore hide an unmodelled field in another type. Most required-field checks
also ignore nesting. The Google check requires the four monitored wire tags on
their own response, candidate and usage types. The vLLM reasoning check examines
message and delta classes separately.

The scheduled comparison also reads selected SDK types independently of
the shared Rust field list. This prevents a matching field in another adapter
from hiding a new control. It checks OpenAI Responses output and stream union
members, Anthropic tool-result fields, Google generation and tool types,
Ollama messages and calls, and the Mistral Chat request and tier values.
The SDK findings have separate names such as `anthropic_sdk:changed:ToolResultBlockParam.status`.
A digest suffix identifies each new type or signature so successive edits
to the same field trigger fresh alerts. Missing or unparseable declarations
block a baseline update and alert independently of temporary fetch failures. The comparison does
not examine every union member's implementation, provider defaults, model
availability or endpoint behavior. Continue checking vendor migration guides.

The [surface registry](conformance/provider-registry.json) identifies the
reviewed upstream revisions, digests and limits of each fixture.

### Anthropic Messages deployment observation

On 15 October 2026 the project recorded eight Messages requests on
`claude-haiku-5-5` with thinking disabled. The identified run exercised text,
structured output, streaming, an inert tool continuation and truncation.
It retained canonical captures. No external tool was dispatched. The raw
receipt is unavailable to readers. The historical client and codec revisions
were `cac6a57ea0dd22beb044efbe1932d8c66856ca49` and
`4305a7d66a3d647375a20aa85cfd34cf0a35ead0`, respectively.

**If a vendor restructures their document,** the slice finds nothing and the
script says so on stderr rather than silently reporting zero drift. Fix the
scope; do not delete the vendor.

### What to do with a reported field

The 28 October 2026 review covered canary runs from 25 to 28 October,
including run `40675714069`. Required fields were present for every vendor.
Two vendors had added fields.

- Anthropic `usage.speed` (`"standard" | "fast"`): `Usage` in
  anthropic-sdk-python `f0e30dcc1740e121bcd08dff3341bfbd0e4f9fb0`
  (`src/anthropic/types/usage.py`, "add the speed parameter and usage.speed to
  Messages", 2026-10-14). It is on the Message, so also on `message_start`;
  `MessageDeltaUsage` has no `speed`. The same commit adds the request
  parameter `speed` (`message_create_params.py`). **Disposition: opaque native
  retention.** `AnthropicUsage.extra` retains and re-serializes it; canonical
  `TokenUsage` keeps counts only (as for `service_tier`), so non-streaming and
  stream-chunk canonical usage do not carry it. A request `speed` in
  `ChatRequest.extra` is forwarded verbatim, unvalidated. Test:
  `tests/lossless_response_tests.rs::anthropic_usage_speed_is_native_data_not_canonical_usage`.
- vLLM per-choice `weight_versions` (`list[{version, start, end}]`, half-open
  output-token ranges): `ChatCompletionResponseChoice` and
  `ChatCompletionResponseStreamChoice` in vllm
  `f60edccd0079428503f9e9f66e3b651aa4da73db`
  (`vllm/entrypoints/openai/chat_completion/protocol.py`; added by
  `b3a7e2ff6e`, 2026-10-17; `WeightVersionSpan` in `vllm/outputs.py`). Returned
  only when the request sets `return_weight_versions: true`; when streaming, only
  on each choice's last chunk. **Disposition: tested opaque retention on native
  and canonical response/chunk choices; not retained by the generic stream
  accumulator** (the existing module limitation). Callers needing spans read
  the final event. Test:
  `tests/vllm_provider_tests.rs::weight_versions_survive_native_and_canonical_but_not_stream_accumulation`.

Neither field affects decoding, completion or tool semantics on a supported
path. No typed field was added; values in the tests are synthetic, not live
captures. The baseline was then recorded with `--update-baseline`.

Review on 2026-10-15: Mistral's per-choice `logprobs` and `prompt_logprobs`
remain opaque metadata in `Choice.extra`. `tests/mistral_metadata.rs` checks
native decoding, native serialization and nonstream canonical conversion for
explicit null and a content-list value, against SDK revision
`6229ed96cb5bfcfc9068a11dee5ff357697a8ad9`. This is not a claim about probability
semantics, live availability or accumulation across streamed chunks; the generic
accumulator does not merge arbitrary choice metadata. No new typed field or
provider feature is needed for this observed addition.

Review on 2026-10-03: Anthropic `Message.diagnostics` and Google
`Candidate.continuationToken` remain unmodelled native fields.
`tests/lossless_response_tests.rs` checks their retention using synthetic values
at the locations documented by the SDK sources above. Google's
`Part.speechMetadata` is **unsupported**: the adapter rejects a text part carrying speech metadata. The test records that
limitation, not retention. This does not add canonical diagnostics, speech
synthesis or automatic continuation support.
Google `CONTINUATION` remains `FinishReason::Other`, not successful completion;
callers must retain native data and explicitly implement any continuation.
OpenAPI `examples` metadata is not a wire field; the canary now reads property
keys instead of treating every indented YAML key as a response field.
That also exposes existing wire properties `object` and citation `title`,
previously hidden by the global metadata blacklist. They remain unmodelled;
OpenAI response extras and the annotations JSON retain them.

Most reported fields need **no action** — the `extra` map already preserves
them. Promote one to a real typed field only when:

1. callers need it for control flow, not just for logging — `refusal` tells you
   the model declined, which is a different outcome, not a detail; or
2. it participates in a canonical concept this crate already owns — token
   accounting, finish reasons, tool calls; or
3. reading it out of `extra` is error-prone enough to be a footgun.

Otherwise leave it. Every promoted field is a field this crate must then keep
correct forever, and `extra` costs nothing.

---

## The routine

### Review of request controls

The response canary scopes its inputs to decoding. Review the request fields
when the vendor changes its schema and before widening the allowlist. The
following sources were retrieved 2026-11-21.

| Destination | Wire evidence |
|---|---|
| Hosted OpenAI Chat | Root `store`, optional boolean or null. [Chat Completions create](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) |
| Hosted OpenAI Responses | Root `store`, optional boolean or null. [Responses create](https://developers.openai.com/api/reference/resources/responses/methods/create) |
| OpenRouter Chat | `provider.data_collection` enum and `provider.zdr` boolean. [Provider routing](https://openrouter.ai/docs/guides/routing/provider-selection.md), [ZDR field](https://openrouter.ai/docs/guides/features/zdr.md) |
| OpenRouter Chat schema | `ChatRequest` omits root `store`. `ProviderPreferences` permits `"allow"`, `"deny"` or null for `data_collection`, and a boolean or null for `zdr`. [OpenAPI](https://openrouter.ai/openapi.json) |
| OpenRouter Chat model | The references show colon-suffixed variants, the `openrouter/auto` identifier, `@preset/…` on its own or as a model suffix, and root `preset`. Review these against the closed `author/slug` grammar (1–128 bytes, each segment ASCII `[a-z0-9]+([._-][a-z0-9]+)*`, author distinct from `openrouter`) and the root allowlist. [Model variants](https://openrouter.ai/docs/guides/routing/model-variants/overview.md), [Auto Router](https://openrouter.ai/docs/guides/routing/routers/auto-router.md), [Presets](https://openrouter.ai/docs/guides/features/presets.md) (retrieved 2026-11-21) |

Omission never satisfies a required control. With no requirements the
check establishes only the closed request shape and the types of any controls.

Recheck the create operation, property path, type and values for that exact
surface. For OpenRouter, follow the Chat operation's
schema references to both objects. Record the URL and retrieval date beside
the control metadata and here and in [Backend Quirks](BACKEND_QUIRKS.md).
Update the support report, closed checker and contract-derived request fixtures
together. Exercise missing, changed, null and colliding members against the
serialized bytes, including the model identifier when the caller pins it.

Request fixtures live in `tests/fixtures/wire_controls/`. The Rust test
constructs the native request independently and uses the real serializer for
flattened collisions. The published transcript inventory covers response and
stream decoding. The boundary inventory covers MCP tool admission.
Additional OpenRouter fields such as `order`, `only`, `allow_fallbacks` and
`require_parameters` are candidates for a future typed extension.

Run the closed-check fuzz target from the repository root with the local
nightly toolchain on x86-64 Linux. The first corpus directory receives new
inputs. The second supplies the six review seeds. The command uses address
and coverage instrumentation. It disables the shutdown leak scan so it also
runs in sandboxes that restrict `ptrace`.

```sh
mkdir -p target/wire-controls-corpus
ASAN_OPTIONS=detect_leaks=0 \
RUSTFLAGS='-Zsanitizer=address -Cpasses=sancov-module -Cllvm-args=-sanitizer-coverage-level=3 -Cllvm-args=-sanitizer-coverage-inline-8bit-counters -Cllvm-args=-sanitizer-coverage-pc-table -Cllvm-args=-sanitizer-coverage-trace-compares' \
  cargo +nightly-2026-09-07 run --offline --locked --manifest-path fuzz/Cargo.toml \
  --target x86_64-unknown-linux-gnu --bin wire_controls_check -- \
  target/wire-controls-corpus fuzz/corpus/wire_controls_check -max_total_time=30 \
  -artifact_prefix=target/wire-controls-corpus/
```

**Daily (automated).** The canary runs. If required fields are intact and
nothing is new, it is silent. On failure, one open `vendor-canary` issue tracks
it: the first failure opens it, and later runs comment only when the set of
findings changes (`scripts/canary-issue.py`, fingerprint marker in each body).
An unreachable source is listed but does not by itself trigger a comment. The
issue stays open until a maintainer records the review and closes it.

**When the canary reports drift.**

1. Read the `vendor-contracts.json` diff.
2. Decide promote-or-leave per field, using the three criteria above.
3. If promoting: add the field, add a fixture to
   `conformance/transcripts/`, and confirm `lossless_response_tests` still
   round-trips with JSON-value equality.

**When the canary fails.** A field we depend on is gone. This is a live
compatibility break, not a chore. Check whether the vendor renamed it (fix the
decode, add a regression fixture) or removed it (the canonical mapping needs to
degrade, not panic — see `FinishReason::Other` for the shape of that answer).

**When adding a new public type.** `type_policy` fails until you classify it.
Received → `#[non_exhaustive]` plus an `extra` map. Constructed →
`EXHAUSTIVE_BY_DESIGN` with a reason.

**When adding a new provider.** Add its native types, its `SOURCES` entry, its
`REQUIRED` field list, and its `SCOPES` slice. Declare its streaming contract
explicitly — `text_semantics()` (increments or full-so-far snapshots) and
`tool_call_semantics()` (fragments keyed by index, or whole calls per event).
Both default to the OpenAI shape, and both have been wrong for a provider here:
Gemini was declared `Snapshot` on the reasoning that each chunk is a whole
response envelope, and the difference is silently-wrong output, not an error. A
provider without a canary entry is a provider nobody is watching.

---

## Unknown *variants*, not just unknown fields

An `extra` map covers a field the crate has not modelled. A vendor adding a
whole new **discriminator** — a content block type, a stream event type, a
role, a response format — lands on a catch-all variant instead.

Those catch-alls are `#[serde(untagged)] Unknown(serde_json::Value)`, not
`#[serde(other)]`. `#[serde(other)]` matches on the tag and then discards the
object: re-encoding a block Anthropic had just sent produced
`{"type":"unknown"}`, losing the real discriminator *and* the payload, which
made the forward-compatibility claim false wherever it mattered most.

The trade is that a *known* variant with malformed required fields also lands
in `Unknown` rather than failing the decode. That is the right way round for
this crate: the canary fails CI when a field the decode depends on disappears,
so the loud signal lives where someone is watching, and the runtime degrades
instead of dropping an entire response.

`tests/lossless_response_tests.rs::unknown_discriminators_round_trip_verbatim`
holds this for every received sum type.

---

## What this does not cover

- **Behavioural changes.** A vendor keeping a field's name but changing its
  meaning — say, `finish_reason` gaining a value that means something new — is
  invisible to a field-name check. Conformance transcripts catch this only if
  someone captures a new one.
- **Captured live transcripts.** The corpus is built from vendors' *documented*
  shapes. `scripts/capture-transcript.py` exists for real captures and writes
  `expect` empty on purpose, so an expectation can never be derived from what
  this implementation just decoded. It needs credentials and billable calls.
- **Undocumented fields.** The canary only sees its upstream sources. Check
  retention at the exact nesting level and through each conversion in use.

### Review of the 26 November 2026 additions

The canary found four additions and every monitored required field. An additive
change alone triggers review. The following dispositions use synthetic fixtures.

| SDK field | Wire shape and disposition |
|---|---|
| Google `audioMetadata`, `documentMetadata`, `spreadsheetMetadata` | Optional input-media preprocessing alongside inline or file data. The adapter rejects all three siblings on inline data. A plain inline part round-trips. The candidate and stream probes reject a compound part before canonicalization or accumulation. Keep these controls unsupported. |
| Mistral `usage.prompt_tokens_details` | The object containing `cached_tokens` and `audio_tokens`, explicit null and absence stay distinguishable in native serialization, canonical usage extras and an accumulated usage event. Retain opaquely. Applications interpreting counters own that interpretation. |

Run `cargo test --locked --features google,mistral --test google_conversion --test mistral_metadata`.
The media sample exercises `Part`. The SDK also declares these fields on
`FunctionResponsePart`; that separate location has no coverage from this probe.
[Google SDK types](https://github.com/googleapis/go-genai/blob/3454baa68563b7ca1e4ada9e84d379d972fd3899/types.go) · [Mistral usage](https://github.com/mistralai/client-python/blob/6e9e31ac6f982c1fdfe177787ded223f458c9f69/docs/models/usageinfo.md)

---

## December 2026 contract review

All required names were present in the December 11 snapshot. Three additions
triggered review. These decisions use local JSON probes.

| Addition | Decision |
|---|---|
| Google [usageMetadata.serviceTier](https://github.com/googleapis/go-genai/blob/5f4fcf05e2d0533830799dcc90796423d662d707/types.go#L4101) | Keep the tier in native usage extras. Canonical and streamed usage project the counts. |
| Google [Part.imageMetadata](https://github.com/googleapis/go-genai/blob/5f4fcf05e2d0533830799dcc90796423d662d707/types.go#L2019) | A mask or base-image annotation can accompany image data. Compound parts remain unsupported, like the other media siblings. |
| llama.cpp [repetition_penalty](https://github.com/ggml-org/llama.cpp/blob/882b189482d5af48c62cda25280992001f4b3720/tools/server/README.md#L561) | Alias on the server's native completion route. The Chat adapter already serializes either spelling individually via extras. Leave selection to callers. |

The response checks omit some request fields. Preserve extended
[Anthropic tool results](https://platform.claude.com/docs/en/agents-and-tools/tool-use/async-tools)
as opaque blocks so that a running call keeps its status. The adapter does
not manage asynchronous execution. Reject explicit Gemini
[cacheControl and store](https://github.com/googleapis/go-genai/blob/5f4fcf05e2d0533830799dcc90796423d662d707/models.go#L1369-L1377)
until the adapter can serialize them. An omitted setting can change cache writes or logging.

Run `cargo test --locked --all-features --test december_contracts --test google_conversion --test provider_stream_golden_tests`
for the supplemental cases, including Mistral request passthrough and OpenAI
Responses unknown item retention. These tests make no inference calls.

---

## The corpus is a published artefact

`conformance/` is not an internal fixture directory. It ships in the crates.io
tarball, as a checksummed tarball on every release, and is documented in
[`conformance/README.md`](conformance/README.md) as a format other
implementations can consume: a JSON Schema, a generated index with per-case
hashes, an explicit `transport` on every stream case, and SSE `event:` names
recorded where a vendor sends them.

That has a maintenance consequence. **A change to a case is a change to
something other people run.** In practice:

- `python3 scripts/build-conformance-index.py` after adding or editing a case;
  CI fails on a stale index, because the index is what a consumer fetches
  instead of walking the tree.
- Cases validate against `conformance/case.schema.json`. Adding an optional key
  is not a format change. Removing or repurposing one is, and bumps
  `FORMAT_VERSION` in the index generator.
- `conformance/examples/replay.py` runs in CI. It is a decoder written from
  OpenAI's documentation with no knowledge of this crate, and it exists so the
  claim "this corpus is replayable outside Rust" is checked rather than
  asserted.

---

## Related

- `conformance/README.md` — the corpus as other implementations see it
- `tests/type_policy.rs` — the enforced policy
- `tests/lossless_response_tests.rs` — the round-trip guarantees
- `scripts/check-vendor-contracts.py` — the canary and drift report
- `conformance/vendor-contracts.json` — the committed baseline you diff
- `COMPATIBILITY.md` — what each provider supports
- `BACKEND_QUIRKS.md` — behaviours that are not in any contract
