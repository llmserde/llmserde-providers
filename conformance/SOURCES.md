# Sources and limits of the distributed corpus

### Mistral metadata regression (2026-10-15)

`tests/mistral_metadata.rs` checks synthetic nullable `logprobs` and
`prompt_logprobs` metadata on a nonstream choice. Locations and the content-list
shape come from the official SDK's
[choice](https://github.com/mistralai/client-python/blob/6229ed96cb5bfcfc9068a11dee5ff357697a8ad9/docs/models/chatcompletionchoice.md)
and [logprobs](https://github.com/mistralai/client-python/blob/6229ed96cb5bfcfc9068a11dee5ff357697a8ad9/docs/models/chatcompletionresponsechoicelogprobs.md)
models, inspected on that date. This regression is outside the 30-case corpus;
it asserts JSON-value metadata retention, not live probability support or stream
accumulation. The canary baseline records the reviewed fields as unmodelled.

### GenerateContent conversion regressions (2026-10-15)

`tests/google_conversion.rs` uses synthetic inputs independently specified from
[Google's Python SDK types at 78f6d3412caaaed44f99ce57be2d16d0b8c407cb](https://github.com/googleapis/python-genai/blob/78f6d3412caaaed44f99ce57be2d16d0b8c407cb/google/genai/types.py):
`GenerateContentResponse._get_text` concatenates text Parts without separators;
`FunctionCall.args` represents structured arguments. Distinct complete calls
must not be merged as argument fragments. The decoder assigns stream-unique
synthetic IDs; these are not native call IDs. Partial-argument markers are
refused. These regressions do not establish live Gemini behavior, signed/native
ID continuation, Vertex partial arguments or Interactions support, and do not
change the authoring corpus count.

The canonical authority is `llmserde-providers/conformance`. Each case's `source`
field distinguishes copied examples from contract-derived synthetic payloads.
The index description is an inventory, not a claim that illustrative IDs, model
names and token counts were observed in a live request. No live request was made
while the corpus was assembled. The corpus format remains 1; it is separate
from the crate version and each upstream API's version.

Primary contracts re-read on 2026-09-07 for the independent replay:

- [OpenAI Chat](https://developers.openai.com/api/reference/cli/resources/chat/subresources/completions/methods/create): assistant content, function call identifiers and stream deltas.
- [OpenAI Responses](https://developers.openai.com/api/reference/cli/resources/responses/methods/create): native output items, function call IDs and lifecycle status.
- [OpenAI streaming events](https://developers.openai.com/api/reference/resources/responses/streaming-events): item/content indices, deltas and final snapshots.
- [Anthropic Messages streaming](https://platform.claude.com/docs/en/build-with-claude/streaming): cumulative usage, separate text/thinking/signature channels and terminal `message_stop`.

These are retrieval dates, not immutable upstream revisions. Existing fixture
source fields retain the previously pinned SDK/OpenAPI revisions where supplied.
New replay code imports no Rust code or generated expected output. It checks the
existing case expectations; it is a deliberately small independent implementation,
not a general provider client. Its Responses path exposes incomplete lifecycle as
native data, and does not claim a usable completed model answer at HTTP EOF.

Passing selected expectations proves those expectations only. Reports use
`fidelity: unknown`. They do not assert JSON-value retention for every field,
original wire-byte preservation, citation retention, signature replay or provider
schema enforcement unless a separate test actually observes that property.
Embedded argument/text strings are compared as strings when asserted; native JSON
objects necessarily have already lost original whitespace and ordering.

Qwen and Kimi remain configurable endpoint targets with no implementation cases
in this corpus. They are unverified. Ollama and llama.cpp fixtures cover only the
named protocol/implementation pairs in `index.json`; no live endpoint, model,
region or server version is verified by a synthetic fixture.

Code and project-authored fixtures use the repository's MIT OR Apache-2.0 licence.
Copied upstream examples retain their source attribution; those licence files do
not relicense third-party material, and redistribution rights for a copied vendor
documentation example rest with its own publisher. No legal clearance is inferred
from public availability of a documentation page.

### Streaming rejection regressions

The 30-case corpus v1 does not express expected decoder errors. Two additional
provider regression inputs in `tests/fixtures/anthropic_stream_error.json` and
`tests/fixtures/anthropic_server_tool_start.json` therefore remain outside that
corpus and its coverage count. Rust stream tests and independent Python controls
assert provider-error rejection and preservation of server-tool ownership. They are contract-derived synthetic inputs,
not live captures. Official sources retrieved September 8, 2026:

- https://platform.claude.com/docs/en/build-with-claude/streaming — errors can arrive within a stream.
- https://platform.claude.com/docs/en/agents-and-tools/tool-use/server-tools — server-tool starts have input JSON deltas; server and caller tools have different ownership.

The canonical path preserves server-tool starts, fragments and results as native
protocol data, never caller tool calls. Independent replay checks the same
ownership distinction. The error followed by message-stop is an adversarial
sequence; these sources do not establish it as normal provider behavior.
Neither test asserts tool execution.

### Decoder integrity regressions

`tests/stream_integrity.rs` and the decoder retained-state regression cover
metadata-only refusals, conflicting tool identities, orphan argument deltas,
legitimate fragments, and indexed mixed Responses content. These synthetic
regressions are separate from the 30-case v1 corpus; they are not live captures.
The conflicting-ID and orphan-delta inputs deliberately violate stream ordering
or identity. The parser rejects them rather than manufacturing a usable call.
Official contracts retrieved September 8, 2026:

- https://developers.openai.com/api/reference/resources/chat/subresources/completions — refusal and tool-call fields.
- https://developers.openai.com/api/docs/guides/function-calling — streamed calls are accumulated by index with identity at the start and later argument fragments.
- https://developers.openai.com/api/reference/resources/responses/streaming-events — text and refusal deltas identify their content positions.
- https://platform.claude.com/docs/en/build-with-claude/streaming — content-block starts precede input deltas.

The Responses mixed-part fixture tests positional reconstruction permitted by the
native representation; it does not establish an observed model output pattern.

Native content capture, explicit replay precedence, sparse caller-tool slots,
partial native input, and direct native round-trip regressions are also executed
in `tests/stream_integrity.rs`; they do not expand corpus v1 coverage claims.
`tool_choice: {"type":"none"}` follows the current official tool-definition
contract: https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools
(retrieved September 8, 2026).

### `openai_chat` streamed tool-call corpus case

`transcripts/openai/stream_tool_call_arguments.json` is a synthetic payload, not
a vendor capture, added to the 28-case v1 corpus. It exercises a `get_forecast`
function call whose arguments arrive as five `delta.tool_calls[0].function.arguments`
fragments split mid-token -- twice inside a key (`loc|ation`, `da|ys`) and once
inside a string value (`Bos|ton, MA`) -- so no single fragment parses as JSON on
its own and only concatenation in arrival order yields the arguments string. The
shape (chunk `object: "chat.completion.chunk"`, `choices[0].index`, `delta`,
`delta.tool_calls[].index`/`id`/`function`) follows the published OpenAI Chat
Completions streaming documentation, retrieved September 15, 2026:
https://developers.openai.com/api/reference/cli/resources/chat/subresources/completions/methods/create
and https://developers.openai.com/api/docs/guides/function-calling (streamed
calls accumulated by index, with identity on the first chunk and argument
fragments on later ones). The independent Python reference decoder's
`decode_stream` for `openai_chat` was fixed alongside this case to reassemble
tool calls by `delta.tool_calls[].index` (first-wins id/name, concatenated
argument fragments); it previously hardcoded an empty `tool_calls` list for
every stream.

### vLLM reasoning and tool-call cases

`transcripts/vllm/response_reasoning.json` and
`transcripts/vllm/stream_reasoning_tool_call.json` are independently authored
synthetic payloads, not outputs generated by the Rust adapter or captured from a
server. Their source is the official vLLM contract, retrieved September 22, 2026:

- https://docs.vllm.ai/en/stable/features/reasoning_outputs/ — current
  `message.reasoning` and `delta.reasoning` spellings, separate from answer
  content; tool calls are extracted from content, not the reasoning channel.
- https://docs.vllm.ai/en/stable/features/tool_calling/ — OpenAI-compatible
  tool-call shapes; actual reasoning/tool support depends on the selected model,
  chat template, server and parser configuration.

These are `openai_chat` cases with implementation `vllm`, not a new protocol.
The response asserts answer text and reasoning separately. The stream asserts
reasoning concatenation and a caller-tool name, ID and arguments reconstructed
from indexed fragments. Model names, IDs, text, token counts and fragment
boundaries are illustrative. Neither case asserts a live vLLM version, model
behavior, tool execution, original-schema enforcement or full-field preservation.
The existing `expect.reasoning_content` vocabulary suffices; format version
remains 1. Alias-collision and malformed-field rejection are separate adapter
and Python regression tests because corpus v1 does not express expected errors.

### MCP-boundary suite

`boundary/` is a sibling suite with its own `boundary.case.schema.json`, its own
`index.json` and its own count. It is **not** part of corpus v1: the 30-case
corpus, its format version, its index hash and every report made against it are
unchanged by it. Nothing in `boundary/` is evidence about a provider.

Its expectations are **decisions, not observations**. A corpus case is
falsifiable against a vendor's published contract; a boundary case records what
a host should do about a proposed tool call, and no vendor document says whether
a host should dispatch arguments that parsed cleanly from a generation that
never terminated. Disagreeing with one is a policy disagreement to argue on the
merits, not a provider or decoder defect. Passing the suite is not MCP
conformance, not evidence about any MCP SDK, server or transport, and not a
live result.

All nine cases are **synthetic** and dated 2026-09-15; each states its `kind`,
`origin` and `dated`, and a `capture` would additionally have to declare
`redacted`. Cases 1 to 5 are translated from the five fixtures of the
`recipes/mcp-host` recipe in llmserde-client at
`dadd47c550d95ccfd20625bb5c0221e3748e8577`, with the argument fragments
extracted from that recipe's own synthetic OpenAI Chat Completions SSE chunks
and the advertised `inputSchema` reproduced as `json_schema_for::<ForecastArgs>()`
generates it. Cases 6 to 9 were authored here:

- an unresolvable `$ref` below the schema root, from JSON Schema 2020-12 core;
  the target URI is deliberately unresolvable under RFC 2606's `.invalid` TLD,
  so an offline validator cannot enforce the advertised schema at all and the
  expected result is `not_run` rather than `passed` or `failed`;
- a schema declaring Draft 2020-12 explicitly and using `prefixItems`, which
  only that dialect defines, taking the ordinary accepted path;
- an admissible proposal bound to a tool that answers `input_required`, from the
  MCP 2026-07-28 `tools/call` result shapes, where `input_required` is an interim
  result on a multi round-trip call rather than a completed one;
- the same admissible proposal answered with a tool execution error, which the
  same result shapes record as a `complete` result carrying `isError: true`, so
  a result is available and unsuccessful rather than absent.

The protocol revision each case names is the revision the binding is stated
against, not a claim that any implementation negotiated it. `tests/boundary_tests.rs`
replays the suite through `parse_with_report` and the `jsonschema` crate;
`examples/replay.py --suite boundary` decides the same cases from the Python
standard library plus an optional `jsonschema` module. Both are checked against
the cases, not against each other.
