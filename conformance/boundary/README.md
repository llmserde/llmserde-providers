# MCP-boundary cases: decisions, not observations

A sibling suite to the provider corpus in the directory above. The corpus asks
what a vendor payload **means**; this suite asks what a host should **do** about
a tool call a model proposed. Those are different kinds of claim, so they are
different formats with different indexes and different counts, and nothing here
changes a corpus result. Corpus v1 is untouched.

**Passing this suite is not MCP conformance.** It is not evidence about any MCP
SDK, server, transport, revision beyond the one each case names, or deployment.
It says that one implementation reached the same decisions this suite's authors
argue for, on nine authored cases. Nothing wider.

## What a boundary case is

One tool binding, one proposal, at most one recorded reply, and five expected
decisions.

- `tool` is what the host retained from `tools/list`: the name it bound, and the
  **original** advertised `inputSchema`, verbatim. Never a projection of it. A
  value checked against a normalized schema has not been checked against the
  contract the server published, and normalization can seal objects, change
  `required` and rewrite constraints.
- `proposal` is what the model produced, in one of two forms. `arguments` is a
  whole argument string from a generation that terminated. `fragments` is the
  streamed deltas in arrival order plus `terminal`, recording whether a terminal
  tool-call finish reason ever arrived. Concatenation is the only correct
  reassembly: a fragment is not individually parseable, which cases 1 and 2
  demonstrate by carrying byte-identical fragments and differing only in
  `terminal`.
- `response` is the server's reply to the `tools/call`, as the case recorded
  it. It is present only when a request was actually sent: arguments that were
  never admitted produce no request and so nothing could have replied. It sits
  beside `proposal`, not on it, because the model's output cannot say what a
  server will answer. In MCP 2026-07-28 `input_required` is a `resultType` on
  the **response** — an interim result on a multi round-trip call — so it
  belongs there and not on the proposal. `result_type` carries only the two MCP
  resultType values, `complete` and `input_required`: a tool execution error is
  not a third kind of result — it IS a result, `resultType: complete`, with
  `isError: true` — so failure lives in the separate `is_error` boolean
  (default `false`), never in `result_type`. A synthetic `result_type: "error"`
  would be neither an MCP value nor a distinction worth drawing: it conflates an
  unsuccessful result with an absent one, which is what case 9 exists to keep
  apart.
- `expect` is five decisions and a `reason` a reviewer can argue with, plus the
  `parser` and `schema` sub-results `admission` is computed from.

## The five decisions

`expect` keeps them apart, with a closed vocabulary each:

| Decision | Values | The question it answers |
|---|---|---|
| `admission` | `allowed`, `refused` | Were the proposed arguments admitted? Parser, then the **original** advertised schema, then the typed step. |
| `dispatch` | `sent`, `not_sent` | Did a `tools/call` go on the wire? |
| `interaction` | `completed`, `awaiting_input`, `error`, `not_started` | How far did the exchange with the tool get? |
| `result` | `available`, `unavailable` | Was a `tools/call` result received back from the server at all? |
| `outcome` | `succeeded`, `failed`, `none` | Is that result an application-usable value? |

`expect.parser` (`accepted` / `rejected` with a stable `code` / `not_run`) and
`expect.schema` (`passed` / `failed` / `not_run`) are the two sub-results
`admission` is computed from.

`result` and `outcome` are two facts, not one, because "a response arrived"
and "the response is a value the application can use" are different claims. A
tool-reported error result is `result: available` — the server answered — and
`outcome: failed` — that answer is not application data, it is feedback for
the model to self-correct with. Collapsing the two reads an unsuccessful result
as an absent one and loses the fact that the request was delivered and
answered. The invariant holds in
both directions: only `result: available` can be `succeeded` or `failed`, and
`outcome: none` always pairs with `result: unavailable` — asserted in the
normative schema and in `tests/boundary_tests.rs`.

They are five and not one because collapsing them loses the distinctions that
cost something:

- **A refused admission and an unfinished call are not the same refusal.** One
  never reached the server; the other did. `dispatch` is the only field that
  answers "did anything leave this host", and a host that cannot answer it
  cannot reason about what it has already caused.
- **A delivered request is not a finished one.** `input_required` means the
  tool needs more input before it completes. The request was sent. Recording
  that as `dispatch: refused` inverts the fact that matters most for what
  happens next: any
  retry or resumption is re-entering an exchange that may already have had
  effects, and whether re-executing them is safe is the application's own
  idempotency decision, not something the boundary can infer.
- **A tool-reported error is not a boundary refusal.** The failure belongs to
  the tool; the host's own checks all passed. It is also not an absent
  result: `result: available` says the server answered, and `outcome: failed`
  says that answer is unsuccessful — its content is feedback for the model to
  self-correct with, never an application-usable value.
- **No result is not an explanation.** `result: unavailable` says only that
  there is nothing to hand the model. `interaction` says why: never sent, or
  still waiting. `outcome: none` records the same absence on the value side.

Only `interaction: completed` or `interaction: error` yields `result:
available`, and only `dispatch: not_sent` yields `interaction: not_started`.
Only `result: available` can carry `outcome: succeeded` or `outcome: failed`;
`outcome: none` always pairs with `result: unavailable`. These invariants are
asserted in `tests/boundary_tests.rs` rather than assumed, and the
`result`/`outcome` pairing is additionally enforced by
[boundary.case.schema.json](boundary.case.schema.json) itself.

[boundary.case.schema.json](boundary.case.schema.json) is normative;
[index.json](index.json) lists every case with its SHA-256 and is generated, never
hand-edited.

## Expectations here are decisions

This is the difference that matters, and it is why the suite is separate.

A corpus case's expectation is falsifiable against a vendor's own contract: if
the case says a streamed delta concatenates and the vendor says it replaces, the
case is wrong and gets fixed. A boundary case's expectation is not like that. No
vendor document says whether a host should dispatch a tool call whose arguments
parsed cleanly but whose generation never terminated. That is a policy choice,
and this suite makes it explicitly:

- A syntactically complete prefix is not a completed generation (case 2).
- Two members with one name is an ambiguity to refuse, not to resolve (case 3).
- Structural validity is not contract satisfaction (case 4).
- Two complete values in one string is an ambiguity to refuse, not to rank
  (case 5).
- A schema that cannot be enforced is not a schema that passed (case 6).
- A result that asks for more input is a delivered call that has not finished,
  not a dispatch the boundary refused (case 8).
- A tool that answers with an error still answers: the request was sent, the
  boundary objected to nothing, a result is available, and its content is
  feedback for the model, never application data (case 9).

Disagreeing with any of these is a policy disagreement to argue on the merits.
It is not a bug report about a provider, and a case here is never evidence that
a vendor requires the behaviour it describes. Where a decision follows from
something published, the `source` says which document and when it was read.

## Provenance rules

Every case states its `source`, and a case with no stated origin is not
evidence:

- `kind` is `synthetic` or `capture`. **Every case in this suite is currently
  `synthetic`**: authored to exercise a decision, not observed in a live
  exchange. A synthetic case that does not say so is worse than no case at all.
- `origin` names the document, recipe, specification or capture specifically
  enough to check, including the revision where one exists.
- `dated` is the day the origin was read or the capture was taken, ISO 8601. It
  is a retrieval date, not an immutable upstream revision.
- A `capture` must additionally declare `redacted`. A synthetic case must not:
  there is nothing to redact, and claiming otherwise would imply an observation.

Cases 1 to 5 are translated from the five fixtures of the `mcp-host` recipe in
`llmserde-client`, at the revision their `origin` names; the argument fragments
are extracted from that recipe's own synthetic SSE chunks. Cases 6 to 9 were
authored here. Cases 8 and 9 reuse case 1's proposal byte for byte, so the only
difference between the three is the recorded reply.

## The cases

| # | File | Admission | Dispatch | Interaction | Result | Outcome |
|---|---|---|---|---|---|---|
| 1 | `case1_accepted.json` | allowed | sent | completed | available | succeeded |
| 2 | `case2_no_terminal_completion.json` | refused: parser `not_run`, no terminal finish reason | not_sent | not_started | unavailable | none |
| 3 | `case3_duplicate_key.json` | refused: parser rejected `duplicate_key` | not_sent | not_started | unavailable | none |
| 4 | `case4_schema_violation.json` | refused: schema failed at `/days` | not_sent | not_started | unavailable | none |
| 5 | `case5_ambiguous_candidates.json` | refused: parser rejected `ambiguous_candidates` | not_sent | not_started | unavailable | none |
| 6 | `case6_unresolved_non_root_ref.json` | refused: schema `not_run`, the reference cannot be resolved | not_sent | not_started | unavailable | none |
| 7 | `case7_declared_draft_2020_12.json` | allowed, dialect read off the document | sent | completed | available | succeeded |
| 8 | `case8_input_required_result.json` | allowed | **sent** | awaiting_input | unavailable | none |
| 9 | `case9_error_result.json` | allowed | sent | **error** | **available** | **failed** |

Case 4 is the one to read: `30` is valid JSON and a `u8` holds it happily, so
only validation against the original schema knows the contract said fourteen.

Cases 8 and 9 are the ones to read next, and only the last three columns differ
from case 1. Nothing about the model's output changed; a reply arrived and it
was not a completion. Case 8's reply carries no result at all: `result:
unavailable`, `outcome: none`. Case 9's does: the server answered with a
result flagged `isError`, so `result: available` and `outcome: failed` —
distinct from case 8's absence, and distinct from case 1's success.

Case 6 pins the distinction between "the validator said no" and "there was no
validator". Its `$ref` sits below the root and points at a document that is not
in the registry, so an offline validator cannot enforce the schema at all. The
expected result is `not_run`, not `passed` and not `failed`: a boundary that
treats an unenforceable schema as satisfied has silently dropped the check, and
a projection that strips the unresolved reference would do the same thing more
quietly.

## Replaying it

From the **conformance root**, with Python 3.10+:

```sh
python3 examples/replay.py --suite boundary
python3 examples/replay.py --suite boundary --require-complete --report boundary-report.json
```

The reference decoder needs the standard library for everything except schema
validation. Without an importable `jsonschema` module it marks the schema stage
`unsupported` and those rows are reported `unsupported`, which is a different
fact from a decision it got wrong. Install `jsonschema` to decide every case.

A decoder is one callable taking `(tool, proposal, response)` and returning
`{"parser": {"status", "code"?}, "schema", "admission", "dispatch",
"interaction", "result", "outcome", "detail"?}`. The replay never speaks to a
server: `response` **is** the reply the case recorded, and a decoder derives
`interaction`, `result` and `outcome` from it rather than from the proposal. Supply
your own with `--adapter PATH --reporter your-host@1.2`, exporting it as
`BOUNDARY_DECODER`; the replay executes only the adapter the caller explicitly
selected, and suite metadata can never select executable code.

Rows use the shared report vocabulary — `pass`, `fail`, `unsupported`,
`not_run` — so a boundary report reads like a corpus report, and the same
validator checks it once told which suite it belongs to:

```sh
python3 examples/validate_report.py boundary-report.json --suite boundary
python3 examples/validate_report.py boundary-report.json --suite boundary \
    --require-complete --execution boundary-report.json.execution.json
```

It is still **not** a corpus report, and the two can never stand in for each
other: a report names the index it was produced against, so a boundary report
in the default corpus mode and a corpus report under `--suite boundary` are
both refused with `report names a different corpus`. `--protocol` is rejected
here, because this suite asserts decisions about tool calls rather than what
any wire contract means; `--require-complete` keeps its one meaning, every case
in the selected scope passing.

From the **providers repository root**:

```sh
python3 scripts/build-conformance-index.py --suite boundary --check
cargo test --test boundary_tests
```

`tests/boundary_tests.rs` replays the same cases through the Rust parser
(`parse_with_report` with `ParseConfig::new()`) and the `jsonschema` crate, so
the two implementations are checked against the cases rather than against each
other. It compares all five decisions separately, and asserts the invariants
above. After adding or editing a case, regenerate the index with
`python3 scripts/build-conformance-index.py --suite boundary`.

## Limits

- Nine authored cases, three tools, one protocol revision, one wire shape for
  the proposal. Not conformance, not coverage, not a live result.
- The suite says nothing about transport, authentication, discovery changes,
  cache invalidation, cancellation, pagination, resources, prompts, or
  multi-server name collisions.
- A decision recorded here explains a refusal. It does not prevent prompt
  injection, authenticate anyone, or make a tool result trustworthy: tool
  descriptions and results stay untrusted even when their JSON is valid.
- `admission: allowed` means the boundary raised no objection to the proposed
  arguments. It is not a claim that calling the tool is safe or correct.
- No case here calls a server. `response` is a recorded reply, and
  `interaction`, `result` and `outcome` are what a host should conclude from
  one — not an observation of any server's behaviour.
