# Shared tests for LLM protocol handling

Language-neutral fixtures and scoped reports for checking how software interprets
model-provider responses and streams. Replay against your own implementation,
inspect the expectations and their sources, and contribute a case when you find
a disagreement. Offline replay requires Python 3.10+ and its standard library;
no Rust, llmserde package, project account, model endpoint or paid call is needed.

The [surface registry](provider-registry.json) and its [JSON Schema](provider-registry.schema.json)
identify codecs, client profiles and open contribution targets. Each observation
names its scope and source. Relative source paths resolve at the provider Git
revision in the distribution’s `SOURCE.json`, including files outside this archive.
Reviewed upstream declarations carry immutable commits and SHA-256 digests.
The registry is an evidence catalogue separate from either fixture index.

**Authoring:** [llmserde-providers/conformance](https://github.com/llmserde/llmserde-providers/tree/main/conformance).
**Distribution:** [llmserde-conformance](https://github.com/llmserde/llmserde-conformance),
generated from that authority. Direct mirror edits are overwritten by the next
export; contributions go to the authoring repository.

## Run from the distribution root

```sh
python3 examples/replay.py --report independent-report.json
python3 examples/validate_report.py independent-report.json
```

In the providers checkout, first `cd conformance` to use those same commands.
The reference replay currently reports **27 pass, 3 unsupported** from **30 cases**.
Google (two cases) and native Ollama (one) are unsupported by this reference
implementation. A normal successful exit means a nonempty scoped run without
failed assertions; it does **not** mean complete-suite conformance.

```sh
python3 examples/replay.py --require-complete
```

That command intentionally exits unsuccessfully with the current reference
implementation because three cases are unsupported. Filtering with
`--protocol openai_chat` records other cases as `not_run`; with that option,
`--require-complete` evaluates every case in the selected protocol scope. The
report still states that the whole corpus is incomplete. Missing selected
features, empty selections, wrong fixture hashes or missing files cannot produce
a complete selected run.

The report has a companion `independent-report.json.execution.json` identifying
the runner bytes, report/schema/index hashes, source snapshot when available,
Python/environment and selected configuration. Preserve both files. It is an
execution record, not a cryptographic attestation or independent audit.

## Connect another implementation

Adapt your implementation's output to the observations asserted by each case.
**You do not need to change your SDK's public API or adopt Rust types.**
`examples/replay.py` exposes `run(root, protocols=None, decoders=None, reporter=None)`; `decoders`
maps a protocol to a pair of non-streaming and streaming observation functions.
Use that example or your own language/test framework. Supplying custom decoders
requires an explicit `reporter="your-sdk@version"`; they cannot silently inherit
the reference replay's identity. A decoder may raise `NotImplementedError` with
a reason for an unsupported case. Other ordinary exceptions become failed rows;
interrupts are not swallowed.

The built-in reference includes an explicit `openai_chat`/`vllm` mapping for
native `reasoning` into the existing `reasoning_content` observation, separate
from answer text. Its two cases are synthetic, not live-server captures.
Custom adapters still receive all selected Chat cases through their own mapping;
the reference implementation does not fill in missing observations for them.

A trusted local Python bridge can export `DECODERS` and run directly:

```sh
python3 examples/replay.py --adapter /path/to/your_adapter.py --reporter your-sdk@1.2 --protocol openai_chat --report sdk-report.json
python3 examples/validate_report.py sdk-report.json --protocol openai_chat --execution sdk-report.json.execution.json --adapter /path/to/your_adapter.py
```

The replay executes the adapter explicitly selected by the caller; never run
unreviewed adapter code. Corpus metadata cannot import executable code. The
validator only hashes the supplied adapter and does not execute it. It verifies
report, runner, schema, corpus and adapter byte identities, attribution and scope.
An execution file whose identity does not match this distribution is refused;
use the actual distribution from that execution. This is reproducibility checking,
not attestation or proof that a submitted implementation is honest.

Each case lives under `transcripts/`, with protocol, hosting implementation,
provenance in `source`, input (`response` or extracted `stream` frames), and
nonempty `expect`. [case.schema.json](case.schema.json) defines the vocabulary;
[index.json](index.json) identifies paths, hashes and derived coverage.
Observations such as `text`, `reasoning_content`, `tool_calls`, `finish_reason`, `status` and `usage`
are harness fields, not a universal SDK API.

- Frames are extracted SSE data or complete NDJSON payloads, **not raw HTTP or
  framing bytes**. Transport, UTF-8 fragmentation and cancellation need separate tests.
- Streaming text/tool arguments may be deltas or snapshots according to the
  named protocol; don't guess from repeated text. The Google repeated `ha`
  case catches a repeated delta being dropped as if it were a duplicate.
- JSON comparison distinguishes booleans from numbers, ignores object member
  order and retains array order. Numeric spelling is not a wire-byte oracle.
- Embedded argument/text strings are compared exactly when asserted. An argument
  originally represented as a native object has no original string spelling:
  the reference adapter renders sorted compact JSON for that observation. This
  is a harness convention, not vendor-required whitespace; document your mapping.
- Correct decoding of native Responses `failed` or `incomplete` status is distinct
  from malformed-input rejection and from an application's acceptance decision.
- The example is independent of Rust conversion code, but maintained within
  llmserde. It is not evidence of independent external adoption.

## Replay through an external SDK

The optional [OpenAI Python bridge](examples/openai_sdk/README.md) executes the
installed SDK's response parser and stream accumulator against the seven Chat
cases, with a reviewed dependency lock and negative controls on SDK outputs.
The two vLLM cases additionally assert reasoning read from SDK-returned objects,
including the SDK's accumulated stream result; a reasoning-only corruption
control makes both fail.
This bridge is maintained by llmserde; the SDK is maintained externally. It is
not yet independent adoption or a live-provider result. The other 23 cases remain
not run for that bridge. The default reference replay needs none of these packages.

Use `--dependency-lock PATH` when recording an SDK execution to retain its lock
hash and installed distribution versions. Supply the same file to the validator
with `--execution`; a mismatched or missing lock is refused. These are identity
checks, not a claim that the validator's own environment matches the SDK's.

## Validate submitted reports

[report.schema.json](report.schema.json) specifies structure. The standalone
checker additionally verifies index inventory/hashes, corpus identity, real and
unique case IDs, selected scope, missing cases and completeness:

```sh
python3 examples/validate_report.py independent-report.json
python3 examples/validate_report.py independent-report.json --require-complete
```

Structural validity is not success: the first command can accept a truthful
report containing failures or missing cases and displays them. The second fails
unless every selected case passed. For a filtered report, supply the matching
`--protocol` options; a complete selected scope is not a complete whole corpus.

Statuses remain `pass`, `fail`, `unsupported`, `not_run`. Preservation is separate:
`unknown`, `canonicalized`, `lossy`, `exact`. Passing selected fields does not
measure arbitrary preservation. An `exact` row must declare `preservation.scope`,
`preservation.equality`, and an identifiable `preservation.oracle`. A failed,
unsupported or not-run row needs a nonempty reason. Checking those declarations
cannot prove that an oracle ran or is correct; review the referenced evidence
before presenting public third-party results.

The report schema enforces these declarations rather than leaving them to prose,
so an exact row without them is refused. The case format remains v1; status/fidelity vocabulary and existing unknown-fidelity reports are
unchanged. No rejection expectation is silently added to v1.

## The MCP-boundary suite

[boundary/](boundary/README.md) is a **sibling suite, not part of this corpus**.
A corpus case says what a provider payload means, which is an observation about
a wire contract. A boundary case says what a host should do about a tool call a
model proposed -- admit the arguments or refuse them, put a request on the
wire or not, and what a reply that is not a completion means -- which is a
policy decision. Keeping them apart is the point: a decision recorded as corpus
evidence would read as a claim about a vendor.

It has its own [case schema](boundary/boundary.case.schema.json), its own index
and its own count. The 30-case corpus, its format, its index hash and every
existing report are untouched by anything in it.

```sh
python3 examples/replay.py --suite boundary
```

The reference boundary decoder is one callable taking `(tool, proposal,
response)` and returning five separate decisions -- admission, dispatch,
interaction, result and outcome -- because a delivered call that has not
finished is not a request that was never sent, and a tool-reported error
result is not the same as no result at all: `result` says whether a
`tools/call` result was received, and `outcome` says separately whether it is
an application-usable value. It needs only the standard library except for
schema validation: without an importable `jsonschema` module it marks that stage
`unsupported`, which is a different fact from deciding a case wrongly. Rows use
the same `pass`/`fail`/`unsupported`/`not_run` vocabulary, so the same validator
checks a boundary report once told which suite it is:

```sh
python3 examples/validate_report.py boundary-report.json --suite boundary
```

A report names the index it was produced against, so the two suites' reports
still cannot stand in for each other: a boundary report in the default corpus
mode, and a corpus report under `--suite boundary`, are both refused.
**Passing the boundary suite is not MCP conformance**; see its README for the
decisions it takes and the claim limit.

## Contribute one case, without building Rust

Open an issue or PR in the
[authoritative providers repository](https://github.com/llmserde/llmserde-providers/issues),
under `conformance/`. A contribution can be a source correction, a synthetic
counterexample, a reviewed redacted capture, or a limitation. Include the intended
observation and why it follows from the source, rather than deriving expectations
from the decoder under test. Disclose affiliation when relevant; reproducible
corrections are reviewed on evidence, regardless of sponsorship.

In the **providers repository root** (these authoring scripts are not shipped in
the mirror), the narrow offline checks are:

```sh
python3 scripts/build-conformance-index.py --check
python3 conformance/examples/replay.py
python3 scripts/test_replay.py
```

The boundary suite has the same two, with `--suite boundary`, plus
`cargo test --test boundary_tests`.

After adding/changing a case, regenerate with
`python3 scripts/build-conformance-index.py` (add `--suite boundary` for that
suite), inspect the resulting coverage, then run the checks. No sibling Rust checkout or
paid API key is required. See [SOURCES.md](SOURCES.md) for provenance and limits.

## Identity, scope and distribution

Pin the exact source or release archive; package version, corpus format and vendor
API version are different axes. Generated `SOURCE.json` names the source SHA,
dirty state, package version, corpus format and index hash. Only clean source is
release evidence. The index hash identifies fixtures, not the runner or schema;
retain the execution companion too.

The canonical corpus has 30 cases. Qwen/Kimi and other configurable endpoints
without cases are unverified. A fixture does not prove live endpoint behavior,
strict schema enforcement, universal preservation or complete vendor API coverage.
[Vendor contract sources](vendor-contracts.json) support a separate upstream
canary; documentation drift is not automatically a provider or decoder defect.

From the **providers repository root**, build a distribution locally without publishing:

```sh
python3 scripts/package-conformance.py --version 0.1.0 --out /tmp/corpus-dist
```

Verify the emitted `.sha256`, extract the archive, and run the distribution-root
commands above. The archive and generated mirror use the same rendered README;
the release workflow copies the archive and does not invent a second onboarding
page.

Project code and project-authored fixtures are MIT OR Apache-2.0. Upstream-derived
examples retain attribution; project licence files do not grant redistribution
rights to third-party material, and no clearance for it is inferred here. See
[SOURCES.md](SOURCES.md) for the per-case provenance this rests on.

## Standalone input and output policy

The v1 runner validates every indexed case before calling any decoder. It rejects
ambiguous duplicate JSON members, non-finite numbers (including overflow), invalid
closed-v1 structures, conflicting payload forms and invalid expectation types.
This is corpus-input validation, not a decoder failure. The compact checker is
compared with the normative case schema using a test-only Draft 2020-12 validator;
the distributed reference replay still needs only Python's standard library.
Each JSON document is limited to 16 MiB and 128 nesting levels by local-tool policy.
Embedded provider/text strings are not parsed or rewritten by case validation.

Report and companion destinations must both be new. Existing files, symlinks and
hardlink aliases are refused, including inputs and earlier evidence. Choose a new
filename for each run; there is no overwrite flag. Both files are staged before
publication, installed without replacement, and the report is published last.
A crash may leave a companion alone; it is not a complete execution record. Verify
the report and companion together. These operations do not claim a transactional
filesystem or protection against arbitrary concurrent directory replacement.

The SDK bridge restores one `data:` field per unfolded LF data line. It preserves
Unicode and JSON whitespace, refuses CR/LF in event names, and rejects literal CR
in unfolded data rather than silently changing it. Escaped JSON `\r` is unchanged.
See [SSE framing](https://html.spec.whatwg.org/dev/server-sent-events.html), read
September 9, 2026. This policy does not change the provider corpus v1 expectations.

### Reference observation and resource scope

The Python Chat example observes choice index **0** in both response and stream
paths; array order and interleaving do not combine alternatives. This is the
example's observation policy, not a required SDK public API.

The native Responses reference replay applies local defensive budgets before
index-driven allocation: indices must be non-boolean integers in `[0, 1024)`,
content storage is limited to 4096 slots, and each stream is limited to 10,000
events and 16 MiB of extracted UTF-8 payloads. Exceeding these budgets raises a
`reference resource policy` error. These are example-runner limits, not vendor
protocol limits or a new corpus format.

The Anthropic reference rejects any event after `message_stop`; terminal content
cannot be mutated by a malformed tail. Responses content budgets apply to
whole-item, whole-response and terminal snapshots as well as incremental parts;
replacing an item releases its previous content-slot charge.
