# Replay through an actual external SDK

This project-maintained bridge evaluates **OpenAI Python 3.10.0**, an externally
maintained SDK. It is not an independently maintained consumer, provider
endorsement, live OpenAI/HF request or public deployment observation.

The seven `openai_chat` cases exercise actual `OpenAI.chat.completions.create`
response decoding and `OpenAI.chat.completions.stream` /
`ChatCompletionStream.get_final_completion` accumulation. An HTTPX2 MockTransport
supplies the case response bytes. Streaming restores SSE envelopes around the
existing payloads; the SDK parses and accumulates them. The bridge does not read
expectations, invoke llmserde conversion code, or implement another SSE parser.
Its observation mapping reads fields of the returned SDK objects, including the
native vLLM `reasoning` extension retained by this SDK version. Reasoning is not
reassembled by the bridge; streaming observations come from the SDK's final
completion object.

## Fresh environment

The checked lock contains the resolved dependency versions and wheel hashes for
**CPython 3.12 / Linux x86_64**. Other environments require their own reviewed lock;
they do not inherit this result. The standard-library reference replay remains
usable without installing this SDK. Python's venv/pip tooling is a prerequisite
for this optional SDK experiment.

From the corpus/distribution root:

```sh
python3.12 -m venv /tmp/llmserde-sdk-consumer
/tmp/llmserde-sdk-consumer/bin/python -m pip install --require-hashes -r examples/openai_sdk/requirements.lock
/tmp/llmserde-sdk-consumer/bin/python examples/openai_sdk/test_framing.py
/tmp/llmserde-sdk-consumer/bin/python examples/replay.py --adapter examples/openai_sdk/adapter.py --reporter openai-python@3.10.0 --protocol openai_chat --dependency-lock examples/openai_sdk/requirements.lock --report /tmp/sdk-report.json
python3 examples/validate_report.py /tmp/sdk-report.json --protocol openai_chat --require-complete --execution /tmp/sdk-report.json.execution.json --adapter examples/openai_sdk/adapter.py --dependency-lock examples/openai_sdk/requirements.lock
/tmp/llmserde-sdk-consumer/bin/python examples/openai_sdk/verify.py --out /tmp/sdk-negative-controls
```

The output directory for the verifier must be new. The selected result is **seven
passes**, with **23 cases not run**. This is a complete selected Chat scope, not a
complete 30-case corpus result. The hosting implementations attached to those
fixtures are OpenAI, Mistral, llama.cpp and vLLM; replaying their JSON is not a live
claim about any of those deployments or Hugging Face.

After acquiring the wheels, installation may also use a local wheel directory:
`pip install --no-index --find-links /path/to/wheels --require-hashes -r ...`.
Replay and verification require no network or real credentials. The bridge uses a
synthetic key and an in-memory transport with environment proxies disabled and
retries set to zero. It never dispatches requests to a network endpoint.

## What makes this a test of the SDK

`test_framing.py` drives the SSE framing regressions through the installed SDK.
`verify.py` observes seven calls to the SDK's create method and three calls to its
stream finalizer. It then corrupts returned **SDK objects** at those entry points:

- Corrupting non-streaming SDK content makes four cases fail.
- Corrupting the SDK's accumulated stream text makes all three stream cases fail.
- Corrupting only SDK-returned reasoning makes the two vLLM cases fail, while
  answer text and tool arguments remain unchanged.

The corpus and bridge mapping are unchanged during these controls. Patches are
process-local and restored; neither installed package files nor shared fixture
files are mutated. These checks establish that the measured path runs through the
SDK rather than a new parser mislabeled with its name.

The execution companion identifies the adapter, runner, schemas, corpus and lock
bytes, plus installed distribution versions. The verifier records the target
entry points, options and selected imported-module hashes. A lock identity alone
is not proof that packages were installed from it; the recorded fresh install
uses `--require-hashes`, and the verifier checks installed versions against each
pin. The validator compares supplied evidence bytes; it does not require its own
Python environment to contain the SDK or attest to honest execution.

No SDK code is bundled into the corpus. The bridge is project-authored; installed
packages retain their own licenses and are acquired separately. Initial dependency
acquisition is not an air-gapped installation claim.

Primary source read September 9, 2026:
[official OpenAI Python SDK documentation](https://developers.openai.com/api/reference/python).
The exact installed 3.10.0 SDK source supplies the method identities recorded in
verification evidence. Corpus expectations retain their existing provenance.
The expanded seven-case bridge and all three negative controls were executed
September 22, 2026 against that same hash-pinned SDK version, with no live request.
