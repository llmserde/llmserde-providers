#!/usr/bin/env python3
"""Generate `conformance/index.json` from the transcripts on disk.

The corpus is meant to be replayed by implementations in other languages. Those
consumers should not have to walk a directory tree, guess the case format, or
diff whole files to notice a case changed — so the index states, in one fetch:
what cases exist, which contract each covers and who served it, whether it is a
response or a stream, what it asserts, and the SHA-256 of each file.

    python3 scripts/build-conformance-index.py            # write the index
    python3 scripts/build-conformance-index.py --check     # fail if it is stale

`--check` is what CI runs, so an added case with no index entry is a failure
rather than a silent omission from the published dataset.

The MCP-boundary suite beside the corpus has its own case format and its own
index, generated the same way and kept in the same script so that one command
cannot quietly stop covering the other:

    python3 scripts/build-conformance-index.py --suite boundary
    python3 scripts/build-conformance-index.py --suite boundary --check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
TRANSCRIPTS = ROOT / "conformance" / "transcripts"
INDEX = ROOT / "conformance" / "index.json"

# The boundary suite is a sibling of the corpus, not part of it: its cases are
# decisions a host should reach, the corpus's are observations about a wire
# contract. Separate root, separate schema, separate index, separate count.
BOUNDARY = ROOT / "conformance" / "boundary"
BOUNDARY_CASES = BOUNDARY / "cases"
BOUNDARY_INDEX = BOUNDARY / "index.json"

# Bumped when the *shape* of a case changes in a way a consumer must handle.
# Adding an optional key is not a format change; removing or repurposing one is.
FORMAT_VERSION = 1

# What each `protocol` is on the wire, for a consumer mapping it onto their own
# adapter. These are contracts, not vendors: several implementations speak
# `openai_chat`, and one implementation may speak more than one of these.
PROTOCOLS = {
    "openai_chat": "OpenAI Chat Completions, `POST /v1/chat/completions`",
    "openai_responses": "OpenAI Responses, `POST /v1/responses`",
    "anthropic_messages": "Anthropic Messages, `POST /v1/messages`",
    "google_generate_content": "Google Gemini `generateContent` / `streamGenerateContent`",
    "ollama_native": "Ollama's native surface, `POST /api/chat` (NDJSON)",
}

# Who served the payload.
IMPLEMENTATIONS = {
    "openai": "OpenAI",
    "anthropic": "Anthropic",
    "google": "Google",
    "mistral": "Mistral",
    "llama_cpp": "llama.cpp server",
    "ollama": "Ollama",
    "vllm": "vLLM",
    "qwen": "Alibaba Qwen / Model Studio",
    "kimi": "Moonshot Kimi",
}


def build() -> dict:
    cases = []
    for path in sorted(TRANSCRIPTS.rglob("*.json")):
        raw = path.read_bytes()
        case = json.loads(raw)
        cases.append(
            {
                "path": path.relative_to(ROOT / "conformance").as_posix(),
                "protocol": case["protocol"],
                "implementation": case["implementation"],
                "kind": "stream" if "stream" in case else "response",
                "transport": case.get("transport"),
                "frames": len(case["stream"]) if "stream" in case else None,
                "description": case["description"],
                "source": case["source"],
                "asserts": sorted(case.get("expect", {})),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        )

    protocols = sorted({case["protocol"] for case in cases})
    implementations = sorted({case["implementation"] for case in cases})

    # The cross product actually covered, which is the question the corpus
    # exists to answer: not "do we support Qwen" but "which contracts has Qwen
    # been shown to speak correctly, and where does it diverge".
    #
    # Derived from the cases on disk and never declared. The enums in
    # case.schema.json are vocabulary the format can describe; an entry here
    # means a case exists. Those must not be allowed to drift into each other:
    # an implementation named in the schema with no case must not appear
    # supported, which is precisely what will happen the first time someone
    # hand-maintains this map.
    coverage = {}
    for case in cases:
        coverage.setdefault(case["protocol"], set()).add(case["implementation"])

    return {
        "corpus": "llmserde-conformance",
        "format_version": FORMAT_VERSION,
        "schema": "case.schema.json",
        "license": "MIT OR Apache-2.0",
        "description": (
            "Provider wire-format payloads copied or synthesized from each vendor's own "
            "published contract, with the canonical values any correct "
            "implementation must produce from them. Language-neutral: the "
            "cases are plain JSON and assert provider-agnostic results, not "
            "agreement with any one implementation. Each case names the "
            "contract it speaks (`protocol`) separately from who served it "
            "(`implementation`), because the same implementation often speaks "
            "several contracts and the same contract is served by many."
        ),
        "protocols": {name: PROTOCOLS[name] for name in protocols},
        "implementations": {name: IMPLEMENTATIONS[name] for name in implementations},
        "coverage": {
            protocol: sorted(names) for protocol, names in sorted(coverage.items())
        },
        "case_count": len(cases),
        "cases": cases,
    }


def build_boundary() -> dict:
    """Index the MCP-boundary suite: one entry per decision case, hashed.

    The fields recorded are the ones a consumer needs in order to select cases
    without opening them -- which tool is bound, which protocol revision the
    binding is stated against, which proposal form the case uses, what the
    server replied, and what it expects -- plus the SHA-256 that makes an
    edited case visible. The five expected decisions are listed separately for
    the same reason the cases keep them apart: a consumer selecting, say, every
    case that reaches the wire must not have to infer it from one verdict.
    """
    cases = []
    for path in sorted(BOUNDARY_CASES.rglob("*.json")):
        raw = path.read_bytes()
        case = json.loads(raw)
        proposal = case["proposal"]
        cases.append(
            {
                "path": path.relative_to(BOUNDARY).as_posix(),
                "protocol_revision": case["protocol_revision"],
                "tool": case["tool"]["name"],
                "proposal": "fragments" if "fragments" in proposal else "arguments",
                "fragments": len(proposal["fragments"]) if "fragments" in proposal else None,
                "terminal": proposal.get("terminal", True),
                # The recorded reply to `tools/call`, or null when no request
                # was sent and there is therefore nothing to have replied.
                "response": (case.get("response") or {}).get("result_type"),
                "description": case["description"],
                "source_kind": case["source"]["kind"],
                "expect": {
                    "parser": case["expect"]["parser"]["status"],
                    "parser_code": case["expect"]["parser"].get("code"),
                    "schema": case["expect"]["schema"],
                    "admission": case["expect"]["admission"],
                    "dispatch": case["expect"]["dispatch"],
                    "interaction": case["expect"]["interaction"],
                    "result": case["expect"]["result"],
                    "outcome": case["expect"]["outcome"],
                },
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        )

    # Derived, never declared, for the same reason as the corpus's `coverage`:
    # a revision or a tool named nowhere in the cases must not look covered.
    revisions = sorted({case["protocol_revision"] for case in cases})
    tools = sorted({case["tool"] for case in cases})

    return {
        "suite": "llmserde-boundary",
        "format_version": FORMAT_VERSION,
        "schema": "boundary.case.schema.json",
        "license": "MIT OR Apache-2.0",
        "description": (
            "Tool bindings and proposed arguments for them, with the decision a "
            "host is expected to reach at the model boundary. These are policy "
            "decisions about what to do with a proposal, not observations about "
            "what a vendor payload means, and passing them is not MCP "
            "conformance. The provider corpus beside this suite is unaffected "
            "by anything here: separate format, separate index, separate count."
        ),
        "protocol_revisions": revisions,
        "tools": tools,
        "case_count": len(cases),
        "cases": cases,
    }


SUITES = {
    "corpus": (build, INDEX, "python3 scripts/build-conformance-index.py"),
    "boundary": (
        build_boundary,
        BOUNDARY_INDEX,
        "python3 scripts/build-conformance-index.py --suite boundary",
    ),
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit non-zero if the committed index is not what the corpus produces",
    )
    parser.add_argument(
        "--suite",
        choices=sorted(SUITES),
        default="corpus",
        help="which suite to index: the provider corpus, or the MCP-boundary suite",
    )
    args = parser.parse_args()

    builder, destination, command = SUITES[args.suite]
    index = json.dumps(builder(), indent=2, sort_keys=False) + "\n"
    relative = destination.relative_to(ROOT)

    if args.check:
        current = destination.read_text() if destination.exists() else ""
        if current != index:
            print(
                f"{relative} is stale. Regenerate it:\n    {command}",
                file=sys.stderr,
            )
            return 1
        print(f"{relative} is current ({json.loads(index)['case_count']} cases)")
        return 0

    destination.write_text(index)
    print(f"wrote {relative} ({json.loads(index)['case_count']} cases)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
