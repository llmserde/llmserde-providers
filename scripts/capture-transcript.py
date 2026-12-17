#!/usr/bin/env python3
"""Capture a real provider response into a conformance case.

The corpus is currently built from vendors' documented shapes. A captured
response is stronger evidence, because it is what the API actually sent rather
than what the documentation says it sends. This records one.

    export OPENAI_API_KEY=...
    python3 scripts/capture-transcript.py openai --model gpt-4o-mini \
        --prompt "Reply with the JSON object {\"ok\": true}" \
        --name basic_object

Nothing here runs in CI: it needs credentials and costs money. Run it by hand
when adding coverage, review what it wrote, then commit.

Captured payloads are scrubbed of credentials and of the account-identifying
headers providers echo back. Read the file before committing it anyway — only
you can tell whether a completion contains something that should not be public.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
TRANSCRIPTS = ROOT / "conformance" / "transcripts"

PROVIDERS = {
    "openai": {
        "url": "https://api.openai.com/v1/chat/completions",
        "key_env": "OPENAI_API_KEY",
        "auth": lambda key: {"Authorization": f"Bearer {key}"},
        "source": "captured from api.openai.com/v1/chat/completions",
    },
    "anthropic": {
        "url": "https://api.anthropic.com/v1/messages",
        "key_env": "ANTHROPIC_API_KEY",
        "auth": lambda key: {"x-api-key": key, "anthropic-version": "2023-06-01"},
        "source": "captured from api.anthropic.com/v1/messages",
    },
    "mistral": {
        "url": "https://api.mistral.ai/v1/chat/completions",
        "key_env": "MISTRAL_API_KEY",
        "auth": lambda key: {"Authorization": f"Bearer {key}"},
        "source": "captured from api.mistral.ai/v1/chat/completions",
    },
}

# Fields providers echo back that identify the account or the request, and that
# nothing in the pipeline decodes. Removed before the payload is written.
SCRUB = {"organization", "system_fingerprint", "x-request-id", "request_id"}


def scrub(value):
    """Strip account-identifying fields, recursively."""
    if isinstance(value, dict):
        return {k: scrub(v) for k, v in value.items() if k not in SCRUB}
    if isinstance(value, list):
        return [scrub(v) for v in value]
    return value


def build_body(provider: str, model: str, prompt: str, max_tokens: int) -> dict:
    if provider == "anthropic":
        return {
            "model": model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
    return {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("provider", choices=sorted(PROVIDERS))
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--name", required=True, help="case file name, without .json")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument(
        "--description", default="", help="what this case pins down"
    )
    args = parser.parse_args()

    spec = PROVIDERS[args.provider]
    key = os.environ.get(spec["key_env"])
    if not key:
        print(f"{spec['key_env']} is not set", file=sys.stderr)
        return 2

    body = build_body(args.provider, args.model, args.prompt, args.max_tokens)
    request = urllib.request.Request(
        spec["url"],
        data=json.dumps(body).encode(),
        headers={"content-type": "application/json", **spec["auth"](key)},
    )

    with urllib.request.urlopen(request, timeout=60) as response:
        payload = json.loads(response.read().decode())

    case = {
        "provider": args.provider,
        "description": args.description or f"captured {args.provider} response",
        "source": spec["source"],
        "response": scrub(payload),
        # Left for you to fill in from the vendor's semantics. Deliberately not
        # populated from the response: an expectation derived from the payload
        # this implementation just decoded would prove nothing.
        "expect": {},
    }

    target = TRANSCRIPTS / args.provider / f"{args.name}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(case, indent=2) + "\n")

    print(f"wrote {target.relative_to(ROOT)}")
    print()
    print("Next: fill in `expect` from the vendor's documented semantics, not")
    print("from what llmserde returns, then review the payload for anything")
    print("that should not be published.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
