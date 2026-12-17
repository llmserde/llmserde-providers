#!/usr/bin/env python3
"""Compare our provider types against vendors' published contracts.

The audit's central finding was that passing tests did not establish vendor
compatibility, because the fixtures encoded the implementation's assumptions.
This is the other half of the answer: fetch each vendor's own published schema
and report fields they define that we do not model.

A vendor adding a field needs review: many native structs preserve it in `extra`,
but not every enum or canonical projection does. The check exits non-zero on drift
and names the fields. It also fails when a field we rely on *disappears*,
because that means our decode is about to break.

    python3 scripts/check-vendor-contracts.py                   # live check
    python3 scripts/check-vendor-contracts.py --offline         # baseline only
    python3 scripts/check-vendor-contracts.py --update-baseline # accept drift
    python3 scripts/check-vendor-contracts.py --report out.json # findings for alerting

Only `--update-baseline` writes. A check that rewrote its own baseline absorbed
the drift it had just reported, so the next run found nothing new and the report
existed only in one run's output.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import pathlib
import re
import sys
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
BASELINE = ROOT / "conformance" / "vendor-contracts.json"

# Each vendor's machine-readable contract. Not every vendor publishes an
# OpenAPI document, so for the others we read the type definitions in their own
# official SDK — which is what their API actually conforms to.
SOURCES = {
    "openai": [
        "https://raw.githubusercontent.com/openai/openai-openapi/master/openapi.yaml",
    ],
    "anthropic": [
        "https://raw.githubusercontent.com/anthropics/anthropic-sdk-python/main/src/anthropic/types/message.py",
        "https://raw.githubusercontent.com/anthropics/anthropic-sdk-python/main/src/anthropic/types/usage.py",
        "https://raw.githubusercontent.com/anthropics/anthropic-sdk-python/main/src/anthropic/types/raw_message_delta_event.py",
    ],
    "google": [
        "https://raw.githubusercontent.com/googleapis/go-genai/main/types.go",
    ],
    "google_rest": [
        "https://generativelanguage.googleapis.com/$discovery/rest?version=v1beta",
    ],
    "ollama": [
        "https://raw.githubusercontent.com/ollama/ollama/main/docs/api.md",
    ],
    # Mistral's SDK is code-generated, so the generated model documentation is
    # the stable artefact rather than the Python source, which moves around.
    "mistral": [
        "https://raw.githubusercontent.com/mistralai/client-python/main/docs/models/chatcompletionresponse.md",
        "https://raw.githubusercontent.com/mistralai/client-python/main/docs/models/chatcompletionchoice.md",
        "https://raw.githubusercontent.com/mistralai/client-python/main/docs/models/usageinfo.md",
    ],
    # llama.cpp documents its server API in the server README; there is no
    # machine-readable schema, so the documented field names are the contract.
    "llama_cpp": [
        "https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/server/README.md",
    ],
    "vllm": [
        "https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/entrypoints/openai/chat_completion/protocol.py",
        "https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/entrypoints/generate/base/protocol.py",
        "https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/entrypoints/serve/engine/protocol.py",
    ],
}

# Fields our decode depends on. Losing one of these is a breaking change on the
# vendor's side and must be loud.
GOOGLE_REQUIRED = {
    "Candidate": ("finishReason",),
    "GenerateContentResponse": ("usageMetadata",),
    "GenerateContentResponseUsageMetadata": ("promptTokenCount", "candidatesTokenCount"),
}
# SDKs can continue to expose legacy request fields after REST deprecation.
# Verify the wire path and the MIME enum at their exact declaration sites.
GOOGLE_REST_FIELDS = {
    "GenerateContentRequest.generationConfig": {"$ref": "GenerationConfig"},
    "GenerationConfig.responseFormat": {"$ref": "ResponseFormatConfig"},
    "ResponseFormatConfig.text": {"$ref": "TextResponseFormat"},
    "TextResponseFormat.mimeType": {"type": "string"},
    "TextResponseFormat.schema": {"type": "any"},
    "Part.thoughtSignature": {"type": "string"},
    "Part.functionCall": {"$ref": "FunctionCall"},
    "FunctionCall.args": {"type": "object"},
}
REQUIRED = {
    "google_rest": list(GOOGLE_REST_FIELDS),
    "openai": [
        "choices",
        "message",
        "content",
        "tool_calls",
        "finish_reason",
        "usage",
        "prompt_tokens",
        "completion_tokens",
    ],
    "anthropic": [
        # The terminal message_delta carries only output_tokens; requiring
        # input_tokens there is what broke every stream at the final event.
        "input_tokens",
        "output_tokens",
        "stop_reason",
        "content",
    ],
    "google": [field for fields in GOOGLE_REQUIRED.values() for field in fields],
    "ollama": [
        # Native /api/chat fields. These belong to /api/chat, not to the
        # OpenAI-compatible /v1 surface.
        "done_reason",
        "prompt_eval_count",
        "eval_count",
        "keep_alive",
    ],
    "mistral": [
        # Mistral rides the OpenAI response shape; these are the fields the
        # canonical conversion reads.
        "choices",
        "usage",
        "finish_reason",
        "prompt_tokens",
        "completion_tokens",
    ],
    "llama_cpp": [
        # The typed compatibility module promotes these beyond the OpenAI shape.
        "timings",
        "prompt_n",
        "predicted_n",
        "json_schema",
        "chat_template_kwargs",
    ],
    "vllm": [
        "choices", "message", "delta", "role", "content", "tool_calls",
        "reasoning", "model", "usage", "prompt_tokens", "completion_tokens",
        "total_tokens",
    ],
}


# --- drift reporting -------------------------------------------------------
#
# The required-field check answers "is anything we depend on gone?". This
# answers the other, slower question: "what have they added since we last
# looked?" `extra` maps preserve additions on some native types, not every
# path. Drift fails the check until its retention or limitation is reviewed.
# The full set is written into the committed baseline, so
# `git diff conformance/vendor-contracts.json` after a canary run is a precise
# list of what each vendor changed.
#
# Scoping is what makes the output usable. Every one of these documents covers
# the vendor's whole product -- fine-tuning, batch, realtime, vector stores,
# Vertex tuning pipelines. Extracting every field name from them produces
# hundreds of irrelevant results and the signal is lost. Each vendor therefore
# declares how to slice its document down to the chat-completion response
# surface first.

# Per-vendor: how to narrow the document, then how to read field names from it.
SCOPES = {
    "openai": {
        # OpenAPI schema blocks under `components: schemas:`.
        "slice": ("yaml_block", [
            "CreateChatCompletionResponse",
            "CreateChatCompletionStreamResponse",
            "ChatCompletionResponseMessage",
            "ChatCompletionStreamResponseDelta",
            "CompletionUsage",
        ]),
        "fields": [r"^\s{6,}([a-z][a-z0-9_]{2,}):\s*$"],
    },
    "anthropic": {
        # message.py / usage.py are already scoped to the response types.
        "slice": ("whole", []),
        "fields": [r"^\s{4}([a-z][a-z0-9_]{2,}):\s"],
    },
    "google": {
        # Go struct declarations, read through their json tags.
        "slice": ("go_struct", [
            "GenerateContentResponse",
            "Candidate",
            "Content",
            "Part",
            "GenerateContentResponseUsageMetadata",
        ]),
        "fields": [r'json:"([a-zA-Z][a-zA-Z0-9_]{2,})[",]'],
    },
    "ollama": {
        # The native /api/chat section, not the whole API reference.
        "slice": ("markdown_section", ["Generate a chat completion"]),
        "fields": [r"`([a-z][a-z0-9_]{2,})`"],
    },
    "mistral": {
        # Generated model docs are already one type per file.
        "slice": ("whole", []),
        "fields": [r"^\|\s*`?([a-z][a-zA-Z0-9_]{2,})`?\s*\|"],
    },
    "llama_cpp": {
        # The /completion endpoint's documented result object.
        "slice": ("markdown_section", ["POST `/completion`"]),
        "fields": [r"`([a-z][a-z0-9_]{2,})`"],
    },
    "vllm": {
        "slice": ("python_class", [
            "ChatMessage", "ChatCompletionResponseChoice", "ChatCompletionResponse",
            "ChatCompletionResponseStreamChoice", "ChatCompletionStreamResponse",
            "DeltaMessage", "UsageInfo",
        ]),
        "fields": [r"^\s{4}([a-z][a-z0-9_]{2,}):\s"],
    },
}

# Fields converted from an extra map into a differently named canonical field,
# rather than declared directly as Rust fields or serde renames.
MAPPED_WIRE_FIELDS = {"vllm": {"reasoning"}}


def python_class_body(lines: list[str], name: str) -> str:
    """Read one top-level protocol class, excluding following declarations."""
    start = next(
        (i for i, line in enumerate(lines)
         if re.match(rf"^class {re.escape(name)}(?:\(|:)", line)),
        None,
    )
    if start is None:
        return ""
    block = []
    for line in lines[start + 1:]:
        if line.strip() and not line[0].isspace():
            break
        block.append(line)
    return "\n".join(block)


def go_struct_body(lines: list[str], name: str) -> str:
    try:
        start = lines.index(f"type {name} struct {{")
    except ValueError:
        return ""
    fields = []
    for line in lines[start + 1:]:
        if line.startswith("}"):
            break
        fields.append(line)
    return "\n".join(fields)


def missing_required_fields(vendor: str, corpus: str) -> list[str]:
    if vendor == "google_rest":
        try:
            document = json.loads(corpus)
        except ValueError:
            return list(GOOGLE_REST_FIELDS)
        def obj(value):
            return value if isinstance(value, dict) else {}
        schemas = obj(obj(document).get("schemas"))
        missing = []
        for path, expected in GOOGLE_REST_FIELDS.items():
            name, field = path.split(".")
            schema = obj(schemas.get(name))
            prop = obj(obj(schema.get("properties")).get(field))
            if (schema.get("deprecated") or prop.get("deprecated")
                    or any(prop.get(k) != v for k, v in expected.items())):
                missing.append(path)
            elif path == "TextResponseFormat.mimeType":
                allowed = prop.get("enum")
                if not isinstance(allowed, list) or "APPLICATION_JSON" not in allowed:
                    missing.append(path)
        return missing
    if vendor == "google":
        missing = []
        lines = corpus.splitlines()
        for name, required in GOOGLE_REQUIRED.items():
            body = go_struct_body(lines, name)
            tags = set(re.findall(r'^\s*[A-Z]\w*\s+[^\n`]+\s+`json:"([^",]+)[",]', body, re.M))
            missing.extend(f"{name}.{field}" for field in required if field not in tags)
        return missing
    missing = [field for field in REQUIRED[vendor] if field not in corpus]
    if vendor == "vllm":
        # A field surviving in ChatMessage must not hide its loss in streaming,
        # or vice versa. Watch the two promoted native surfaces independently.
        for name in ("ChatMessage", "DeltaMessage"):
            body = python_class_body(corpus.split("\n"), name)
            if not re.search(r"^    reasoning:\s", body, re.MULTILINE):
                missing.append(f"{name}.reasoning")
    return missing

# Names that are not response fields: YAML/schema keywords, prose, and request
# parameters this crate deliberately routes through `ChatRequest::extra`.
NOT_FIELDS = {
    "and", "for", "the", "this", "that", "with", "not", "you", "your", "are",
    "can", "when", "which", "any", "all", "may", "must", "see", "example",
    "true", "false", "null", "string", "integer", "number", "boolean", "array",
    "object", "default", "required", "description", "properties", "items",
    "nullable", "enum", "ref", "schema", "title", "http", "https", "json",
    "yaml", "curl", "bash", "python", "javascript", "oneof", "anyof", "allof",
}


def slice_document(vendor: str, corpus: str) -> str:
    """Narrow a vendor document to the chat-completion response surface."""
    mode, names = SCOPES[vendor]["slice"]
    if mode == "whole":
        return corpus

    lines = corpus.split("\n")
    chunks: list[str] = []

    if mode == "yaml_block":
        for name in names:
            try:
                start = lines.index(f"    {name}:")
            except ValueError:
                continue
            block = [lines[start]]
            for line in lines[start + 1:]:
                if line.strip() and not line.startswith("     "):
                    break
                block.append(line)
            chunks.append("\n".join(block))

    elif mode == "go_struct":
        for name in names:
            body = go_struct_body(lines, name)
            if body:
                chunks.append(body)

    elif mode == "python_class":
        for name in names:
            body = python_class_body(lines, name)
            if body:
                chunks.append(body)

    elif mode == "markdown_section":
        for name in names:
            start = next(
                (i for i, line in enumerate(lines)
                 if line.startswith("#") and name in line),
                None,
            )
            if start is None:
                continue
            level = len(lines[start]) - len(lines[start].lstrip("#"))
            block = []
            for line in lines[start + 1:]:
                if line.startswith("#"):
                    if len(line) - len(line.lstrip("#")) <= level:
                        break
                block.append(line)
            chunks.append("\n".join(block))

    if not chunks:
        print(
            f"{vendor}: none of the expected response types were found -- the "
            f"vendor may have renamed or restructured them",
            file=sys.stderr,
        )
    return "\n".join(chunks)


def modelled_field_names() -> set[str]:
    """Every field name our Rust types decode, in wire form."""
    names: set[str] = set()
    for path in (ROOT / "src").rglob("*.rs"):
        text = path.read_text(encoding="utf-8")
        names |= set(re.findall(r"^\s*pub (\w+):", text, re.MULTILINE))
        names |= set(re.findall(r'rename\s*=\s*"([^"]+)"', text))
    return names


def unmodelled_fields(vendor: str, corpus: str, modelled: set[str]) -> list[str]:
    if vendor == "google_rest":
        # The discovery document covers all endpoints. Only watch the selected
        # declarations above, not unrelated additions across the product.
        return []
    scoped = slice_document(vendor, corpus)
    found: set[str] = set()
    if vendor == "openai":
        # These scoped YAML blocks use two-space indentation. Only keys directly
        # under `properties` are wire fields; `examples` outside it is metadata.
        # Do not globally blacklist names that can also be real properties.
        property_indents: list[int] = []
        for line in scoped.splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            indent = len(line) - len(line.lstrip())
            property_indents = [level for level in property_indents if level < indent]
            match = re.match(r"^\s*([a-zA-Z_][a-zA-Z0-9_]*):(?:\s|$)", line)
            if not match:
                continue
            name = match.group(1)
            if property_indents and indent == property_indents[-1] + 2:
                found.add(name)
            if line.strip() == "properties:":
                property_indents.append(indent)
        return sorted(found - modelled)
    for pattern in SCOPES[vendor]["fields"]:
        found |= set(re.findall(pattern, scoped, re.MULTILINE))
    found -= modelled
    found -= MAPPED_WIRE_FIELDS.get(vendor, set())
    found -= NOT_FIELDS
    # A camelCase vendor name whose snake_case form we model is modelled.
    return sorted(
        name for name in found
        if re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower() not in modelled
    )


def fetch(url: str) -> str | None:
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            return response.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, TimeoutError) as error:
        print(f"could not fetch {url}: {error}", file=sys.stderr)
        return None


# Keep request and Responses declarations out of the response-name scans.
# In particular, an input field cannot satisfy a missing output requirement.
SDK_SCOPES = {
    "openai": {
        "https://raw.githubusercontent.com/openai/openai-python/main/src/openai/types/responses/response_output_item.py": ["ResponseOutputItem"],
        "https://raw.githubusercontent.com/openai/openai-python/main/src/openai/types/responses/response_stream_event.py": ["ResponseStreamEvent"],
    },
    "anthropic": {
        "https://raw.githubusercontent.com/anthropics/anthropic-sdk-python/main/src/anthropic/types/tool_result_block_param.py": ["ToolResultBlockParam"],
    },
    "google": {
        SOURCES["google"][0]: ["GenerateContentConfig", "RequestCacheControl", "ToolCall",
                               "FunctionCall", "FunctionResponse", "FunctionResponsePart"],
    },
    "ollama": {
        "https://raw.githubusercontent.com/ollama/ollama/main/api/types.go": ["Message", "ToolCall", "ToolCallFunction"],
    },
    "mistral": {
        "https://raw.githubusercontent.com/mistralai/client-python/main/docs/models/chatcompletionrequest.md": ["ChatCompletionRequest"],
        "https://raw.githubusercontent.com/mistralai/client-python/main/docs/models/requestedservicetier.md": ["RequestedServiceTier"],
    },
}


def sdk_fields(vendor: str, name: str, document: str) -> dict[str, str]:
    """Read declarations as data. Member names matter even when counts agree."""
    fields = {}
    if vendor == "openai":
        for node in ast.parse(document).body:
            if not isinstance(node, ast.AnnAssign) or ast.unparse(node.target) != name:
                continue
            outer = node.value
            if (isinstance(outer, ast.Subscript) and ast.unparse(outer.value) == "Annotated"
                    and isinstance(outer.slice, ast.Tuple)):
                union = outer.slice.elts[0]
                if (isinstance(union, ast.Subscript) and ast.unparse(union.value) == "Union"
                        and isinstance(union.slice, ast.Tuple)):
                    for item in union.slice.elts:
                        if not isinstance(item, ast.Name):
                            raise ValueError(f"{name}: unexpected union member")
                        fields[item.id] = "member"
    elif vendor == "anthropic":
        for node in ast.parse(document).body:
            if isinstance(node, ast.ClassDef) and node.name == name:
                fields = {field.target.id: ast.unparse(field.annotation)
                          for field in node.body if isinstance(field, ast.AnnAssign)
                          and isinstance(field.target, ast.Name)}
    elif vendor in ("google", "ollama"):
        body = go_struct_body(document.splitlines(), name)
        for kind, tag in re.findall(r'^[ \t]*[A-Z]\w*\s+([^\n`]+)\s+`json:"([^"]+)"', body, re.M):
            key, _, options = tag.partition(",")
            fields[key] = kind.strip() + ("," + options if options else "")
    elif name == "ChatCompletionRequest":
        for key, kind, required in re.findall(r'^\|\s*`(\w+)`\s*\|([^|\n]+)\|([^|\n]+)\|', document, re.M):
            fields[key] = f"{kind.strip()} {required.strip()}"
    elif name == "RequestedServiceTier":
        fields = {tier: "member" for tier in re.findall(r'^- `"(\w+)"`', document, re.M)}
    if not fields:
        raise ValueError(f"{name}: no declarations found")
    return fields


def sdk_findings(vendor: str, before: dict, after: dict) -> list[str]:
    result = []
    for name in sorted(set(before) | set(after)):
        old = before.get(name, {})
        new = after.get(name, {})
        for key in sorted(set(old) | set(new)):
            if key not in old:
                change = "added"
            elif key not in new:
                change = "removed"
            elif old[key] != new[key]:
                change = "changed"
            else:
                continue
            # A second type change before the baseline is updated must alert
            # again. Keep vendor text out of the issue's machine-readable state.
            member = f"{name}.{key}"
            if key in new and new[key] != "member":
                digest = hashlib.sha256(new[key].encode()).hexdigest()[:16]
                member += f"@{digest}"
            result.append(f"{vendor}_sdk:{change}:{member}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--offline",
        action="store_true",
        help="validate the baseline file without network access",
    )
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help=(
            "record what the vendors publish today into "
            "conformance/vendor-contracts.json; review the diff before "
            "committing it"
        ),
    )
    parser.add_argument(
        "--report",
        type=pathlib.Path,
        help="also write machine-readable findings (used by scripts/canary-issue.py)",
    )
    args = parser.parse_args()

    baseline = json.loads(BASELINE.read_text()) if BASELINE.exists() else {}

    if args.offline:
        # Used by CI on pull requests, where reaching out to vendors is noise.
        for vendor, fields in REQUIRED.items():
            recorded = baseline.get(vendor, {}).get("required_fields", [])
            missing = [f for f in fields if f not in recorded]
            if missing:
                print(
                    f"{vendor}: baseline does not record required fields {missing}",
                    file=sys.stderr,
                )
                return 1
        for vendor, scopes in SDK_SCOPES.items():
            entry = baseline.get(vendor, {})
            names = {name for group in scopes.values() for name in group}
            saved = entry.get("sdk_declarations", {})
            if (entry.get("sdk_sources") != list(scopes) or set(saved) != names
                    or any(not isinstance(value, dict) or not value for value in saved.values())):
                print(f"{vendor}: incomplete SDK baseline", file=sys.stderr)
                return 1
        print("baseline is consistent with the required-field list and SDK scopes")
        return 0

    modelled = modelled_field_names()
    failed = False
    drifted = False
    # "vendor:kind:field" strings. The alert fingerprints these, so their
    # spelling is part of the deduplication contract.
    findings: list[str] = []
    documents_by_url = {}

    def read(url):
        if url not in documents_by_url:
            documents_by_url[url] = fetch(url)
        return documents_by_url[url]

    for vendor, urls in SOURCES.items():
        documents = [read(url) for url in urls]
        if any(doc is None for doc in documents):
            print(f"{vendor}: verification incomplete (a contract source is unreachable)")
            findings.append(f"{vendor}:unreachable:")
            failed = True
            continue

        corpus = "\n".join(doc for doc in documents if doc is not None)
        missing = missing_required_fields(vendor, corpus)
        if missing:
            print(
                f"{vendor}: fields we depend on are absent from the published "
                f"contract: {missing}",
                file=sys.stderr,
            )
            findings.extend(f"{vendor}:missing:{field}" for field in missing)
            failed = True
        else:
            print(f"{vendor}: all {len(REQUIRED[vendor])} required fields present")

        unmodelled = unmodelled_fields(vendor, corpus, modelled)
        previous = baseline.get(vendor, {}).get("unmodelled_fields", [])
        added = [field for field in unmodelled if field not in previous]
        removed = [field for field in previous if field not in unmodelled]
        if added or removed:
            drifted = True
            findings.extend(f"{vendor}:added:{field}" for field in added)
            findings.extend(f"{vendor}:removed:{field}" for field in removed)
            if added:
                print(f"{vendor}: {len(added)} field(s) new since the last run: {added}")
            if removed:
                print(f"{vendor}: {len(removed)} field(s) no longer in the unmodelled set (promoted locally or removed upstream): {removed}")
        elif unmodelled:
            print(f"{vendor}: {len(unmodelled)} unmodelled field(s), unchanged")

        baseline.setdefault(vendor, {})["required_fields"] = REQUIRED[vendor]
        baseline[vendor]["sources"] = urls
        baseline[vendor]["unmodelled_fields"] = unmodelled

    for vendor, scopes in SDK_SCOPES.items():
        declarations = {}
        try:
            for url, names in scopes.items():
                source = read(url)
                if source is None:
                    raise OSError("source unreachable")
                for name in names:
                    declarations[name] = sdk_fields(vendor, name, source)
        except (ValueError, SyntaxError) as error:
            print(f"{vendor}: SDK type unavailable ({error})", file=sys.stderr)
            # A missing type or changed source layout needs review even when
            # an unrelated alert is already open. Only outages are transient.
            findings.append(f"{vendor}_sdk:unparseable:{name}")
            failed = True
            continue
        except OSError as error:
            print(f"{vendor}: SDK comparison incomplete ({error})", file=sys.stderr)
            findings.append(f"{vendor}_sdk:unreachable:")
            failed = True
            continue
        entry = baseline.setdefault(vendor, {})
        changes = sdk_findings(vendor, entry.get("sdk_declarations", {}), declarations)
        if changes:
            drifted = True
            findings.extend(changes)
            print("\n".join(changes))
        else:
            print(f"{vendor}: {len(declarations)} SDK declarations unchanged")
        entry["sdk_sources"] = list(scopes)
        entry["sdk_declarations"] = declarations

    if args.report:
        args.report.write_text(json.dumps({"findings": sorted(findings)}, indent=2) + "\n")

    if args.update_baseline:
        if failed:
            print("baseline unchanged: required fields or source verification failed", file=sys.stderr)
            return 1
        BASELINE.parent.mkdir(parents=True, exist_ok=True)
        BASELINE.write_text(json.dumps(baseline, indent=2, sort_keys=True) + "\n")
        print(f"\nbaseline rewritten: {BASELINE.relative_to(ROOT)}")
        print("review `git diff` on it before committing")
        return 1 if failed else 0

    # Without --update-baseline this is a *check*: it must not touch the file it
    # is checking against. Writing unconditionally meant every run silently
    # absorbed the drift it had just reported, so the next run found nothing
    # new and the report was only ever visible to whoever happened to be
    # watching that one run's output.
    if drifted:
        print(
            "\nvendor drift detected. Read the fields above, decide "
            "promote-or-leave per PROVIDER_MAINTENANCE.md, then record the new "
            "state with:\n"
            "    python3 scripts/check-vendor-contracts.py --update-baseline",
            file=sys.stderr,
        )
    return 1 if (failed or drifted) else 0


if __name__ == "__main__":
    raise SystemExit(main())
