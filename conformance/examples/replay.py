#!/usr/bin/env python3
"""Independent standard-library replay for Chat, native Responses and Messages.

This is a scoped contract example, not a production transport or SDK. It reads
extracted frame payloads, compares selected expectations, and explicitly reports
unsupported cases. It never imports the Rust decoder or its generated output.
See SOURCES.md beside the corpus for contracts and preservation limits.

`--suite boundary` replays the sibling MCP-boundary suite instead of the
provider corpus. Those cases assert a DECISION a host should reach about a
proposed tool call, not an observation about what a vendor payload means, so
they are a separate format with a separate index and are never mixed into the
corpus counts. Everything else -- the JSON limits, the output policy, the
execution companion and the pass/fail/unsupported/not_run vocabulary -- is shared.
"""

from __future__ import annotations

import json
import pathlib
import sys

CONFORMANCE = pathlib.Path(__file__).resolve().parent.parent

def decode_response(body: dict) -> dict:
    """An OpenAI-shape non-streaming response -> canonical values."""
    choice = next(choice for choice in body["choices"] if choice.get("index", 0) == 0)
    message = choice.get("message", {})
    usage = body.get("usage") or {}
    return {
        "text": message.get("content") or "",
        "finish_reason": choice.get("finish_reason"),
        "tool_calls": [
            {
                "name": call["function"]["name"],
                "arguments": call["function"]["arguments"],
                # The identifier a tool result has to echo back. Answering with
                # the wrong one is accepted by the provider and produces a model
                # that never sees its result, so it is part of decoding, not a
                # detail a reference implementation may skip.
                "call_id": call["id"],
            }
            for call in message.get("tool_calls") or []
        ],
        "usage": {
            key: usage[key]
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
            if key in usage
        },
    }


def decode_stream(frames: list) -> dict:
    """OpenAI-shape SSE frames -> canonical values.

    Only choice index zero is observed, in both response and stream paths.
    Text deltas are concatenated. Nothing is differenced: a chunk repeating the
    one before it is a model emitting the same token twice, which is ordinary,
    and treating it as a resend is how clients silently lose text.

    Tool calls are reassembled by `delta.tool_calls[].index`, which is the
    provider's own join key for a call split across many chunks: the id and
    function name arrive once, on the chunk that starts that index, and every
    later chunk for the same index contributes only another `arguments`
    fragment to concatenate in arrival order. Fragments are not individually
    parseable JSON, so the only correct reassembly is string concatenation
    keyed by index, first-wins id/name.
    """
    text, finish_reason, usage = "", None, {}
    tool_calls = {}
    for frame in frames:
        payload = frame if isinstance(frame, str) else frame["data"]
        if payload.strip() == "[DONE]":
            break
        chunk = json.loads(payload)
        for choice in chunk.get("choices") or []:
            if choice.get("index", 0) != 0:
                continue
            delta = choice.get("delta", {})
            text += delta.get("content") or ""
            finish_reason = choice.get("finish_reason") or finish_reason
            for call_delta in delta.get("tool_calls") or []:
                slot = tool_calls.setdefault(
                    call_delta["index"], {"call_id": None, "name": "", "arguments": ""}
                )
                if slot["call_id"] is None and call_delta.get("id") is not None:
                    slot["call_id"] = call_delta["id"]
                function = call_delta.get("function") or {}
                if not slot["name"] and function.get("name"):
                    slot["name"] = function["name"]
                slot["arguments"] += function.get("arguments") or ""
        if chunk.get("usage"):
            usage = chunk["usage"]
    return {
        "text": text,
        "finish_reason": finish_reason,
        "tool_calls": [
            {
                "name": tool_calls[index]["name"],
                "arguments": tool_calls[index]["arguments"],
                "call_id": tool_calls[index]["call_id"] or "",
            }
            for index in sorted(tool_calls)
        ],
        "usage": {
            key: usage[key]
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
            if key in usage
        },
    }


def vllm_reasoning(message: dict) -> str:
    """Current vLLM spelling plus the legacy alias; never duplicate two aliases.

    This is an explicit reference-replay policy for the vLLM implementation,
    not a generic assertion about every server speaking OpenAI Chat.
    """
    current, legacy = message.get("reasoning"), message.get("reasoning_content")
    for value in (current, legacy):
        if value is not None and not isinstance(value, str):
            raise ValueError("vLLM reasoning must be a string or null")
    if current is not None and legacy is not None and current != legacy:
        raise ValueError("conflicting vLLM reasoning aliases")
    return current if current is not None else legacy or ""


def vllm_response(body: dict) -> dict:
    observed = decode_response(body)
    choice = next(choice for choice in body["choices"] if choice.get("index", 0) == 0)
    observed["reasoning_content"] = vllm_reasoning(choice.get("message", {}))
    return observed


def vllm_stream(frames: list) -> dict:
    observed = decode_stream(frames)
    reasoning = []
    for frame in frames:
        payload = frame if isinstance(frame, str) else frame["data"]
        if payload.strip() == "[DONE]":
            break
        for choice in json.loads(payload).get("choices") or []:
            if choice.get("index", 0) == 0:
                reasoning.append(vllm_reasoning(choice.get("delta", {})))
    observed["reasoning_content"] = "".join(reasoning)
    return observed


def anthropic(body: dict) -> dict:
    usage = body.get("usage") or {}
    blocks = body.get("content", [])
    return {
        "anthropic_content": blocks,
        "text": "".join(b["text"] for b in blocks if b["type"] == "text"),
        "reasoning_content": "".join(b["thinking"] for b in blocks if b["type"] == "thinking"),
        "finish_reason": {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length", "tool_use": "tool_calls"}.get(body.get("stop_reason"), body.get("stop_reason")),
        "tool_calls": [{"name": b["name"], "call_id": b["id"], "arguments": json.dumps(b["input"], sort_keys=True, separators=(",", ":"), ensure_ascii=False)} for b in blocks if b["type"] == "tool_use"],
        "usage": {"prompt_tokens": usage.get("input_tokens", 0), "completion_tokens": usage.get("output_tokens", 0), "total_tokens": usage.get("input_tokens", 0) + usage.get("output_tokens", 0)},
    }


def anthropic_stream(frames: list) -> dict:
    body, blocks, block_states, started, done = {}, {}, {}, False, False
    for frame in frames:
        if done:
            raise ValueError("reference stream policy: event after message_stop")
        event = json.loads(frame if isinstance(frame, str) else frame["data"])
        kind = event["type"]
        if kind == "error":
            raise ValueError("provider error: " + str(event.get("error", {}).get("type", "unknown_error"))[:128])
        if kind == "message_start":
            if started:
                raise ValueError("reference stream policy: duplicate message_start")
            started = True
            body = event["message"]
        elif kind == "content_block_start":
            if not started:
                raise ValueError("reference stream policy: content block before message_start")
            index = event["index"]
            if type(index) is not int or index < 0:
                raise ValueError("reference stream policy: invalid content block index")
            if index in block_states:
                raise ValueError("reference stream policy: reused content block index")
            blocks[index] = event["content_block"]
            block_states[index] = "open"
        elif kind == "content_block_delta":
            index = event["index"]
            if block_states.get(index) != "open":
                raise ValueError("reference stream policy: delta for non-open content block")
            block, delta = blocks[index], event["delta"]
            for field in ("text", "thinking", "signature"):
                if field in delta:
                    block[field] = block.get(field, "") + delta[field]
            if "partial_json" in delta:
                block["_input"] = block.get("_input", "") + delta["partial_json"]
        elif kind == "content_block_stop":
            index = event["index"]
            if block_states.get(index) != "open":
                raise ValueError("reference stream policy: stop for non-open content block")
            block_states[index] = "closed"
        elif kind == "message_delta":
            if not started:
                raise ValueError("reference stream policy: message_delta before message_start")
            body.update(event["delta"])
            body.setdefault("usage", {}).update(event.get("usage", {}))
        elif kind == "message_stop":
            if not started:
                raise ValueError("reference stream policy: message_stop before message_start")
            if any(state == "open" for state in block_states.values()):
                raise ValueError("reference stream policy: message_stop with open content block")
            done = True
    if not done:
        raise ValueError("missing message_stop")
    for block in blocks.values():
        if "_input" in block:
            block["input"] = json.loads(block.pop("_input"))
    body["content"] = [blocks[i] for i in sorted(blocks)]
    return anthropic(body)


def responses(body: dict) -> dict:
    output = body.get("output", [])
    return {
        "text": "".join(p["text"] for item in output if item["type"] == "message" for p in item.get("content", []) if p["type"] == "output_text"),
        "status": body.get("status"),
        "tool_calls": [{key: item[key] for key in ("name", "arguments", "call_id")} for item in output if item["type"] == "function_call"],
        "usage": {key: value for key, value in (body.get("usage") or {}).items() if key in ("input_tokens", "output_tokens", "total_tokens")},
    }


# Local example policy, not a provider protocol limit. Check before expansion.
MAX_RESPONSE_INDEX = 1024
MAX_RESPONSE_SLOTS = 4096
MAX_RESPONSE_EVENTS = 10000
MAX_RESPONSE_BYTES = 16 * 1024 * 1024


def response_index(value):
    if type(value) is not int or not 0 <= value < MAX_RESPONSE_INDEX:
        raise ValueError("reference resource policy: invalid/out-of-range response index")
    return value


def response_content_budget(items):
    """Count snapshots and replacements as well as index-driven expansion."""
    if len(items) > MAX_RESPONSE_INDEX:
        raise ValueError("reference resource policy: response output budget exceeded")
    slots = sum(len(item.get("content", [])) for item in items)
    if slots > MAX_RESPONSE_SLOTS:
        raise ValueError("reference resource policy: response content budget exceeded")
    return slots


def responses_stream(frames: list) -> dict:
    # Native lifecycle data: EOF is in_progress unless a terminal event arrived.
    body, items, response_id, terminal = {"status": "in_progress"}, {}, None, None
    used_bytes = 0
    for ordinal, frame in enumerate(frames):
        if terminal is not None:
            raise ValueError("reference stream policy: event after terminal response event")
        payload = frame if isinstance(frame, str) else frame["data"]
        used_bytes += len(payload.encode("utf-8"))
        if ordinal >= MAX_RESPONSE_EVENTS or used_bytes > MAX_RESPONSE_BYTES:
            raise ValueError("reference resource policy: response stream budget exceeded")
        event = json.loads(frame if isinstance(frame, str) else frame["data"])
        kind = event["type"]
        for key in ("output_index", "content_index"):
            if key in event:
                response_index(event[key])
        snapshot = event.get("response")
        observed_id = (snapshot or {}).get("id") or event.get("response_id")
        if observed_id is not None:
            if response_id is not None and observed_id != response_id:
                raise ValueError("reference stream policy: response identity changed")
            response_id = observed_id
        if kind in ("response.completed", "response.failed", "response.incomplete"):
            expected = {
                "response.completed": "completed",
                "response.failed": "failed",
                "response.incomplete": "incomplete",
            }[kind]
            if snapshot.get("status") != expected:
                raise ValueError("reference stream policy: terminal event/status contradiction")
            response_content_budget(snapshot.get("output", []))
            terminal = snapshot
            continue
        if kind in ("response.created", "response.in_progress"):
            reported_status = snapshot.get("status")
            if reported_status in ("completed", "failed", "incomplete"):
                raise ValueError("reference stream policy: nonterminal event carries terminal status")
            if kind == "response.in_progress" and reported_status != "in_progress":
                raise ValueError("reference stream policy: in-progress event/status contradiction")
            incoming = snapshot.get("output", body.get("output", []))
            response_content_budget([*incoming, *items.values()])
            body.update(snapshot)
            body["status"] = "in_progress"
        elif kind in ("response.output_item.added", "response.output_item.done"):
            index = event["output_index"]
            replacement = [item for key, item in items.items() if key != index]
            response_content_budget([*body.get("output", []), *replacement, event["item"]])
            items[index] = event["item"]
        elif kind in ("response.content_part.added", "response.content_part.done"):
            parts = items[event["output_index"]].setdefault("content", [])
            growth = max(0, event["content_index"] + 1 - len(parts))
            if response_content_budget([*body.get("output", []), *items.values()]) + growth > MAX_RESPONSE_SLOTS:
                raise ValueError("reference resource policy: response content budget exceeded")
            while len(parts) <= event["content_index"]:
                parts.append({})
            parts[event["content_index"]] = event["part"]
        elif kind in ("response.output_text.delta", "response.output_text.done"):
            part = items[event["output_index"]]["content"][event["content_index"]]
            part["text"] = event["text"] if kind.endswith(".done") else part.get("text", "") + event["delta"]
        elif kind in ("response.function_call_arguments.delta", "response.function_call_arguments.done"):
            item = items[event["output_index"]]
            item["arguments"] = event["arguments"] if kind.endswith(".done") else item.get("arguments", "") + event["delta"]
    if terminal is not None:
        return responses(terminal)
    body["output"] = [items[i] for i in sorted(items)]
    body["status"] = "in_progress"
    return responses(body)


DECODERS = {
    "openai_chat": (decode_response, decode_stream),
    "anthropic_messages": (anthropic, anthropic_stream),
    "openai_responses": (responses, responses_stream),
}

# Only the built-in reference runner selects this fixed, reviewed override.
# External adapters still receive every selected Chat case through their own
# DECODERS mapping; implementation metadata cannot bypass their observations.
IMPLEMENTATION_DECODERS = {
    ("openai_chat", "vllm"): (vllm_response, vllm_stream),
}


def json_equal(left, right):
    """JSON-value equality: booleans are not numbers; strings stay exact.

    Object member order is immaterial. Numeric spelling is not a wire-byte
    oracle; embedded argument strings are compared as strings, not reparsed.
    """
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    return type(left) is type(right) and left == right


def completion_summary(report: dict, index: dict, protocols=None) -> dict:
    """Evaluate completeness over the explicitly selected protocol scope."""
    known = {entry["path"] for entry in index["cases"]}
    # `.get` rather than `[...]`: the boundary suite's entries have no
    # `protocol`, and an unfiltered run over it is still a complete run.
    available = {entry.get("protocol") for entry in index["cases"]}
    if protocols is not None and (not protocols or set(protocols) - available):
        raise ValueError("empty or unknown selected protocol scope")
    selected = {
        entry["path"] for entry in index["cases"]
        if protocols is None or entry.get("protocol") in protocols
    }
    seen = {row["case"]: row for row in report["results"]}
    missing = sorted(selected - seen.keys())
    counts = {
        status: sum(
            row["status"] == status for case, row in seen.items() if case in selected
        )
        for status in ("pass", "fail", "unsupported", "not_run")
    }
    complete = bool(selected) and not missing and counts["pass"] == len(selected)
    return {
        "selected_cases": len(selected),
        "missing": missing,
        "counts": counts,
        "selected_scope_complete": complete,
        "whole_corpus_complete": complete and selected == known,
    }
# Local-tool resource policy, independent of corpus format version.
MAX_JSON_BYTES = 16 * 1024 * 1024
MAX_JSON_DEPTH = 128


def read_bounded(path):
    with path.open('rb') as source:
        raw = source.read(MAX_JSON_BYTES + 1)
    if len(raw) > MAX_JSON_BYTES:
        raise ValueError('JSON document exceeds 16 MiB limit')
    return raw


def load_json(raw):
    import math
    if len(raw) > MAX_JSON_BYTES:
        raise ValueError('JSON document exceeds 16 MiB limit')
    text = raw.decode('utf-8') if isinstance(raw, bytes) else raw
    if len(text.encode('utf-8')) > MAX_JSON_BYTES:
        raise ValueError('JSON document exceeds 16 MiB limit')
    depth = 0; quoted = False; escaped = False
    for ch in text:
        if quoted:
            if escaped: escaped = False
            elif ch == '\\': escaped = True
            elif ch == '"': quoted = False
        elif ch == '"': quoted = True
        elif ch in '[{':
            depth += 1
            if depth > MAX_JSON_DEPTH: raise ValueError('JSON nesting exceeds 128 limit')
        elif ch in ']}': depth -= 1
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result: raise ValueError('duplicate JSON member: ' + key)
            result[key] = value
        return result
    def constant(value): raise ValueError('non-JSON numeric constant: ' + value)
    def number(value):
        result = float(value)
        if not math.isfinite(result): raise ValueError('non-finite JSON number')
        return result
    return json.loads(text, object_pairs_hook=unique, parse_constant=constant, parse_float=number)


def object_fields(value, required, allowed):
    if not isinstance(value, dict) or not set(required) <= value.keys() or value.keys() - set(allowed):
        raise ValueError('invalid corpus object fields')


def validate_case(case):
    """Closed case.schema.json v1 checker; provider payload objects remain opaque."""
    object_fields(case, ['protocol','implementation','description','source','expect'],
                  ['protocol','implementation','description','source','expect','response','stream','transport'])
    if case['protocol'] not in ['openai_chat','openai_responses','anthropic_messages','google_generate_content','ollama_native']:
        raise ValueError('invalid case protocol')
    if case['implementation'] not in ['openai','anthropic','google','mistral','llama_cpp','ollama','vllm','qwen','kimi']:
        raise ValueError('invalid case implementation')
    for key in ['description','source']:
        if not isinstance(case[key], str) or not case[key]: raise ValueError('invalid case ' + key)
    if ('response' in case) == ('stream' in case): raise ValueError('case needs exactly one payload form')
    if 'transport' in case and case['transport'] not in ['sse','ndjson']: raise ValueError('invalid transport')
    if 'response' in case and not isinstance(case['response'],dict): raise ValueError('response must be an object')
    if 'stream' in case:
        frames=case['stream']
        if 'transport' not in case or not isinstance(frames,list) or not frames: raise ValueError('invalid stream')
        for frame in frames:
            if isinstance(frame,str): continue
            object_fields(frame,['data'],['data','event'])
            if any(not isinstance(v,str) for v in frame.values()): raise ValueError('invalid frame field')
    expect=case['expect']
    object_fields(expect,[],['text','finish_reason','tool_calls','usage','status','reasoning_content'])
    if not expect: raise ValueError('empty expectations')
    for key,value in expect.items():
        if key == 'tool_calls':
            if not isinstance(value,list): raise ValueError('tool_calls must be an array')
            for tool in value:
                object_fields(tool,[],['name','arguments','call_id'])
                if any(not isinstance(v,str) for v in tool.values()): raise ValueError('invalid tool expectation')
        elif key == 'usage':
            object_fields(value,[],['prompt_tokens','completion_tokens','total_tokens','input_tokens','output_tokens'])
            if any(type(v) not in (int,float) or v < 0 or v % 1 != 0 for v in value.values()):
                raise ValueError('usage counts must be nonnegative integers')
        elif not isinstance(value,str): raise ValueError('invalid text expectation')


def run(root: pathlib.Path, protocols=None, decoders=None, *, reporter=None) -> dict:
    import hashlib
    if decoders is not None and (not isinstance(reporter, str) or not reporter.strip()):
        raise ValueError('custom decoders require an explicit implementation/version reporter')
    reporter = 'independent-python-replay@1' if reporter is None else reporter
    if not isinstance(reporter, str) or not reporter.strip():
        raise ValueError('reporter must identify an implementation/version')
    reference_decoders = decoders is None
    decoders = DECODERS if reference_decoders else decoders
    raw_index = read_bounded(root / "index.json")
    index = load_json(raw_index)
    if not isinstance(index,dict): raise ValueError("invalid corpus index")
    if type(index.get('format_version')) is not int or index['format_version'] != 1:
        raise ValueError('unsupported corpus case format; this runner implements v1 only')
    entries = index["cases"]
    if not isinstance(entries,list) or type(index.get('case_count')) is not int:
        raise ValueError('invalid index count/entries')
    for entry in entries:
        if not isinstance(entry,dict) or any(not isinstance(entry.get(k),str) for k in ['path','sha256','protocol','implementation']):
            raise ValueError('invalid index entry')
    paths = [e["path"] for e in entries]
    if not entries or index["case_count"] != len(entries) or len(set(paths)) != len(paths):
        raise ValueError("empty, duplicate or inconsistent corpus index")
    actual_paths = {p.relative_to(root).as_posix() for p in (root / "transcripts").rglob("*.json")}
    if actual_paths != set(paths):
        raise ValueError("index/fixture inventory mismatch")
    validated = []
    for entry in entries:
        path = root / entry["path"]
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("fixture escapes corpus")
        raw = read_bounded(path)
        if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
            raise ValueError("fixture hash mismatch: " + entry["path"])
        case = load_json(raw)
        validate_case(case)
        if any(case[key] != entry[key] for key in ("protocol", "implementation")) or not case.get("expect") or not case.get("source"):
            raise ValueError("fixture metadata/expectations missing or inconsistent")
        validated.append((entry,case))
    results = []
    for entry,case in validated:
        row = {"case": entry["path"]}
        if protocols is not None and entry["protocol"] not in protocols:
            row.update(status="not_run", detail="excluded by protocol filter")
        elif entry["protocol"] not in decoders:
            row.update(status="unsupported", detail="independent decoder does not implement this protocol")
        else:
            try:
                response, stream = decoders[entry["protocol"]]
                if reference_decoders:
                    response, stream = IMPLEMENTATION_DECODERS.get(
                        (entry["protocol"], entry["implementation"]), (response, stream)
                    )
                actual = response(case["response"]) if "response" in case else stream(case["stream"])
                failures = [key for key, want in case["expect"].items() if key not in actual or not json_equal(actual[key], want)]
                if failures:
                    raise ValueError("assertions differ: " + ", ".join(failures))
                row.update(status="pass", fidelity="unknown", detail="Selected-field equality only; no preservation oracle.")
            except NotImplementedError as error:
                row.update(status="unsupported", detail=str(error).strip() or 'adapter does not implement this case')
            except Exception as error:
                row.update(status="fail", detail=str(error).strip() or type(error).__name__)
        results.append(row)
    return {"reporter": reporter, "corpus": {"format_version": index["format_version"], "index_sha256": hashlib.sha256(raw_index).hexdigest()}, "results": results}


# ---------------------------------------------------------------------------
# The MCP-boundary suite
#
# A corpus case says what a payload MEANS; a boundary case says what a host
# should DO about one. The second is a policy decision, so it lives in its own
# format, its own index and its own counts, and nothing here can change a
# corpus result. A decoder is one callable taking `(tool, proposal, response)`
# and returning the decision record below. Five separate decisions, because
# argument admission, whether a request reached the wire, how far the exchange
# got, whether a result was received, and whether that result is an
# application-usable value are five different questions.
# ---------------------------------------------------------------------------

# The refusal codes the reference decoder can emit. Deliberately the same
# spelling the Rust parser uses, so a disagreement is visible as a disagreement
# rather than as two vocabularies that never meet.
BOUNDARY_PARSER_STATUSES = ("accepted", "rejected", "not_run")
BOUNDARY_SCHEMA_RESULTS = ("passed", "failed", "not_run", "unsupported")

# Five decisions, five closed vocabularies. Admission judges the model's
# arguments, dispatch records whether a request went on the wire, interaction
# records how far the exchange with the tool got, result records whether a
# `tools/call` result was received at all, and outcome records whether that
# result is an application-usable value. Collapsing them makes a delivered
# call that has not finished indistinguishable from one that was never sent
# (the mistake an `input_required` result invites), and an available-but-
# unsuccessful result indistinguishable from no result at all (the mistake a
# tool-reported error invites). `unsupported` is a decoder's admission that it
# could not decide, never a case expectation.
BOUNDARY_ADMISSION_DECISIONS = ("allowed", "refused", "unsupported")
BOUNDARY_DISPATCH_DECISIONS = ("sent", "not_sent", "unsupported")
BOUNDARY_INTERACTIONS = ("completed", "awaiting_input", "error", "not_started", "unsupported")
BOUNDARY_RESULTS = ("available", "unavailable", "unsupported")
BOUNDARY_OUTCOMES = ("succeeded", "failed", "none", "unsupported")

# What a recorded `tools/call` reply means for the exchange. In MCP 2026-07-28
# `result_type` carries only these two resultTypes on the RESPONSE:
# `input_required` is an interim result on a multi round-trip call, so the
# request was sent and the tool has not finished, and it is not a property of
# the proposal and never means the host refused to dispatch. A tool execution
# error is not a third resultType -- it is a `complete` result with
# `is_error: true` -- so it is derived below from `result_type` and `is_error`
# together, never from a synthetic `error` value.
BOUNDARY_RESULT_TYPES = {"complete": None, "input_required": ("awaiting_input", "unavailable", "none")}


def boundary_reply_facts(result_type, is_error):
    """(interaction, result, outcome) for one recorded `tools/call` reply.

    `is_error` is read only when `result_type` is `complete`: MCP does not
    define it for `input_required`, and a host must not infer failure from a
    field a resultType does not carry.
    """
    if result_type not in BOUNDARY_RESULT_TYPES:
        raise ValueError("unknown recorded tools/call result type: " + str(result_type))
    if result_type == "input_required":
        return BOUNDARY_RESULT_TYPES["input_required"]
    if is_error:
        return "error", "available", "failed"
    return "completed", "available", "succeeded"


class DuplicateMember(ValueError):
    """A JSON object proposing the same member twice; which one wins is not stated."""


def proposal_text(proposal):
    """The text a host would parse, and whether the generation actually terminated.

    Fragments concatenate in arrival order and nothing else: a fragment is not
    individually parseable, so any other reassembly is an invention. `terminal`
    is a separate fact from the text being complete, which is the whole point
    of the two-form proposal.
    """
    if "arguments" in proposal:
        return proposal["arguments"], True
    return "".join(proposal["fragments"]), bool(proposal["terminal"])


def parse_proposal(text):
    """Whole-input strict JSON. No repair, no salvage, no candidate guessing.

    Duplicate members are refused rather than resolved, and two complete values
    in one string are refused rather than ranked: first-wins and last-wins are
    both guesses about an intent the text does not carry. Returns the parser
    record and the value, or the parser record and None.
    """
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise DuplicateMember(key)
            result[key] = value
        return result

    decoder = json.JSONDecoder(object_pairs_hook=unique)
    stripped = text.strip()
    try:
        value, end = decoder.raw_decode(stripped)
    except DuplicateMember:
        return {"status": "rejected", "code": "duplicate_key"}, None
    except ValueError:
        return {"status": "rejected", "code": "extraction_failed"}, None
    remainder = stripped[end:].strip()
    if remainder:
        try:
            decoder.raw_decode(remainder)
        except DuplicateMember:
            return {"status": "rejected", "code": "ambiguous_candidates"}, None
        except ValueError:
            return {"status": "rejected", "code": "extraction_failed"}, None
        return {"status": "rejected", "code": "ambiguous_candidates"}, None
    return {"status": "accepted"}, value


def validate_proposed_value(schema, value):
    """Validate against the ORIGINAL advertised schema, never a projection of it.

    `unsupported` means this environment has no validator at all, which is a
    different fact from `not_run`: `not_run` says a validator was available and
    refused to enforce this schema, for instance because a reference in it
    cannot be resolved offline. Reporting either as `passed` would claim an
    enforcement that did not happen.
    """
    try:
        import jsonschema
    except ImportError:
        return "unsupported"
    try:
        jsonschema.Draft202012Validator.check_schema(schema)
        errors = list(jsonschema.Draft202012Validator(schema).iter_errors(value))
    except Exception:  # unresolvable reference, unusable schema, unknown dialect
        return "not_run"
    return "passed" if not errors else "failed"


def not_admitted(parser, schema, detail):
    """Nothing was admitted, so nothing was sent and nothing came back.

    All facts follow from the one refusal, and they are still reported
    separately: `not_sent` is a fact about the wire, `not_started` a fact about
    the exchange, `unavailable` a fact about whether a result was received, and
    `none` a fact about what the model can be told.
    """
    return {"parser": parser, "schema": schema, "admission": "refused", "dispatch": "not_sent",
            "interaction": "not_started", "result": "unavailable", "outcome": "none", "detail": detail}


def reference_boundary_decision(tool, proposal, response=None):
    """The reference host decisions for one proposed tool call.

    The order is the order a host must use: terminal completion, then the
    parser, then the original schema -- which together decide ADMISSION, a
    judgement about the model's output and nothing else -- and only then the
    wire. A sent request's outcome is read off the reply the case recorded;
    this replay never talks to a server, so `response` IS the recorded reply.

    `input_required` is decided here as what it is in MCP 2026-07-28: a
    resultType on the response, meaning the request was delivered and the tool
    needs more input. The call was sent, the interaction has not finished, and
    there is no result. A host that reports it as a refused dispatch will
    retry a request whose side effects it has already caused.

    A tool execution error is not a third resultType. It is a `complete`
    result with `is_error: true`: a result WAS received (`result: available`),
    it is simply unsuccessful (`outcome: failed`), and its content is feedback
    for the model to self-correct with, never an application-usable value. A
    host that reports it as `result: unavailable` conflates an unsuccessful
    result with an absent one.
    """
    text, terminal = proposal_text(proposal)
    if not terminal:
        return not_admitted({"status": "not_run"}, "not_run",
                            "no terminal tool-call finish reason; complete text is not a completed generation")
    parser, value = parse_proposal(text)
    if parser["status"] != "accepted":
        return not_admitted(parser, "not_run",
                            "the parser refused the proposed argument text: " + parser["code"])
    schema = validate_proposed_value(tool["input_schema"], value)
    if schema == "unsupported":
        return {"parser": parser, "schema": "unsupported", "admission": "unsupported",
                "dispatch": "unsupported", "interaction": "unsupported", "result": "unsupported",
                "outcome": "unsupported",
                "detail": "no JSON Schema validator in this environment; install jsonschema to decide this case"}
    if schema == "not_run":
        return not_admitted(parser, "not_run",
                            "the advertised schema could not be enforced; the boundary refuses rather than skipping it")
    if schema == "failed":
        return not_admitted(parser, "failed", "the value does not satisfy the advertised schema")
    # Admitted: the request goes out. Everything after this is the server's
    # answer, not the boundary's judgement of the proposal.
    response = response or {}
    result_type = response.get("result_type", "complete")
    is_error = bool(response.get("is_error", False))
    interaction, result, outcome = boundary_reply_facts(result_type, is_error)
    detail = {
        ("completed", "succeeded"): "the arguments were admitted, the call was sent, and it completed",
        ("awaiting_input", "none"): "the call was sent and answered with an interim input_required result: "
                                    "delivered, unfinished, and not a refused dispatch",
        ("error", "failed"): "the call was sent and the tool answered with a result flagged isError: a result "
                             "IS available and it is unsuccessful, distinct from no result at all; its content "
                             "is feedback for the model, never application data",
    }[(interaction, outcome)]
    return {"parser": parser, "schema": schema, "admission": "allowed", "dispatch": "sent",
            "interaction": interaction, "result": result, "outcome": outcome, "detail": detail}


BOUNDARY_DECODER = reference_boundary_decision


def validate_boundary_case(case):
    """Closed boundary.case.schema.json v1 checker; the advertised schema stays opaque."""
    object_fields(case, ["format_version", "protocol_revision", "tool", "proposal",
                         "description", "source", "expect"],
                  ["format_version", "protocol_revision", "tool", "proposal", "response",
                   "description", "source", "expect"])
    version = case["format_version"]
    # `const: 1` in the normative schema is numeric equality, so 1.0 is the same
    # version as 1; a boolean is not a number and never matches it.
    if isinstance(version, bool) or not isinstance(version, (int, float)) or version != 1:
        raise ValueError("unsupported boundary case format; this runner implements v1 only")
    for key in ("protocol_revision", "description"):
        if not isinstance(case[key], str) or not case[key]:
            raise ValueError("invalid boundary case " + key)
    tool = case["tool"]
    object_fields(tool, ["name", "input_schema"], ["name", "input_schema"])
    if not isinstance(tool["name"], str) or not tool["name"]:
        raise ValueError("invalid bound tool name")
    if not isinstance(tool["input_schema"], dict):
        raise ValueError("the advertised input_schema must be an object")
    proposal = case["proposal"]
    object_fields(proposal, [], ["arguments", "fragments", "terminal"])
    if ("arguments" in proposal) == ("fragments" in proposal):
        raise ValueError("a proposal needs exactly one argument form")
    if "arguments" in proposal:
        if not isinstance(proposal["arguments"], str) or "terminal" in proposal:
            raise ValueError("invalid whole-argument proposal")
    else:
        frames = proposal["fragments"]
        if not isinstance(frames, list) or not frames or any(not isinstance(f, str) for f in frames):
            raise ValueError("invalid proposal fragments")
        if type(proposal.get("terminal")) is not bool:
            raise ValueError("a fragment proposal must state whether the generation terminated")
    if "response" in case:
        # The server's reply, not the model's proposal: `input_required` is a
        # resultType on the RESPONSE to tools/call, so it cannot sit on the
        # thing the model produced.
        response = case["response"]
        object_fields(response, ["result_type"], ["result_type", "structured_content", "is_error"])
        # Tuple membership, not a dict lookup: an unhashable value in a case
        # is an invalid case, not a crash in the checker. Only the two real
        # MCP resultType values are accepted; a tool execution error is a
        # `complete` result with `is_error: true`, never a third resultType.
        if response["result_type"] not in tuple(BOUNDARY_RESULT_TYPES):
            raise ValueError("invalid recorded tools/call result type")
        if "is_error" in response and type(response["is_error"]) is not bool:
            raise ValueError("invalid recorded tool error flag")
    source = case["source"]
    object_fields(source, ["kind", "origin", "dated"], ["kind", "origin", "dated", "redacted"])
    if source["kind"] not in ("synthetic", "capture"):
        raise ValueError("invalid provenance kind")
    if not isinstance(source["origin"], str) or not source["origin"]:
        raise ValueError("a case with no stated origin is not evidence")
    if not isinstance(source["dated"], str) or len(source["dated"]) != 10:
        raise ValueError("provenance must carry an ISO 8601 date")
    if (source["kind"] == "capture") != ("redacted" in source):
        raise ValueError("a capture must declare redaction; a synthetic case cannot")
    if "redacted" in source and type(source["redacted"]) is not bool:
        raise ValueError("invalid redaction declaration")
    expect = case["expect"]
    object_fields(expect, ["parser", "schema", "admission", "dispatch", "interaction",
                           "result", "outcome", "reason"],
                  ["parser", "schema", "admission", "dispatch", "interaction",
                   "result", "outcome", "reason"])
    object_fields(expect["parser"], ["status"], ["status", "code"])
    if expect["parser"]["status"] not in BOUNDARY_PARSER_STATUSES:
        raise ValueError("invalid expected parser status")
    if (expect["parser"]["status"] == "rejected") != ("code" in expect["parser"]):
        raise ValueError("a rejection states its code and nothing else may")
    if "code" in expect["parser"] and (not isinstance(expect["parser"]["code"], str) or not expect["parser"]["code"]):
        raise ValueError("invalid expected refusal code")
    if expect["schema"] not in ("passed", "failed", "not_run"):
        raise ValueError("invalid expected schema result")
    # `unsupported` is a decoder's admission that it could not decide. A case
    # never expects it, so the expected vocabularies are the closed ones.
    if expect["admission"] not in ("allowed", "refused"):
        raise ValueError("invalid expected admission decision")
    if expect["dispatch"] not in ("sent", "not_sent"):
        raise ValueError("invalid expected dispatch decision")
    if expect["interaction"] not in ("completed", "awaiting_input", "error", "not_started"):
        raise ValueError("invalid expected interaction outcome")
    if expect["result"] not in ("available", "unavailable"):
        raise ValueError("invalid expected result availability")
    if expect["outcome"] not in ("succeeded", "failed", "none"):
        raise ValueError("invalid expected outcome")
    # Only an available result can be an application-usable value or a
    # tool-reported failure; a result that was never received has neither.
    if (expect["outcome"] != "none") != (expect["result"] == "available"):
        raise ValueError("only an available result can succeed or fail")
    if not isinstance(expect["reason"], str) or not expect["reason"]:
        raise ValueError("a decision with no readable reason cannot be reviewed")


def run_boundary(root, decoder=None, *, reporter=None) -> dict:
    """Replay the boundary suite at `root` (the suite directory, not the corpus)."""
    import hashlib
    if decoder is not None and (not isinstance(reporter, str) or not reporter.strip()):
        raise ValueError('a custom boundary decoder requires an explicit implementation/version reporter')
    reporter = 'independent-python-replay@1' if reporter is None else reporter
    if not isinstance(reporter, str) or not reporter.strip():
        raise ValueError('reporter must identify an implementation/version')
    if decoder is None:
        decoder = BOUNDARY_DECODER
    elif not callable(decoder):
        raise ValueError('a boundary decoder is one callable taking (tool, proposal, response)')
    raw_index = read_bounded(root / 'index.json')
    index = load_json(raw_index)
    if not isinstance(index, dict):
        raise ValueError('invalid boundary index')
    if type(index.get('format_version')) is not int or index['format_version'] != 1:
        raise ValueError('unsupported boundary case format; this runner implements v1 only')
    entries = index['cases']
    if not isinstance(entries, list) or type(index.get('case_count')) is not int:
        raise ValueError('invalid boundary index count/entries')
    for entry in entries:
        if not isinstance(entry, dict) or any(not isinstance(entry.get(k), str) for k in ['path', 'sha256', 'tool', 'protocol_revision']):
            raise ValueError('invalid boundary index entry')
    paths = [entry['path'] for entry in entries]
    if not entries or index['case_count'] != len(entries) or len(set(paths)) != len(paths):
        raise ValueError('empty, duplicate or inconsistent boundary index')
    actual = {p.relative_to(root).as_posix() for p in (root / 'cases').rglob('*.json')}
    if actual != set(paths):
        raise ValueError('boundary index/case inventory mismatch')
    validated = []
    for entry in entries:
        path = root / entry['path']
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError('boundary case escapes the suite')
        raw = read_bounded(path)
        if hashlib.sha256(raw).hexdigest() != entry['sha256']:
            raise ValueError('boundary case hash mismatch: ' + entry['path'])
        case = load_json(raw)
        validate_boundary_case(case)
        if case['tool']['name'] != entry['tool'] or case['protocol_revision'] != entry['protocol_revision']:
            raise ValueError('boundary case metadata differs from the index')
        validated.append((entry, case))
    results = []
    for entry, case in validated:
        row = {'case': entry['path']}
        try:
            # The replay never speaks to a server: the case's recorded reply
            # is the reply, and a decoder derives the interaction, result and
            # outcome from it rather than from the proposal.
            decision = decoder(case['tool'], case['proposal'], case.get('response'))
            if not isinstance(decision, dict):
                raise ValueError('a boundary decoder returns a decision record')
            fields = ['parser', 'schema', 'admission', 'dispatch', 'interaction', 'result', 'outcome']
            object_fields(decision, fields, fields + ['detail'])
            object_fields(decision['parser'], ['status'], ['status', 'code'])
            if decision['parser']['status'] not in BOUNDARY_PARSER_STATUSES:
                raise ValueError('invalid decided parser status')
            for name, vocabulary in (('schema', BOUNDARY_SCHEMA_RESULTS),
                                     ('admission', BOUNDARY_ADMISSION_DECISIONS),
                                     ('dispatch', BOUNDARY_DISPATCH_DECISIONS),
                                     ('interaction', BOUNDARY_INTERACTIONS),
                                     ('result', BOUNDARY_RESULTS),
                                     ('outcome', BOUNDARY_OUTCOMES)):
                if decision[name] not in vocabulary:
                    raise ValueError('invalid decided ' + name)
            if any(decision[name] == 'unsupported' for name in fields[1:]):
                raise NotImplementedError(decision.get('detail') or 'decoder cannot decide this case')
            expect = case['expect']
            failures = [name for name, want, got in (
                (name, expect[name], decision[name]) for name in fields
            ) if not json_equal(got, want)]
            if failures:
                raise ValueError('decision differs: ' + ', '.join(failures))
            row.update(status='pass', fidelity='unknown',
                       detail='Decision equality only; no preservation oracle.')
        except NotImplementedError as error:
            row.update(status='unsupported', detail=str(error).strip() or 'decoder does not decide this case')
        except Exception as error:
            row.update(status='fail', detail=str(error).strip() or type(error).__name__)
        results.append(row)
    return {'reporter': reporter,
            'corpus': {'format_version': index['format_version'],
                       'index_sha256': hashlib.sha256(raw_index).hexdigest()},
            'results': results}


# Which files identify a run, per suite. The boundary suite has its own index
# and its own case schema; recording the corpus's instead would name a dataset
# the run never touched.
IDENTITY_FILES = {
    'corpus': ['index.json', 'case.schema.json', 'report.schema.json', 'SOURCE.json',
               'examples/replay.py', 'examples/validate_report.py'],
    'boundary': ['boundary/index.json', 'boundary/boundary.case.schema.json',
                 'boundary/README.md', 'report.schema.json', 'SOURCE.json',
                 'examples/replay.py'],
}


def execution_manifest(root, report_path, protocols, require_complete, adapter=None, dependency_lock=None, *, suite='corpus'):
    import hashlib
    import platform
    import datetime
    import importlib.metadata
    files = IDENTITY_FILES[suite]
    return {
        'manifest_version': 1,
        'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'implementation': load_json(read_bounded(report_path))['reporter'],
        'adapter_sha256': hashlib.sha256(adapter.read_bytes()).hexdigest() if adapter else None,
        'dependency_lock_sha256': hashlib.sha256(dependency_lock.read_bytes()).hexdigest() if dependency_lock else None,
        'identity_sha256': {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                            for name in files if (root / name).exists()},
        'runner_sha256': hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),
        'source': load_json(read_bounded(root / 'SOURCE.json')) if (root / 'SOURCE.json').exists() else None,
        'configuration': {'protocols': protocols, 'require_complete': require_complete,
                          'suite': suite,
                          'features': 'external adapter' if adapter else 'standard-library reference decoders'},
        'environment': {'python': platform.python_version(), 'platform': platform.platform(),
                        'distributions': sorted([{'name': d.metadata['Name'], 'version': d.version}
                                                 for d in importlib.metadata.distributions()],
                                                key=lambda d: (d['name'].lower(), d['version'])) if dependency_lock else None},
        'report_sha256': hashlib.sha256(report_path.read_bytes()).hexdigest(),
        'limits': ['Identity record, not an attestation or proof of honest execution.',
                   'Independent of Rust conversion code; maintained within llmserde.'],
    }


def load_adapter(path, suite='corpus'):
    """Execute only an explicitly selected, trusted local adapter, never corpus metadata."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('llmserde_selected_adapter', path)
    if spec is None or spec.loader is None:
        raise ValueError('adapter must be a Python source file')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if suite == 'boundary':
        decoder = getattr(module, 'BOUNDARY_DECODER', None)
        if not callable(decoder):
            raise ValueError('a boundary adapter must export BOUNDARY_DECODER taking (tool, proposal, response)')
        return decoder
    decoders = getattr(module, 'DECODERS', None)
    if not isinstance(decoders, dict):
        raise ValueError('adapter must export DECODERS')
    for protocol, pair in decoders.items():
        if not isinstance(protocol, str) or not isinstance(pair, (tuple, list)) or len(pair) != 2 or not all(callable(f) for f in pair):
            raise ValueError('DECODERS maps protocol strings to two callables')
    return decoders


def output_paths(report):
    import os
    paths = [report, report.with_name(report.name + '.execution.json')]
    for path in paths:
        # No replacement mode: existing evidence and all existing input aliases
        # (including hardlinks and dangling symlinks) are protected uniformly.
        if os.path.lexists(path): raise ValueError('output already exists; choose a new evidence path: ' + str(path))
        if not path.parent.is_dir(): raise ValueError('output parent must exist')
    return paths


def write_evidence(paths, report, root, protocols, require_complete, adapter, lock, *, suite='corpus'):
    import os
    import tempfile
    staged = []
    try:
        for destination in paths:
            fd, name = tempfile.mkstemp(prefix='.llmserde-evidence-', dir=destination.parent)
            os.close(fd); staged.append(pathlib.Path(name))
        staged[0].write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        manifest = execution_manifest(root, staged[0], protocols, require_complete, adapter, lock, suite=suite)
        staged[1].write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
        for path in staged:
            with path.open('rb') as source: os.fsync(source.fileno())
        # link is atomic and refuses a destination created since preflight.
        # Publish the report last. A crash can leave a companion alone; the
        # validator requires both files and matching hashes, never a partial pair.
        os.link(staged[1], paths[1])
        os.link(staged[0], paths[0])
    finally:
        for path in staged: path.unlink(missing_ok=True)


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=pathlib.Path, default=CONFORMANCE)
    parser.add_argument("--suite", choices=("corpus", "boundary"), default="corpus",
                        help="the provider corpus, or the sibling MCP-boundary suite")
    parser.add_argument("--protocol", action="append")
    parser.add_argument("--report", type=pathlib.Path)
    parser.add_argument("--require-complete", action="store_true",
                        help="fail unless every case in the selected protocol scope passes")
    parser.add_argument('--adapter', type=pathlib.Path, help='explicit trusted Python adapter exporting DECODERS')
    parser.add_argument('--dependency-lock', type=pathlib.Path, help='record lock digest and installed distribution versions')
    parser.add_argument('--reporter', help='implementation/version required for an external adapter')
    args = parser.parse_args()
    if args.adapter and not args.reporter:
        parser.error('--adapter requires --reporter implementation@version')
    if args.suite == 'boundary' and args.protocol:
        parser.error('--protocol selects a wire contract; the boundary suite has none')
    # The boundary suite lives beside the corpus and is replayed from its own
    # root; the execution companion still identifies the distribution root.
    suite_root = args.corpus / 'boundary' if args.suite == 'boundary' else args.corpus
    try:
        paths = output_paths(args.report) if args.report else None
        adapter = load_adapter(args.adapter, args.suite) if args.adapter else None
        if args.suite == 'boundary':
            report = run_boundary(suite_root, adapter, reporter=args.reporter)
        else:
            report = run(args.corpus, args.protocol, adapter, reporter=args.reporter)
        if paths:
            write_evidence(paths, report, args.corpus, args.protocol, args.require_complete,
                           args.adapter, args.dependency_lock, suite=args.suite)
    except (ValueError, OSError, KeyError, TypeError) as error:
        print("FAIL " + str(error), file=sys.stderr)
        return 1
    index = load_json(read_bounded(suite_root / "index.json"))
    summary = completion_summary(report, index, args.protocol)
    print(json.dumps(summary["counts"], sort_keys=True))
    return int(summary["counts"]["fail"] > 0 or summary["counts"]["pass"] == 0
               or (args.require_complete and not summary["selected_scope_complete"]))


if __name__ == "__main__":
    raise SystemExit(main())
