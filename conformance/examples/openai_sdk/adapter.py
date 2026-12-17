"""Offline bridge to the installed OpenAI SDK; no corpus expectations are read.

HTTPX2's in-memory transport supplies existing fixture bytes. The SDK parses the
response and (for streams) performs its own accumulation. This module only maps
SDK objects to observations. No outbound network or real credentials are used.
"""
import json
import importlib.metadata
import httpx2
from openai import OpenAI

if importlib.metadata.version("openai") != "3.10.0":
    raise RuntimeError("this bridge is verified with openai==3.10.0; use its reviewed lock")


def _client(content, content_type):
    def fixture_response(request):
        if request.method != 'POST' or request.url.path != '/v1/chat/completions':
            raise AssertionError('unexpected SDK request path')
        return httpx2.Response(200, content=content, headers={'content-type': content_type})
    return OpenAI(api_key='offline-fixture-only', base_url='https://sdk-replay.invalid/v1',
                  max_retries=0, http_client=httpx2.Client(
                      transport=httpx2.MockTransport(fixture_response), trust_env=False))


def _observations(completion):
    choice = completion.choices[0]
    message = choice.message
    result = {'text': message.content or '', 'finish_reason': choice.finish_reason,
              'tool_calls': [{'name': call.function.name, 'arguments': call.function.arguments,
                              'call_id': call.id} for call in (message.tool_calls or [])]}
    # vLLM's native extension is retained on returned SDK objects, including the
    # SDK's own accumulated completion. Do not inspect/reassemble input frames
    # here: this observation must fail if the SDK loses that channel.
    reasoning = getattr(message, 'reasoning', None)
    if reasoning is not None:
        if not isinstance(reasoning, str):
            raise ValueError('SDK reasoning observation must be a string or null')
        result['reasoning_content'] = reasoning
    if completion.usage is not None:
        result['usage'] = {key: getattr(completion.usage, key)
                           for key in ('prompt_tokens', 'completion_tokens', 'total_tokens')}
    return result


def response(body):
    with _client(json.dumps(body).encode(), 'application/json') as client:
        return _observations(client.chat.completions.create(
            model='fixture-model', messages=[{'role': 'user', 'content': 'fixture'}]))


def encode_sse(frames):
    """Restore unfolded LF data without changing embedded JSON or Unicode."""
    encoded = []
    for frame in frames:
        data = frame['data'] if isinstance(frame, dict) else frame
        event = frame.get('event', '') if isinstance(frame, dict) else ''
        if not isinstance(event, str) or any(c in event for c in '\r\n'):
            raise ValueError('SSE event name cannot contain CR or LF')
        # An unfolded SSE payload has LF joins; literal CR cannot be represented
        # without changing its bytes, so refuse it instead of silently normalizing.
        if not isinstance(data, str) or '\r' in data:
            raise ValueError('unfolded SSE data must be text without literal CR')
        if event: encoded.append('event: ' + event + '\n')
        encoded.extend('data: ' + line + '\n' for line in data.split('\n'))
        encoded.append('\n')
    return ''.join(encoded).encode('utf-8')


def stream(frames):
    encoded = encode_sse(frames)
    with _client(encoded, 'text/event-stream') as client:
        with client.chat.completions.stream(
                model='fixture-model', messages=[{'role': 'user', 'content': 'fixture'}]) as events:
            for _ in events:
                pass
            return _observations(events.get_final_completion())


DECODERS = {'openai_chat': (response, stream)}
