#!/usr/bin/env python3
"""Exercise installed SDK entry points and negative controls; never call a model."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
from unittest.mock import patch

import openai
from openai.resources.chat.completions import Completions
from openai.lib.streaming.chat import ChatCompletionStream

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import replay
import validate_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, default=HERE.parents[1])
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    for line in (HERE / 'requirements.lock').read_text().splitlines():
        if line and not line.startswith('#'):
            name, expected = line.split()[0].split('==')
            if importlib.metadata.version(name) != expected:
                raise RuntimeError('installed dependency differs from lock: ' + name)
    adapter = replay.load_adapter(HERE / 'adapter.py')
    reporter = 'openai-python@' + importlib.metadata.version('openai')
    original_create = Completions.create
    original_final = ChatCompletionStream.get_final_completion
    calls = {'create': 0, 'get_final_completion': 0}

    def observed_create(*positional, **keywords):
        calls['create'] += 1
        return original_create(*positional, **keywords)

    def observed_final(*positional, **keywords):
        calls['get_final_completion'] += 1
        return original_final(*positional, **keywords)

    def run():
        return replay.run(args.corpus, ['openai_chat'], adapter, reporter=reporter)

    with patch.object(Completions, 'create', observed_create), patch.object(ChatCompletionStream, 'get_final_completion', observed_final):
        baseline = run()
    summary = validate_report.validate(baseline, args.corpus, ['openai_chat'], True)
    assert summary['counts']['pass'] == 7 and not summary['whole_corpus_complete']
    assert calls == {'create': 7, 'get_final_completion': 3}, calls

    def wrong_sdk_response(*positional, **keywords):
        value = original_create(*positional, **keywords)
        if not keywords.get('stream'):
            value.choices[0].message.content = 'DELIBERATELY CORRUPTED SDK VALUE'
        return value

    def wrong_sdk_accumulation(*positional, **keywords):
        value = original_final(*positional, **keywords)
        # Drops the repeated delta in one stream case and invents text in the
        # others; all three accumulated stream results are therefore wrong.
        value.choices[0].message.content = 'ha'
        return value

    def corrupt_reasoning(value):
        message = value.choices[0].message
        if getattr(message, 'reasoning', None) is not None:
            message.reasoning = 'DELIBERATELY CORRUPTED SDK REASONING'
        return value

    def wrong_response_reasoning(*positional, **keywords):
        value = original_create(*positional, **keywords)
        return value if keywords.get('stream') else corrupt_reasoning(value)

    def wrong_stream_reasoning(*positional, **keywords):
        return corrupt_reasoning(original_final(*positional, **keywords))

    with patch.object(Completions, 'create', wrong_sdk_response):
        broken_response = run()
    with patch.object(ChatCompletionStream, 'get_final_completion', wrong_sdk_accumulation):
        broken_stream = run()
    with patch.object(Completions, 'create', wrong_response_reasoning), patch.object(ChatCompletionStream, 'get_final_completion', wrong_stream_reasoning):
        broken_reasoning = run()
    assert sum(r['status'] == 'fail' for r in broken_response['results']) == 4
    assert sum(r['status'] == 'fail' for r in broken_stream['results']) == 3
    assert sum(r['status'] == 'fail' for r in broken_reasoning['results']) == 2
    for broken in [broken_response, broken_stream, broken_reasoning]:
        try:
            validate_report.validate(broken, args.corpus, ['openai_chat'], True)
        except ValueError:
            pass
        else:
            raise AssertionError('broken SDK claimed a complete selected scope')
    for name, report in [('report', baseline), ('negative-response', broken_response), ('negative-stream', broken_stream), ('negative-reasoning', broken_reasoning)]:
        (args.out / (name + '.json')).write_text(json.dumps(report, indent=2) + '\n')
    modules = {}
    for name in ['openai', 'openai.resources.chat.completions.completions',
                 'openai.lib.streaming.chat._completions', 'httpx2', 'pydantic']:
        module = sys.modules[name]
        path = Path(module.__file__)
        modules[name] = {'file': path.name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    evidence = {'reporter': reporter, 'entry_points': calls,
                'options': {'max_retries': 0, 'trust_env': False, 'network': 'HTTPX2 MockTransport only'},
                'modules': modules, 'summary': summary,
                'negative_controls': {'sdk_response_corruption_failed_cases': 4,
                                      'sdk_stream_result_corruption_failed_cases': 3,
                                      'sdk_reasoning_corruption_failed_cases': 2},
                'limits': ['SDK externally maintained; this bridge is maintained by llmserde.',
                           'Fixed fixture response interpretation, not live deployment behavior.',
                           'Transport uses synthetic SSE framing restored from case payloads.']}
    (args.out / 'evidence.json').write_text(json.dumps(evidence, indent=2) + '\n')
    print(json.dumps(evidence, indent=2))


if __name__ == '__main__':
    main()
