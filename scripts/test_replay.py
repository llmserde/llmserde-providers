#!/usr/bin/env python3
"""Negative controls operate on disposable copies, never the shared corpus."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import sys
import copy
import unittest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location('replay', ROOT / 'conformance/examples/replay.py')
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)
sys.path.insert(0, str(ROOT / 'conformance/examples'))
import validate_report



class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'corpus'
        shutil.copytree(ROOT / 'conformance', self.root)

    def complete(self, report):
        return bool(report['results']) and all(r['status'] == 'pass' for r in report['results'])

    def test_response_indices_are_bounded_before_allocation(self):
        for index in [-1, True, 1.5, "0", 2147483647, 1024]:
            frames = [json.dumps({"type":"response.output_item.added","output_index":0,"item":{"type":"message","content":[]}}),
                      json.dumps({"type":"response.content_part.added","output_index":0,"content_index":index,"part":{"type":"output_text","text":"ok"}})]
            with self.assertRaisesRegex(ValueError, "resource policy"):
                replay.responses_stream(frames)
        frames[1] = json.dumps({"type":"response.content_part.added","output_index":0,"content_index":0,"part":{"type":"output_text","text":"ok"}})
        self.assertEqual(replay.responses_stream(frames)["text"], "ok")
        with self.assertRaisesRegex(ValueError, "resource policy"):
            replay.responses_stream([json.dumps({"type":"unknown"})] * (replay.MAX_RESPONSE_EVENTS + 1))

    def test_response_aggregate_expansion_budget(self):
        frames = []
        for index in range(5):
            frames.extend([
                json.dumps({"type":"response.output_item.added","output_index":index,"item":{"type":"message","content":[]}}),
                json.dumps({"type":"response.content_part.added","output_index":index,"content_index":1023,"part":{"type":"output_text","text":"x"}}),
            ])
        with self.assertRaisesRegex(ValueError, "content budget"):
            replay.responses_stream(frames)
        for index in [True, -1, 2147483647]:
            with self.assertRaisesRegex(ValueError, "resource policy"):
                replay.responses_stream([json.dumps({"type":"response.output_item.added","output_index":index,"item":{}})])
        from unittest.mock import patch
        with patch.object(replay, 'MAX_RESPONSE_BYTES', 16):
            with self.assertRaisesRegex(ValueError, "stream budget"):
                replay.responses_stream([json.dumps({"type":"unknown"})])

    def test_anthropic_terminal_event_freezes_message(self):
        frames = [
            {"type":"message_start","message":{"usage":{}}},
            {"type":"content_block_start","index":0,"content_block":{"type":"text","text":"A"}},
            {"type":"content_block_stop","index":0},
            {"type":"message_delta","delta":{"stop_reason":"end_turn"}},
            {"type":"message_stop"},
        ]
        self.assertEqual(replay.anthropic_stream(list(map(json.dumps,frames)))["text"], "A")
        with self.assertRaisesRegex(ValueError, "missing message_stop"):
            replay.anthropic_stream(list(map(json.dumps, frames[:-1])))
        for tail in [
            {"type":"content_block_delta","index":0,"delta":{"text":"TAIL"}},
            {"type":"content_block_delta","index":0,"delta":{"partial_json":"{}"}},
            {"type":"message_delta","delta":{"stop_reason":"max_tokens"}},
            {"type":"message_stop"},
        ]:
            with self.assertRaisesRegex(ValueError, "after message_stop"):
                replay.anthropic_stream(list(map(json.dumps, [*frames,tail])))

    def test_anthropic_block_lifecycle_is_monotonic(self):
        prefix = [
            {"type":"message_start","message":{"usage":{}}},
            {"type":"content_block_start","index":0,
             "content_block":{"type":"text","text":"A"}},
        ]
        valid = [*prefix, {"type":"content_block_delta","index":0,
                           "delta":{"text":"B"}},
                 {"type":"content_block_stop","index":0},
                 {"type":"message_stop"}]
        self.assertEqual(
            replay.anthropic_stream(list(map(json.dumps, valid)))["text"], "AB")
        invalid_tails = [
            [{"type":"content_block_stop","index":0},
             {"type":"content_block_delta","index":0,"delta":{"text":"TAIL"}},
             {"type":"message_stop"}],
            [{"type":"content_block_start","index":0,
              "content_block":{"type":"text","text":"REPLACED"}}],
            [{"type":"content_block_stop","index":1}],
            [{"type":"message_stop"}],
        ]
        for tail in invalid_tails:
            with self.subTest(tail=tail), self.assertRaisesRegex(ValueError, "stream policy"):
                replay.anthropic_stream(list(map(json.dumps, [*prefix, *tail])))

    def test_responses_lifecycle_and_identity_are_monotonic(self):
        def response(status, ident="r1"):
            return {
                "id": ident,
                "status": status,
                "output": [{"type":"message","content":[
                    {"type":"output_text","text":"x"}]}],
            }
        for kind, status in [("response.completed", "completed"),
                             ("response.failed", "failed"),
                             ("response.incomplete", "incomplete")]:
            self.assertEqual(replay.responses_stream([
                json.dumps({"type":kind,"response":response(status)})])["status"], status)
            wrong = "failed" if status == "completed" else "completed"
            with self.assertRaisesRegex(ValueError, "contradiction"):
                replay.responses_stream([
                    json.dumps({"type":kind,"response":response(wrong)})])
        with self.assertRaisesRegex(ValueError, "nonterminal"):
            replay.responses_stream([json.dumps({
                "type":"response.in_progress","response":response("completed")})])
        with self.assertRaisesRegex(ValueError, "after terminal"):
            replay.responses_stream([
                json.dumps({"type":"response.completed",
                            "response":response("completed")}),
                json.dumps({"type":"response.completed",
                            "response":response("completed")}),
            ])
        with self.assertRaisesRegex(ValueError, "identity changed"):
            replay.responses_stream([
                json.dumps({"type":"response.in_progress",
                            "response":response("in_progress")}),
                json.dumps({"type":"response.completed",
                            "response":response("completed", "r2")}),
            ])

    def test_response_snapshot_content_budget_all_ingress_paths(self):
        def item(n):
            return {"type":"message","content":[{"type":"output_text","text":"x"} for _ in range(n)]}
        for n in [4096,4097]:
            for kind in ["response.output_item.added", "response.output_item.done", "response.created", "response.in_progress", "response.completed", "response.failed", "response.incomplete"]:
                event = {"type":kind}
                if kind.startswith("response.output_item"):
                    event.update(output_index=0,item=item(n))
                else:
                    status = {
                        "response.failed": "failed",
                        "response.incomplete": "incomplete",
                    }.get(kind, "completed" if kind == "response.completed" else "in_progress")
                    event['response']={"status":status,"output":[item(n)]}
                if n == 4097:
                    with self.assertRaisesRegex(ValueError, "content budget"):
                        replay.responses_stream([json.dumps(event)])
                else:
                    replay.responses_stream([json.dumps(event)])
        # A replacement releases the old item's slots rather than accumulating them.
        events = [{"type":"response.output_item.added","output_index":0,"item":item(4096)},
                  {"type":"response.output_item.done","output_index":0,"item":item(1)},
                  {"type":"response.output_item.added","output_index":1,"item":item(4095)}]
        self.assertEqual(len(replay.responses_stream(list(map(json.dumps, events)))["text"]),4096)
        events[-1]['item']=item(4096)
        with self.assertRaisesRegex(ValueError, "content budget"):
            replay.responses_stream(list(map(json.dumps,events)))

    def test_chat_choice_zero_is_stable(self):
        def choice(i, text, finish=None):
            return {"index":i,"delta":{"content":text},"finish_reason":finish}
        for chunks in [
            [[choice(0,"Alpha ")],[choice(1,"Beta ")],[choice(0,"one","stop")],[choice(1,"two","length")]],
            [[choice(1,"Beta "),choice(0,"Alpha ")],[],[choice(0,"one","stop"),choice(1,"two","length")]],
        ]:
            observed = replay.decode_stream([json.dumps({"choices":c}) for c in chunks])
            self.assertEqual(observed["text"], "Alpha one")
            self.assertEqual(observed["finish_reason"], "stop")
        self.assertEqual(replay.decode_response({"choices":[{"index":1,"message":{"content":"wrong"}},{"index":0,"message":{"content":"right"}}]})["text"], "right")

    def test_json_equality_distinguishes_boolean_and_number(self):
        self.assertFalse(replay.json_equal(False, 0))
        self.assertFalse(replay.json_equal({'nested': [True]}, {'nested': [1]}))
        self.assertTrue(replay.json_equal({'n': 1}, {'n': 1.0}))
        self.assertFalse(replay.json_equal('1', 1))

    def test_vllm_native_reasoning_is_separate_and_choice_zero_only(self):
        body = {"choices": [
            {"index": 1, "message": {"reasoning": "wrong", "content": "wrong"}},
            {"index": 0, "message": {"reasoning": "check ", "content": "answer"}},
        ]}
        observed = replay.vllm_response(body)
        self.assertEqual(observed['text'], 'answer')
        self.assertEqual(observed['reasoning_content'], 'check ')
        frames = [
            json.dumps({"choices": [{"index": 1, "delta": {"reasoning": "wrong"}},
                                    {"index": 0, "delta": {"reasoning": "check "}}]}),
            json.dumps({"choices": [{"index": 0, "delta": {"reasoning": "check ", "content": "answer"}}]}),
            '[DONE]',
            json.dumps({"choices": [{"index": 0, "delta": {"reasoning": "ignored"}}]}),
        ]
        observed = replay.vllm_stream(frames)
        self.assertEqual(observed['reasoning_content'], 'check check ')
        self.assertEqual(observed['text'], 'answer')

    def test_vllm_reasoning_alias_policy_does_not_concatenate_or_hide_errors(self):
        for message, expected in [
            ({}, ''), ({'reasoning': None}, ''),
            ({'reasoning': 'current'}, 'current'),
            ({'reasoning_content': 'legacy'}, 'legacy'),
            ({'reasoning': None, 'reasoning_content': 'legacy'}, 'legacy'),
            ({'reasoning': 'same', 'reasoning_content': 'same'}, 'same'),
            ({'reasoning': '', 'reasoning_content': ''}, ''),
        ]:
            self.assertEqual(replay.vllm_reasoning(message), expected)
        for message in [
            {'reasoning': 'current', 'reasoning_content': 'legacy'},
            {'reasoning': '', 'reasoning_content': 'legacy'},
            {'reasoning': False}, {'reasoning': 3}, {'reasoning': []},
            {'reasoning_content': {}},
        ]:
            with self.subTest(message=message), self.assertRaises(ValueError):
                replay.vllm_response({'choices': [{'message': message}]})
            with self.subTest(message=message), self.assertRaises(ValueError):
                replay.vllm_stream([json.dumps({'choices': [{'delta': message}]})])

    def test_custom_chat_decoder_is_not_bypassed_for_vllm(self):
        report = replay.run(self.root, protocols=['openai_chat'],
                            decoders=replay.DECODERS, reporter='unextended-chat@1')
        rows = [row for row in report['results'] if '/vllm/' in row['case']]
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row['status'] == 'fail' for row in rows))
        self.assertTrue(all('reasoning_content' in row['detail'] for row in rows))

    def test_boolean_usage_does_not_pass_numeric_expectation(self):
        index = json.loads((self.root / 'index.json').read_text())
        entry = next(e for e in index['cases'] if e['protocol'] == 'openai_chat')
        path = self.root / entry['path']
        case = json.loads(path.read_text()); case['expect'] = {'usage': {'prompt_tokens': 0}}
        path.write_text(json.dumps(case)); entry['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        (self.root / 'index.json').write_text(json.dumps(index))
        wrong = lambda _: {'usage': {'prompt_tokens': False}}
        report = replay.run(self.root, reporter='test-decoder@1', decoders={'openai_chat': (wrong, wrong)})
        row = next(r for r in report['results'] if r['case'] == entry['path'])
        self.assertEqual(row['status'], 'fail')

    def test_report_integrity_and_completeness(self):
        report = replay.run(self.root)
        valid = validate_report.validate(report, self.root)
        self.assertEqual(valid['counts']['pass'], 27)
        self.assertFalse(valid['whole_corpus_complete'])
        with self.assertRaises(ValueError):
            validate_report.validate(report, self.root, require_complete=True)
        for mutate in [
            lambda r: r['results'].append(r['results'][0]),
            lambda r: r['results'][0].update(case='invented.json'),
            lambda r: r['corpus'].update(index_sha256='0' * 64),
            lambda r: r['results'][0].update(status='not_run', detail=''),
            lambda r: r['results'][0].update(fidelity='exact'),
            lambda r: r.update(extra='not allowed'),
        ]:
            bad = copy.deepcopy(report); mutate(bad)
            with self.assertRaises(ValueError):
                validate_report.validate(bad, self.root)
        incomplete = copy.deepcopy(report); incomplete['results'].pop(0)
        self.assertEqual(len(validate_report.validate(incomplete, self.root)['missing']), 1)
        exact = copy.deepcopy(report)
        exact['results'][0].update(fidelity='exact', preservation={
            'scope': '/message/content', 'equality': 'JSON string equality',
            'oracle': 'example-only:test_content_identity@abc'})
        validate_report.validate(exact, self.root)

    def test_report_selected_scope_is_not_whole_corpus(self):
        report = replay.run(self.root, protocols=['openai_chat'])
        result = validate_report.validate(report, self.root, ['openai_chat'], True)
        self.assertTrue(result['selected_scope_complete'])
        self.assertFalse(result['whole_corpus_complete'])
        with self.assertRaises(ValueError):
            validate_report.validate(report, self.root, ['no-such-protocol'])
        index = json.loads((self.root / 'index.json').read_text())
        summary = replay.completion_summary(report, index, ['openai_chat'])
        self.assertTrue(summary['selected_scope_complete'])
        self.assertFalse(summary['whole_corpus_complete'])

    def test_execution_manifest_binds_runner_report_and_scope(self):
        report_path = self.root / 'report.json'
        report_path.write_text(json.dumps(replay.run(self.root)))
        manifest = replay.execution_manifest(self.root, report_path, ['openai_chat'], False)
        self.assertEqual(manifest['report_sha256'], hashlib.sha256(report_path.read_bytes()).hexdigest())
        self.assertEqual(manifest['configuration']['protocols'], ['openai_chat'])
        self.assertIn('report.schema.json', manifest['identity_sha256'])
        self.assertEqual(manifest['runner_sha256'], hashlib.sha256(Path(replay.__file__).read_bytes()).hexdigest())

    def test_unknown_case_format_is_refused(self):
        index = json.loads((self.root / 'index.json').read_text())
        for version in [999, True, 1.0, None]:
            index['format_version'] = version
            (self.root / 'index.json').write_text(json.dumps(index))
            with self.assertRaisesRegex(ValueError, 'format'):
                replay.run(self.root)

    def test_empty_decoder_error_produces_valid_failure_report(self):
        def broken(_):
            raise ValueError()
        report = replay.run(self.root, reporter='test-decoder@1', decoders={'openai_chat': (broken, broken)})
        result = validate_report.validate(report, self.root)
        self.assertGreater(result['counts']['fail'], 0)

    def test_report_json_rejects_duplicate_members_and_nonfinite_numbers(self):
        for text in ['{"results": [], "results": []}', '{"n": NaN}', '{"n": Infinity}']:
            with self.assertRaises(ValueError):
                validate_report.load_report(text)

    def test_external_decoder_requires_truthful_attribution(self):
        with self.assertRaisesRegex(ValueError, 'reporter'):
            replay.run(self.root, decoders={})
        report = replay.run(self.root, decoders={}, reporter='external-sdk@2.1')
        self.assertEqual(report['reporter'], 'external-sdk@2.1')
        report_path = self.root / 'external-report.json'
        report_path.write_text(json.dumps(report))
        adapter = self.root / 'adapter.py'; adapter.write_text('DECODERS = {}\n')
        self.assertEqual(replay.load_adapter(adapter), {})
        manifest = replay.execution_manifest(self.root, report_path, None, False, adapter)
        self.assertEqual(manifest['implementation'], report['reporter'])
        self.assertEqual(manifest['adapter_sha256'], hashlib.sha256(adapter.read_bytes()).hexdigest())

    def test_execution_identity_tampering_is_rejected(self):
        report = replay.run(self.root)
        path = self.root / 'report.json'; path.write_text(json.dumps(report))
        manifest = replay.execution_manifest(self.root, path, None, False)
        check = lambda m: validate_report.validate_execution(m, path.read_bytes(), report, self.root)
        self.assertTrue(check(manifest)['execution_identity_verified'])
        for field, value in [('report_sha256', '0'*64), ('runner_sha256', '0'*64),
                             ('implementation', 'different@2'), ('manifest_version', True),
                             ('configuration', {'protocols': ['openai_chat']})]:
            mutated = copy.deepcopy(manifest); mutated[field] = value
            with self.assertRaises(ValueError): check(mutated)
        mutated = copy.deepcopy(manifest); mutated['identity_sha256']['../outside'] = '0'*64
        with self.assertRaises(ValueError): check(mutated)
        (self.root / 'report.schema.json').write_text('{}')
        with self.assertRaises(ValueError): check(manifest)

    def test_adapter_unsupported_and_runtime_failures_are_distinct(self):
        for exception, status in [(NotImplementedError, 'unsupported'), (RuntimeError, 'fail')]:
            def decoder(_):
                raise exception('SDK path unavailable')
            report = replay.run(self.root, decoders={'openai_chat': (decoder, decoder)}, reporter='sdk@1')
            self.assertTrue(all(r['status'] == status for r in report['results']
                                if r['case'] in {e['path'] for e in json.loads((self.root / 'index.json').read_text())['cases'] if e['protocol'] == 'openai_chat'}))
            validate_report.validate(report, self.root)

    def test_dependency_identity_requires_matching_lock(self):
        report = replay.run(self.root)
        path = self.root / 'report.json'; path.write_text(json.dumps(report))
        lock = self.root / 'requirements.lock'; lock.write_text('example==1\n')
        manifest = replay.execution_manifest(self.root, path, None, False, dependency_lock=lock)
        self.assertTrue(manifest['environment']['distributions'])
        with self.assertRaisesRegex(ValueError, 'dependency-lock'):
            validate_report.validate_execution(manifest, path.read_bytes(), report, self.root)
        result = validate_report.validate_execution(manifest, path.read_bytes(), report, self.root, dependency_lock=lock)
        self.assertTrue(result['execution_identity_verified'])
        lock.write_text('example==2\n')
        with self.assertRaisesRegex(ValueError, 'dependency-lock'):
            validate_report.validate_execution(manifest, path.read_bytes(), report, self.root, dependency_lock=lock)

    def test_supported_scope_and_missing_feature(self):
        report = replay.run(self.root)
        self.assertEqual(sum(r['status'] == 'pass' for r in report['results']), 27)
        self.assertEqual(sum(r['status'] == 'unsupported' for r in report['results']), 3)
        self.assertFalse(self.complete(report))
        self.assertFalse(self.complete(replay.run(self.root, reporter='test-decoder@1', decoders={})))

    def test_wrong_decoder(self):
        report = replay.run(self.root, reporter='test-decoder@1', decoders={'openai_chat': (lambda _: {}, lambda _: {})})
        self.assertTrue(any(r['status'] == 'fail' for r in report['results']))

    def test_filtered_and_empty_runs(self):
        self.assertFalse(self.complete(replay.run(self.root, protocols=['openai_chat'])))
        self.assertTrue(all(r['status'] == 'not_run' for r in replay.run(self.root, protocols=[])['results']))
        index = json.loads((self.root / 'index.json').read_text())
        index.update(cases=[], case_count=0)
        (self.root / 'index.json').write_text(json.dumps(index))
        with self.assertRaises(ValueError):
            replay.run(self.root)

    def test_missing_fixture(self):
        next((self.root / 'transcripts').rglob('*.json')).unlink()
        with self.assertRaises(ValueError):
            replay.run(self.root)

    def test_mutated_expectation_with_updated_hash(self):
        index = json.loads((self.root / 'index.json').read_text())
        entry = next(e for e in index['cases'] if e['protocol'] == 'openai_chat')
        path = self.root / entry['path']
        case = json.loads(path.read_text())
        case['expect']['text'] = 'deliberately wrong'
        path.write_text(json.dumps(case))
        with self.assertRaises(ValueError):
            replay.run(self.root)
        entry['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        (self.root / 'index.json').write_text(json.dumps(index))
        self.assertTrue(any(r['status'] == 'fail' for r in replay.run(self.root)['results']))

    def test_responses_without_terminal_snapshot(self):
        # A terminal whole-response snapshot must not mask broken delta assembly.
        for path in (self.root / 'transcripts/openai_responses').glob('stream_*.json'):
            case = json.loads(path.read_text())
            frames = [json.loads(f if isinstance(f, str) else f['data']) for f in case['stream']]
            frames = [json.dumps(f) for f in frames if f['type'] not in ('response.completed', 'response.failed', 'response.incomplete')]
            actual = replay.responses_stream(frames)
            for key in ('text', 'tool_calls'):
                if key in case['expect']:
                    self.assertEqual(actual[key], case['expect'][key], str(path))
            self.assertEqual(actual['status'], 'in_progress')

    def test_anthropic_failure_is_not_completion(self):
        # Regression inputs are outside corpus v1: it has no expected-error field.
        for fixture, expected in [
            ('anthropic_stream_error.json', 'overloaded_error'),
        ]:
            event = (ROOT / 'tests/fixtures' / fixture).read_text()
            for suffix in ([], ['{"type":"message_stop"}']):
                with self.assertRaisesRegex(ValueError, expected):
                    replay.anthropic_stream([event, *suffix])

    def test_anthropic_server_tool_is_preserved_without_caller_call(self):
        start = (ROOT / 'tests/fixtures/anthropic_server_tool_start.json').read_text()
        frames = [json.dumps({'type':'message_start','message':{'usage':{}}}),
            start, json.dumps({'type':'content_block_delta','index':0,'delta':{
            'type':'input_json_delta','partial_json':'{"query":"weather"}'}}),
            '{"type":"content_block_stop","index":0}', '{"type":"message_stop"}']
        actual = replay.anthropic_stream(frames)
        self.assertEqual(actual['tool_calls'], [])
        self.assertEqual(actual['anthropic_content'], [{
            'type':'server_tool_use','id':'srvtoolu_1','name':'web_search','input':{'query':'weather'}}])

    # -- the MCP-boundary suite, replayed from the same disposable copy --------

    def boundary_root(self):
        return self.root / 'boundary'

    def test_boundary_suite_replays_without_failures(self):
        # `jsonschema` is optional, so the passing/unsupported split depends on
        # the environment. What must hold everywhere: nothing fails, nothing is
        # missing, and no case is silently skipped.
        report = replay.run_boundary(self.boundary_root())
        index = json.loads((self.boundary_root() / 'index.json').read_text())
        statuses = [row['status'] for row in report['results']]
        self.assertEqual(len(statuses), index['case_count'])
        self.assertNotIn('fail', statuses)
        self.assertEqual(sum(s in ('pass', 'unsupported') for s in statuses), len(statuses))
        for row in report['results']:
            if row['status'] != 'pass':
                self.assertTrue(row['detail'].strip())

    def test_boundary_decisions_are_asserted_not_assumed(self):
        # A decoder that admits everything must fail the refusal cases; one that
        # refuses everything must fail the admissible ones. Neither can pass.
        for decision in [
            {'parser': {'status': 'accepted'}, 'schema': 'passed', 'admission': 'allowed',
             'dispatch': 'sent', 'interaction': 'completed', 'result': 'available', 'outcome': 'succeeded'},
            {'parser': {'status': 'not_run'}, 'schema': 'not_run', 'admission': 'refused',
             'dispatch': 'not_sent', 'interaction': 'not_started', 'result': 'unavailable', 'outcome': 'none'},
        ]:
            report = replay.run_boundary(self.boundary_root(),
                                         lambda tool, proposal, response: dict(decision),
                                         reporter='test-host@1')
            self.assertTrue(any(row['status'] == 'fail' for row in report['results']), decision)

    def boundary_decoder(self, tweak=lambda decision: None):
        """A decoder that replays each case's own recorded decisions, tweaked.

        Keyed on the proposal and the recorded reply together, which is exactly
        what a decoder is given -- and what distinguishes case 1 from cases 8
        and 9, whose proposals are byte-identical and whose replies are not.
        Deliberately independent of `jsonschema`, so these assertions hold in
        every environment.
        """
        table = {}
        for path in sorted((self.boundary_root() / 'cases').glob('*.json')):
            case = json.loads(path.read_text())
            key = json.dumps([case['proposal'], case.get('response')], sort_keys=True)
            self.assertNotIn(key, table, 'two cases a decoder cannot tell apart')
            table[key] = case['expect']

        def decoder(tool, proposal, response):
            decision = {key: value
                        for key, value in table[json.dumps([proposal, response], sort_keys=True)].items()
                        if key != 'reason'}
            tweak(decision)
            return decision

        return decoder

    def test_boundary_decisions_are_compared_one_by_one(self):
        self.assertTrue(all(row['status'] == 'pass' for row in replay.run_boundary(
            self.boundary_root(), self.boundary_decoder(), reporter='test-host@1')['results']))

        # The error this suite exists to catch since case 8: reading an
        # `input_required` reply as a refused dispatch. Such a host gets the
        # parser, the schema and admission right on every case and still
        # reports a delivered request as one that never went out.
        def conflate(decision):
            if decision['interaction'] == 'awaiting_input':
                decision.update(dispatch='not_sent', interaction='not_started')

        report = replay.run_boundary(self.boundary_root(), self.boundary_decoder(conflate),
                                     reporter='test-host@1')
        failed = [row for row in report['results'] if row['status'] == 'fail']
        self.assertEqual(len(failed), 1, 'conflating dispatch with completion went unnoticed')
        self.assertIn('dispatch', failed[0]['detail'])
        self.assertIn('interaction', failed[0]['detail'])

        # And every decision is load-bearing on its own: flipping any one of
        # them must be noticed, never absorbed by the others.
        for field, wrong in [('admission', 'refused'), ('dispatch', 'not_sent'),
                             ('interaction', 'not_started'), ('result', 'available'),
                             ('outcome', 'succeeded')]:
            report = replay.run_boundary(
                self.boundary_root(),
                self.boundary_decoder(lambda decision, f=field, w=wrong: decision.update({f: w})),
                reporter='test-host@1')
            failed = [row for row in report['results'] if row['status'] == 'fail']
            self.assertTrue(failed, field)
            for row in failed:
                self.assertIn(field, row['detail'])

        # The error this suite exists to catch since case 9: reading a
        # tool-reported error as no result at all. A host that conflates a
        # `failed` outcome with `result: unavailable` gets every other case
        # right and still hides that a delivered call was answered.
        def conflate_failed_with_unavailable(decision):
            if decision['outcome'] == 'failed':
                decision.update(result='unavailable', outcome='none')

        report = replay.run_boundary(
            self.boundary_root(), self.boundary_decoder(conflate_failed_with_unavailable),
            reporter='test-host@1')
        failed = [row for row in report['results'] if row['status'] == 'fail']
        self.assertEqual(len(failed), 1, 'conflating a failed outcome with an unavailable result went unnoticed')
        self.assertIn('case9', failed[0]['case'])
        self.assertIn('result', failed[0]['detail'])
        self.assertIn('outcome', failed[0]['detail'])

    def test_boundary_decoder_requires_truthful_attribution(self):
        with self.assertRaisesRegex(ValueError, 'reporter'):
            replay.run_boundary(self.boundary_root(), lambda tool, proposal, response: {})
        with self.assertRaisesRegex(ValueError, 'callable'):
            replay.run_boundary(self.boundary_root(), 'not a decoder', reporter='test-host@1')

    def test_boundary_case_edits_need_an_updated_index(self):
        index = json.loads((self.boundary_root() / 'index.json').read_text())
        entry = index['cases'][0]
        path = self.boundary_root() / entry['path']
        case = json.loads(path.read_text())
        case['expect']['reason'] = 'deliberately different'
        path.write_text(json.dumps(case))
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            replay.run_boundary(self.boundary_root())
        entry['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        (self.boundary_root() / 'index.json').write_text(json.dumps(index))
        self.assertTrue(replay.run_boundary(self.boundary_root())['results'])
        path.unlink()
        with self.assertRaisesRegex(ValueError, 'inventory mismatch'):
            replay.run_boundary(self.boundary_root())

    def test_boundary_case_validation_precedes_any_decoder(self):
        index = json.loads((self.boundary_root() / 'index.json').read_text())
        entry = index['cases'][0]
        path = self.boundary_root() / entry['path']
        case = json.loads(path.read_text())
        for mutate in [
            lambda c: c['proposal'].update(arguments='{}'),
            lambda c: c['source'].update(redacted=True),
            lambda c: c['expect']['parser'].update(code='duplicate_key'),
            lambda c: c.update(format_version=2),
            lambda c: c['expect'].update(reason=''),
            # The five decisions have closed vocabularies of their own; the old
            # single-verdict spellings are not values any of them accepts.
            lambda c: c['expect'].update(dispatch='allowed'),
            lambda c: c['expect'].update(admission='sent'),
            lambda c: c['expect'].update(interaction='awaiting'),
            lambda c: c['expect'].update(result='unsupported'),
            lambda c: c['expect'].update(outcome='unsupported'),
            # `outcome` and `result` are two separate facts, but not any two:
            # `none` may only pair with `unavailable`, so a case cannot claim
            # a received-but-unclassified result, or a classified-but-absent one.
            lambda c: c['expect'].update(outcome='none', result='available'),
            lambda c: c['expect'].update(outcome='succeeded', result='unavailable'),
            lambda c: c.update(response={'result_type': 'partial'}),
            # A tool execution error is not a third resultType; the suite no
            # longer accepts the synthetic `error` value it used to.
            lambda c: c.update(response={'result_type': 'error', 'is_error': True}),
            lambda c: c.update(response={'result_type': 'complete', 'is_error': 'yes'}),
        ]:
            mutated = copy.deepcopy(case)
            mutate(mutated)
            path.write_text(json.dumps(mutated))
            entry['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
            (self.boundary_root() / 'index.json').write_text(json.dumps(index))
            called = []
            with self.assertRaises(ValueError):
                replay.run_boundary(self.boundary_root(),
                                    lambda tool, proposal, response: called.append(1) or {},
                                    reporter='test-host@1')
            self.assertEqual(called, [], 'a decoder ran on an invalid case')

    def test_boundary_reports_validate_against_the_boundary_suite(self):
        report = replay.run_boundary(self.boundary_root())
        index = json.loads((self.boundary_root() / 'index.json').read_text())
        result = validate_report.validate(report, self.root, suite='boundary')
        self.assertEqual(result['selected_cases'], index['case_count'])
        self.assertEqual(result['missing'], [])

        # Every row check the corpus mode applies still applies here: the
        # report vocabulary is shared, only the dataset differs.
        for mutate in [
            lambda r: r['results'].append(r['results'][0]),
            lambda r: r['results'][0].update(case='cases/invented.json'),
            lambda r: r['corpus'].update(index_sha256='0' * 64),
            lambda r: r['results'][0].update(status='not_run', detail=''),
            lambda r: r['results'][0].update(status='sideways'),
            lambda r: r.update(extra='not allowed'),
        ]:
            bad = copy.deepcopy(report); mutate(bad)
            with self.assertRaises(ValueError):
                validate_report.validate(bad, self.root, suite='boundary')

        # A case id the boundary index does not list is not a boundary case,
        # however well-formed the row around it is.
        unknown = copy.deepcopy(report)
        unknown['results'][0]['case'] = 'transcripts/openai/tool_call_response.json'
        with self.assertRaisesRegex(ValueError, 'unknown'):
            validate_report.validate(unknown, self.root, suite='boundary')

        # The boundary suite has no wire contract to scope by.
        with self.assertRaisesRegex(ValueError, 'protocol'):
            validate_report.validate(report, self.root, ['openai_chat'], suite='boundary')
        with self.assertRaises(ValueError):
            validate_report.validate(report, self.root, suite='no-such-suite')

        # `--require-complete` means the same thing here as for the corpus:
        # every case in the selected scope passes. Replayed from each case's
        # own decisions so the assertion does not depend on `jsonschema`.
        complete = replay.run_boundary(self.boundary_root(), self.boundary_decoder(),
                                       reporter='test-host@1')
        self.assertTrue(validate_report.validate(complete, self.root, require_complete=True,
                                                 suite='boundary')['selected_scope_complete'])
        short = copy.deepcopy(complete); short['results'].pop()
        self.assertEqual(len(validate_report.validate(short, self.root, suite='boundary')['missing']), 1)
        with self.assertRaisesRegex(ValueError, 'completely passing'):
            validate_report.validate(short, self.root, require_complete=True, suite='boundary')

    def test_the_two_suites_reports_are_not_interchangeable(self):
        # Neither report names the other's index, so neither can stand in as
        # evidence for the other suite. This is the check that made a boundary
        # report unvalidatable before `--suite boundary` existed.
        boundary = replay.run_boundary(self.boundary_root())
        corpus = replay.run(self.root)
        with self.assertRaisesRegex(ValueError, 'different corpus'):
            validate_report.validate(corpus, self.root, suite='boundary')
        with self.assertRaisesRegex(ValueError, 'different corpus'):
            validate_report.validate(boundary, self.root)

    def test_boundary_execution_companion_is_verified_for_its_own_suite(self):
        report = replay.run_boundary(self.boundary_root())
        path = self.root / 'boundary-evidence.json'
        path.write_text(json.dumps(report))
        manifest = replay.execution_manifest(self.root, path, None, False, suite='boundary')
        result = validate_report.validate_execution(manifest, path.read_bytes(), report,
                                                    self.root, suite='boundary')
        self.assertTrue(result['execution_identity_verified'])

        # A corpus companion is not evidence for a boundary run, and the
        # boundary identity files are the ones that must match.
        corpus_manifest = replay.execution_manifest(self.root, path, None, False)
        with self.assertRaises(ValueError):
            validate_report.validate_execution(corpus_manifest, path.read_bytes(), report,
                                               self.root, suite='boundary')
        with self.assertRaisesRegex(ValueError, 'suite'):
            validate_report.validate_execution(manifest, path.read_bytes(), report, self.root)
        (self.boundary_root() / 'README.md').write_text('tampered\n')
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            validate_report.validate_execution(manifest, path.read_bytes(), report,
                                               self.root, suite='boundary')

    def test_boundary_evidence_names_the_boundary_suite(self):
        report_path = self.root / 'boundary-report.json'
        report_path.write_text(json.dumps(replay.run_boundary(self.boundary_root())))
        manifest = replay.execution_manifest(self.root, report_path, None, False, suite='boundary')
        self.assertEqual(manifest['configuration']['suite'], 'boundary')
        self.assertIn('boundary/index.json', manifest['identity_sha256'])
        self.assertNotIn('index.json', manifest['identity_sha256'])
        self.assertNotIn('case.schema.json', manifest['identity_sha256'])

    def test_anthropic_requires_terminal_event(self):
        case = json.loads((self.root / 'transcripts/anthropic/stream_message_lifecycle.json').read_text())
        with self.assertRaisesRegex(ValueError, 'message_stop'):
            replay.anthropic_stream(case['stream'][:-1])


if __name__ == '__main__':
    unittest.main()
