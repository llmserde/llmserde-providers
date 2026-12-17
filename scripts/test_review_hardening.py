#!/usr/bin/env python3
"""Adversarial cases use disposable corpus copies; no native dependencies."""
import copy, hashlib, json, pathlib, shutil, subprocess, sys, tempfile, unittest
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'conformance/examples'))
import replay, validate_report

class Hardening(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = pathlib.Path(self.temp.name)/'corpus'
        shutil.copytree(ROOT/'conformance', self.root)

    def corrupt(self, mutation):
        index = json.loads((self.root/'index.json').read_text())
        entry = index['cases'][-1]; path = self.root/entry['path']
        case = json.loads((ROOT/'conformance'/entry['path']).read_text()); raw = mutation(case)
        path.write_text(raw if isinstance(raw,str) else json.dumps(case))
        entry['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        (self.root/'index.json').write_text(json.dumps(index))

    def test_invalid_cases_rejected_before_any_decoder(self):
        mutations = [lambda c:c.pop('description') and None, lambda c:c.update(source=7),
          lambda c:c.update(response={},stream=['{}'],transport='sse'),
          lambda c:c.update(expect={'usage':{'total_tokens':float('inf')}}),
          lambda c:c.update(expect={'usage':{'total_tokens':True}}),
          lambda c:c.update(expect={'unknown':'value'}),
          lambda c:c.update(response={'x':float('inf')}),
          lambda c:c.update(expect={}),
          lambda c:json.dumps(c).replace('"expect": {','"expect": {"text":"wrong","text":"right",',1)]
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                self.corrupt(mutate)
                called=[]
                dec=lambda _:called.append(True) or {}
                with self.assertRaises(ValueError):
                    replay.run(self.root,decoders={p:(dec,dec) for p in replay.DECODERS},reporter='test@1')
                self.assertEqual(called,[])

    def test_invalid_manifest_objects(self):
        report=replay.run(self.root); raw=json.dumps(report).encode()
        for value in [None,[],1,'x']:
            with self.subTest(value=value),self.assertRaises(ValueError):
                validate_report.validate_execution(value,raw,report,self.root)
        path=pathlib.Path(self.temp.name)/'report.json';path.write_bytes(raw)
        baseline=replay.execution_manifest(self.root,path,None,False)
        for field in ['configuration','environment','identity_sha256']:
            for value in [None,[],1,'x']:
                m=copy.deepcopy(baseline);m[field]=value
                with self.subTest(field=field,value=value),self.assertRaises(ValueError):
                    validate_report.validate_execution(m,raw,report,self.root)

    def test_output_cannot_destroy_inputs_or_existing_evidence(self):
        fixture=next((self.root/'transcripts').rglob('*.json'))
        link=pathlib.Path(self.temp.name)/'alias';link.symlink_to(self.root/'index.json')
        hard=pathlib.Path(self.temp.name)/'hard';hard.hardlink_to(fixture)
        existing=pathlib.Path(self.temp.name)/'existing.json';existing.write_text('keep')
        for path in [self.root/'index.json',self.root/'case.schema.json',fixture,link,hard,existing]:
            before=path.read_bytes()
            result=subprocess.run([sys.executable,str(ROOT/'conformance/examples/replay.py'),'--corpus',str(self.root),'--report',str(path)],capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0,str(path));self.assertEqual(path.read_bytes(),before)
            self.assertNotIn('Traceback',result.stderr)

    def test_cli_invalid_manifest_is_concise(self):
        report=replay.run(self.root)
        path=pathlib.Path(self.temp.name)/'report.json';path.write_text(json.dumps(report))
        manifest=pathlib.Path(self.temp.name)/'manifest.json'
        for value in [None,[],1,'x', {'configuration':[]}]:
            manifest.write_text(json.dumps(value))
            result=subprocess.run([sys.executable,str(ROOT/'conformance/examples/validate_report.py'),str(path),'--corpus',str(self.root),'--execution',str(manifest)],capture_output=True,text=True)
            self.assertEqual(result.returncode,1)
            self.assertIn('INVALID:',result.stderr)
            self.assertNotIn('Traceback',result.stderr)

    def test_json_bounds_and_numbers(self):
        for text in ['{"x":Infinity}','{"x":NaN}','{"x":1e9999}', '{"x":1,"x":2}', '['*129+'0'+']'*129, ' '* (replay.MAX_JSON_BYTES+1)]:
            with self.subTest(prefix=text[:30]),self.assertRaises(ValueError): replay.load_json(text)
        self.assertEqual(replay.load_json('{"value":"[\\\"{"}'), {'value':'["{'})

    def test_new_evidence_and_interrupted_publish(self):
        from unittest.mock import patch
        import os
        target=pathlib.Path(self.temp.name)/'new-report.json'
        paths=replay.output_paths(target); report=replay.run(self.root)
        real_link=os.link
        def interrupted(source,destination):
            if destination == target: raise OSError('simulated interruption')
            return real_link(source,destination)
        with patch('os.link',side_effect=interrupted),self.assertRaises(OSError):
            replay.write_evidence(paths,report,self.root,None,False,None,None)
        self.assertFalse(target.exists())
        self.assertFalse(list(target.parent.glob('.llmserde-evidence-*')))
        # The orphan companion is complete JSON, but cannot establish a report.
        self.assertIsInstance(replay.load_json(paths[1].read_bytes()),dict)
        with self.assertRaises(ValueError): replay.output_paths(target)
        fresh=pathlib.Path(self.temp.name)/'fresh.json'
        replay.write_evidence(replay.output_paths(fresh),report,self.root,None,False,None,None)
        self.assertEqual(replay.load_json(fresh.read_bytes()),report)

if __name__=='__main__':unittest.main()
