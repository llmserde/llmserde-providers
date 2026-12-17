"""Execute whitespace/Unicode framing regressions through the pinned SDK."""
import json
from pathlib import Path
import unittest
import adapter

class Framing(unittest.TestCase):
    def test_multiline_sdk_equivalence(self):
        corpus=Path(__file__).resolve().parents[2]
        # This control needs nonempty answer deltas. Filesystem order must not
        # select a tool-only/reasoning stream as the corpus gains cases.
        case=json.loads((corpus/'transcripts/openai/stream_repeated_token.json').read_text())
        frames=case['stream']
        compact=[]; pretty=[]
        for f in frames:
            data=f if isinstance(f,str) else f['data']
            if data=='[DONE]': compact.append(data);pretty.append(data);continue
            body=json.loads(data)
            for choice in body.get('choices',[]):
                delta=choice.get('delta',{})
                if delta.get('content'): delta['content'] += ' é🌍\u2028'
            compact.append(json.dumps(body,ensure_ascii=False))
            pretty.append(json.dumps(body,ensure_ascii=False,indent=2)+'\n')
        expected=adapter.stream(compact)
        self.assertIn('é🌍',expected['text'])
        self.assertEqual(adapter.stream(pretty),expected)
        self.assertEqual(adapter.stream([{'event':'message','data':f} for f in pretty]),expected)
        self.assertEqual(adapter.stream(pretty + ['[DONE]', 'not JSON after DONE']),expected)

    def test_named_event_and_terminal_bytes(self):
        payload='{\n  "text": "é🌍\u2028"\n}\n'
        encoded=adapter.encode_sse([{'event':'message','data':payload},'[DONE]']).decode()
        first,last=encoded.split('\n\n')[:2]
        self.assertEqual(first.splitlines()[0],'event: message')
        # split only LF: U+2028 is payload text, not an SSE line boundary.
        joined='\n'.join(line[6:] for line in first.split('\n') if line.startswith('data: '))
        self.assertEqual(joined,payload)
        self.assertEqual(last,'data: [DONE]')

    def test_metadata_injection_refused(self):
        for name in ['message\ndata: [DONE]','x\ry']:
            with self.assertRaises(ValueError):adapter.encode_sse([{'event':name,'data':'{}'}])
        with self.assertRaises(ValueError):adapter.encode_sse(['{\r\n}'])

if __name__=='__main__':unittest.main()
