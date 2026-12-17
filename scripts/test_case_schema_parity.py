#!/usr/bin/env python3
"""Test-only jsonschema oracle; the distributed runner remains stdlib-only."""
import copy,json,pathlib,sys,unittest
from jsonschema import Draft202012Validator
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'conformance/examples'))
import replay

class SchemaParity(unittest.TestCase):
    def test_closed_v1_checker_matches_normative_schema(self):
        validator=Draft202012Validator(json.loads((ROOT/'conformance/case.schema.json').read_text()))
        cases=[json.loads(p.read_text()) for p in (ROOT/'conformance/transcripts').rglob('*.json')]
        base={'protocol':'openai_chat','implementation':'openai','description':'x','source':'x',
              'response':{},'expect':{'text':'','finish_reason':'stop','status':'x','reasoning_content':'',
              'tool_calls':[{'name':'x','arguments':'{}','call_id':'id'}],'usage':{'total_tokens':1}}}
        cases.append(base)
        stream=copy.deepcopy(base);del stream['response'];stream.update(stream=[{'event':'x','data':'{}'}],transport='sse');cases.append(stream)
        paths=[['protocol'],['implementation'],['description'],['source'],['response'],['expect'],
               ['expect','text'],['expect','finish_reason'],['expect','status'],['expect','reasoning_content'],
               ['expect','tool_calls'],['expect','tool_calls',0],['expect','tool_calls',0,'name'],
               ['expect','tool_calls',0,'arguments'],['expect','tool_calls',0,'call_id'],
               ['expect','usage'],['expect','usage','total_tokens']]
        for original,selected in [(base,paths),(stream,[['stream'],['stream',0],['stream',0,'event'],['stream',0,'data'],['transport']])]:
            for path in selected:
                for value in [None,False,True,-1,0,1,1.0,1.5,'', 'unknown',[],{},['x'],{'unknown':'x'}]:
                    c=copy.deepcopy(original);parent=c
                    for part in path[:-1]:parent=parent[part]
                    parent[path[-1]]=value;cases.append(c)
            for key in original:
                c=copy.deepcopy(original);del c[key];cases.append(c)
            c=copy.deepcopy(original);c['unexpected']=True;cases.append(c)
        c=copy.deepcopy(stream);c['response']={};cases.append(c)
        for i,case in enumerate(cases):
            with self.subTest(case=i):
                try:replay.validate_case(case);actual=True
                except ValueError:actual=False
                self.assertEqual(actual,validator.is_valid(case),repr(case))
        print(f'{len(cases)} case shapes compared with Draft 2020-12 oracle')

class BoundarySchemaParity(unittest.TestCase):
    def test_closed_v1_checker_matches_normative_boundary_schema(self):
        root=ROOT/'conformance/boundary'
        validator=Draft202012Validator(json.loads((root/'boundary.case.schema.json').read_text()))
        cases=[json.loads(p.read_text()) for p in sorted((root/'cases').rglob('*.json'))]
        self.assertTrue(cases,'the boundary suite has no cases')
        base={'format_version':1,'protocol_revision':'2026-07-28',
              'tool':{'name':'get_forecast','input_schema':{'type':'object'}},
              'proposal':{'arguments':'{}'},'description':'x',
              'source':{'kind':'synthetic','origin':'x','dated':'2026-09-15'},
              'expect':{'parser':{'status':'accepted'},'schema':'passed','admission':'allowed',
                        'dispatch':'sent','interaction':'completed','result':'available',
                        'outcome':'succeeded','reason':'x'}}
        cases.append(base)
        streamed=copy.deepcopy(base);del streamed['proposal']
        streamed['proposal']={'fragments':['{','}'],'terminal':True}
        cases.append(streamed)
        # The recorded reply to tools/call lives beside the proposal, never on it.
        responded=copy.deepcopy(base)
        responded['response']={'result_type':'input_required','structured_content':{'need':'x'},'is_error':False}
        responded['expect'].update(interaction='awaiting_input',result='unavailable',outcome='none')
        cases.append(responded)
        # A tool execution error is a `complete` result with `is_error: true`,
        # not a distinct resultType: a result IS available, and it failed.
        errored=copy.deepcopy(base)
        errored['response']={'result_type':'complete','is_error':True,'structured_content':{'content':[{'type':'text','text':'x'}]}}
        errored['expect'].update(interaction='error',result='available',outcome='failed')
        cases.append(errored)
        captured=copy.deepcopy(base)
        captured['source']={'kind':'capture','origin':'x','dated':'2026-09-15','redacted':True}
        cases.append(captured)
        rejected=copy.deepcopy(base)
        rejected['expect']['parser']={'status':'rejected','code':'duplicate_key'}
        cases.append(rejected)
        values=[None,False,True,-1,0,1,1.0,1.5,'','unknown','2026-09-15',[],{},['x'],{'unknown':'x'},
                'accepted','rejected','not_run','passed','failed','allowed','refused',
                'sent','not_sent','completed','awaiting_input','error','not_started',
                'available','unavailable','unsupported','synthetic','capture','complete',
                'input_required','duplicate_key','succeeded','none',{'result_type':'complete'}]
        shapes=[(base,[['format_version'],['protocol_revision'],['tool'],['tool','name'],
                       ['tool','input_schema'],['proposal'],['proposal','arguments'],
                       ['description'],['source'],['source','kind'],['source','origin'],
                       ['source','dated'],['expect'],['expect','parser'],
                       ['expect','parser','status'],['expect','schema'],['expect','admission'],
                       ['expect','dispatch'],['expect','interaction'],['expect','result'],
                       ['expect','outcome'],['expect','reason']]),
                (streamed,[['proposal','fragments'],['proposal','fragments',0],
                           ['proposal','terminal']]),
                (responded,[['response'],['response','result_type'],
                            ['response','structured_content'],['response','is_error']]),
                (errored,[['response','result_type'],['response','is_error']]),
                (captured,[['source','redacted']]),
                (rejected,[['expect','parser','code']])]
        for original,selected in shapes:
            for path in selected:
                for value in values:
                    c=copy.deepcopy(original);parent=c
                    for part in path[:-1]:parent=parent[part]
                    parent[path[-1]]=value;cases.append(c)
                c=copy.deepcopy(original);parent=c
                for part in path[:-1]:parent=parent[part]
                del parent[path[-1]];cases.append(c)
            c=copy.deepcopy(original);c['unexpected']=True;cases.append(c)
        # The two proposal forms are exclusive, and a capture alone declares redaction.
        c=copy.deepcopy(base);c['proposal']={'arguments':'{}','fragments':['{}'],'terminal':True};cases.append(c)
        c=copy.deepcopy(base);c['proposal']={};cases.append(c)
        c=copy.deepcopy(base);c['proposal']={'arguments':'{}','terminal':True};cases.append(c)
        # `result_type` belongs to the response, and only to the response.
        c=copy.deepcopy(base);c['proposal']['result_type']='input_required';cases.append(c)
        c=copy.deepcopy(base);c['response']={};cases.append(c)
        c=copy.deepcopy(base);c['response']={'result_type':'complete'};cases.append(c)
        # A synthetic `error` resultType conflated an unsuccessful result with
        # an absent one and is no longer a valid MCP resultType here.
        c=copy.deepcopy(base);c['response']={'result_type':'error','is_error':True};cases.append(c)
        c=copy.deepcopy(base);c['source']['redacted']=True;cases.append(c)
        c=copy.deepcopy(captured);del c['source']['redacted'];cases.append(c)
        c=copy.deepcopy(base);c['expect']['parser']['code']='duplicate_key';cases.append(c)
        c=copy.deepcopy(rejected);del c['expect']['parser']['code'];cases.append(c)
        # Only an available result can succeed or fail; `none` always pairs
        # with `unavailable`. `outcome` and `result` are two facts, not any two.
        c=copy.deepcopy(base);c['expect'].update(outcome='none',result='available');cases.append(c)
        c=copy.deepcopy(base);c['expect'].update(outcome='succeeded',result='unavailable');cases.append(c)
        c=copy.deepcopy(base);c['expect'].update(outcome='failed',result='unavailable');cases.append(c)
        c=copy.deepcopy(responded);c['expect'].update(outcome='succeeded',result='unavailable');cases.append(c)
        for i,case in enumerate(cases):
            with self.subTest(case=i):
                try:replay.validate_boundary_case(case);actual=True
                except ValueError:actual=False
                self.assertEqual(actual,validator.is_valid(case),repr(case))
        print(f'{len(cases)} boundary case shapes compared with Draft 2020-12 oracle')

if __name__=='__main__':unittest.main()
