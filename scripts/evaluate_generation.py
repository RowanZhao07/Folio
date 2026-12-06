"""Real local-model generation acceptance; creates and deletes only its own chats."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import time
import urllib.request

ROOT=Path(__file__).resolve().parent.parent


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset',type=Path,default=ROOT/'tests/generation_cases.json')
    parser.add_argument('--output',type=Path,default=ROOT/'runtime/generation-evaluation.json')
    parser.add_argument('--url',default='http://127.0.0.1:7860')
    args=parser.parse_args()
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def request(path,data=None,method=None):
        return opener.open(urllib.request.Request(args.url+path,
            data=None if data is None else json.dumps(data,ensure_ascii=False).encode(),method=method,
            headers={'Content-Type':'application/json'}),timeout=240)
    with request('/api/health') as response:health=json.load(response)
    revision=hashlib.sha256(b''.join(str(p.relative_to(ROOT)).encode()+p.read_bytes() for p in sorted((ROOT/'src').glob('*.py')))).hexdigest()
    if health['status']!='ready' or health['code_sha256']!=revision:raise RuntimeError('Restart Folio with the current code before evaluating')
    dataset=json.loads(args.dataset.read_text('utf8'));rows=[]
    report={'health':health,'dataset_sha256':hashlib.sha256(args.dataset.read_bytes()).hexdigest(),'cases':rows}
    def save():
        report.update(passed=sum(r['passed'] for r in rows),total=len(rows),
            model_answers=sum(r['result'].get('backend')=='local_model' for r in rows),
            evidence_fallbacks=sum(r['mode']=='answer' and r['result'].get('backend')=='evidence' for r in rows))
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    compact=lambda s:re.sub(r'\s+','',s).lower()
    for case in dataset['cases']:
        for mode in (['answer','evidence'] if case.get('compare_evidence') else ['answer']):
            with request('/api/sessions',{}) as response:sid=json.load(response)['id']
            start=time.perf_counter()
            try:
                with request('/api/sessions/'+sid+'/chat',{'question':case['question'],'mode':mode,'model_id':'default'}) as response:
                    events=[json.loads(line[6:]) for line in response if line.startswith(b'data: ')]
                result=next(e['result'] for e in reversed(events) if 'result' in e)
                answer=compact(result['answer']);figures=[f for s in result.get('sources',[]) for f in s.get('figures',[])]
                checks={'generated':result['status']=='generated','facts':all(any(compact(v) in answer for v in group) for group in case['facts']),
                        'citations':bool(re.search(r'\[\d+\]',result['answer'])),'no_internal_ids':'[E' not in result['answer'],
                        'no_prompt_labels':not any(t in result['answer'] for t in ('必须保留其事实','可合并改述','证据编号','资料所属产品')),
                        'no_filename_prose':'.pdf' not in result['answer'].lower()}
                checks['no_known_inventions']=not any(compact(v) in answer for v in case.get('forbidden',[]))
                if mode=='evidence':checks['evidence_mode']=result['backend']=='evidence'
                if mode=='answer' and case.get('require_model'):checks['model_composition']=result['backend']=='local_model'
                if case.get('partial'):checks['explicit_partial']=result.get('task_coverage',{}).get('complete') is False
                if case.get('figure'):checks['picture']=bool(figures)
                if case.get('merged_controls'):checks['merged_picture']=len(figures)==1 and figures[0].get('component_count',0)>=3
                if mode=='answer' and result.get('backend')=='local_model':
                    checks['verified_prose']=result.get('answer_style')=='grounded_paraphrase' and result.get('grounding_check',{}).get('accepted') is True
                row={'id':case['id'],'question':case['question'],'mode':mode,'checks':checks,'passed':all(checks.values()),
                     'wall_ms':round((time.perf_counter()-start)*1000),'result':result}
                rows.append(row);save()
                print(json.dumps({'id':case['id'],'mode':mode,'passed':row['passed'],'failed':[k for k,v in checks.items() if not v],
                                  'backend':result.get('backend'),'answer':result['answer']},ensure_ascii=False),flush=True)
            finally:
                with request('/api/sessions/'+sid,method='DELETE'):pass
    print(json.dumps({k:v for k,v in report.items() if k not in {'cases','health'}},ensure_ascii=False))


if __name__=='__main__':main()
