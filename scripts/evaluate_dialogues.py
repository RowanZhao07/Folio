"""Real manual-backed dialogue evaluation; no external judge or synthetic success.

The scenarios are authored from local manuals, not production user traffic.
Checks measure source scope, required facts, order, negative facts and verbosity.
They do not prove general semantic correctness. Each scenario has its own session.
"""
import argparse
import hashlib
import json
import math
import re
import statistics
import time
import urllib.request
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent

def norm(s):
    return re.sub(r'\s+','',s).lower()

def groups_present(text,groups):
    return all(any(norm(term) in norm(text) for term in (g if isinstance(g,list) else [g])) for g in groups)

def check_turn(turn,result):
    answer=result.get('answer','');sources=result.get('sources',[])
    checks={'status':result.get('status') in turn.get('statuses',['generated'])}
    if turn.get('sources'):
        checks['product_scope']=bool(sources) and all(s['source'] in turn['sources'] for s in sources)
    if turn.get('pages'):
        checks['evidence_pages']=all(p in {s['page_no'] for s in sources} for p in turn['pages'])
    if turn.get('page_groups'):
        checks['evidence_pages']=all(set(group)&{s['page_no'] for s in sources} for group in turn['page_groups'])
    checks['required_facts']=groups_present(answer,turn.get('facts',[]))
    checks['no_contradictions']=all(norm(t) not in norm(answer) for t in turn.get('forbidden',[]))
    checks['step_order']=all(0<=norm(answer).find(norm(a))<norm(answer).find(norm(b)) for a,b in turn.get('ordered',[]))
    checks['focused_answer']=len(answer)<=turn.get('max_chars',1600)
    if result.get('status')=='generated':
        refs=[int(n) for n in re.findall(r'\[(\d+)\]',answer)]
        checks['valid_citations']=bool(refs) and all(1<=n<=len(sources) for n in refs)
    return checks

def percentile(values,p):
    return sorted(values)[max(0,math.ceil(len(values)*p)-1)] if values else None

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--url',default='http://127.0.0.1:7860')
    parser.add_argument('--split',choices=['dev','regression','holdout','all'],default='all')
    parser.add_argument('--dataset',type=Path,default=ROOT/'tests/regression_cases.json')
    parser.add_argument('--mode',choices=['answer','evidence'],default='answer')
    parser.add_argument('--scenario',action='append')
    parser.add_argument('--output',type=Path,default=ROOT/'runtime/dialogue-evaluation.json')
    args=parser.parse_args()
    dataset_path=args.dataset;dataset=json.loads(dataset_path.read_text(encoding='utf8'))
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def request(path,method='GET',data=None):
        body=json.dumps(data,ensure_ascii=False).encode() if data is not None else None
        return opener.open(urllib.request.Request(args.url+path,data=body,method=method,headers={'Content-Type':'application/json'}),timeout=180)
    health=json.load(request('/api/health'))
    if health['status']!='ready':raise RuntimeError('Folio is not ready')
    revision=hashlib.sha256(b''.join(str(p.relative_to(ROOT)).encode()+p.read_bytes() for p in sorted((ROOT/'src').glob('*.py')))).hexdigest()
    if health.get('code_sha256') and health['code_sha256']!=revision:
        raise RuntimeError('Running Folio revision differs from local code; restart Folio before evaluating')
    manuals={m['name']:m['id'] for m in json.load(request('/api/manuals'))}
    rows=[];started=time.time()
    report={'dataset_sha256':hashlib.sha256(dataset_path.read_bytes()).hexdigest(),'split':args.split,'mode':args.mode,
            'started':started,'health':health,'origin':dataset['origin'],'cases':rows,
            'code_sha256':revision,'server_code_sha256':health.get('code_sha256')}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    def save():args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    for scenario in dataset['scenarios']:
        if args.split!='all' and scenario['split']!=args.split:continue
        if args.scenario and scenario['id'] not in args.scenario:continue
        sid=json.load(request('/api/sessions','POST'))['id']
        try:
            for n,turn in enumerate(scenario['turns']):
                t0=time.perf_counter();first=None;first_answer=None;result=None;draft=''
                try:
                    body={'question':turn['q'],'mode':args.mode}
                    if turn.get('selected'):body['source_id']=manuals[turn['selected']]
                    with request(f'/api/sessions/{sid}/chat','POST',body) as stream:
                        for line in stream:
                            if not line.startswith(b'data: '):continue
                            e=json.loads(line[6:]);elapsed=round((time.perf_counter()-t0)*1000,1)
                            if first is None:first=elapsed
                            if e['event']=='token':
                                if first_answer is None:first_answer=elapsed
                                draft+=e['text']
                            if e['event']=='done':result=e['result']
                            if e['event']=='error':raise RuntimeError(e['message'])
                    if result is None:raise RuntimeError('Missing final result')
                    checks=check_turn(turn,result)
                    persisted=json.load(request(f'/api/sessions/{sid}'))
                    checks['persisted']=len(persisted['messages'])==(n+1)*2 and persisted['messages'][-1]['content']==result['answer']
                    row={'scenario':scenario['id'],'turn':n+1,'split':scenario['split'],'category':scenario['category'],
                         'question':turn['q'],'checks':checks,'passed':all(checks.values()),'first_event_ms':first,
                         'first_answer_ms':first_answer,'wall_ms':round((time.perf_counter()-t0)*1000,1),'draft':draft,'result':result}
                except Exception as exc:
                    row={'scenario':scenario['id'],'turn':n+1,'question':turn['q'],'passed':False,'error':str(exc),'checks':{'request':False}}
                rows.append(row);save()
                print(f"{scenario['id']}:{n+1} {'PASS' if row['passed'] else 'FAIL'} "+str([k for k,v in row['checks'].items() if not v])+f" {row.get('wall_ms',0)}ms",flush=True)
        finally:request(f'/api/sessions/{sid}','DELETE').close()
    answered=[r for r in rows if r.get('result',{}).get('status')=='generated']
    times=[r['wall_ms'] for r in answered];firsts=[r['first_answer_ms'] for r in answered if r['first_answer_ms'] is not None]
    report.update(passed=sum(r['passed'] for r in rows),total=len(rows),completed=time.time(),
                  model_answers=sum(r.get('result',{}).get('backend')=='local_model' for r in rows),
                  evidence_answers=sum(r.get('result',{}).get('backend')=='evidence' for r in rows),
                  answer_p50_ms=statistics.median(times) if times else None,answer_p95_ms=percentile(times,.95),
                  first_answer_p50_ms=statistics.median(firsts) if firsts else None,first_answer_p95_ms=percentile(firsts,.95),
                  by_category={cat:{'passed':sum(r['passed'] for r in rows if r.get('category')==cat),'total':sum(r.get('category')==cat for r in rows)} for cat in sorted({r.get('category','error') for r in rows})})
    save();print(json.dumps({k:v for k,v in report.items() if k not in ['cases','health']},ensure_ascii=False),flush=True)
    return 0 if report['passed']==report['total'] else 1

if __name__=='__main__':raise SystemExit(main())
