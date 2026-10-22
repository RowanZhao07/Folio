"""Run the checked-in manual cases against a running Folio instance.

This is a deterministic regression set, not a claim of universal factual correctness.
Each temporary evaluation conversation is removed after the result is recorded.
"""
import argparse
import json
import statistics
import time
from pathlib import Path
import urllib.request

ROOT=Path(__file__).resolve().parent.parent


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--url',default='http://127.0.0.1:7860')
    parser.add_argument('--generate',action='store_true',help='Include actual local-model generation')
    parser.add_argument('--case',action='append',dest='case_ids',help='Run only this case id; repeat for several cases')
    parser.add_argument('--output',type=Path,default=ROOT/'runtime'/'evaluation.json')
    args=parser.parse_args()
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def request(path,method='GET',data=None):
        body=json.dumps(data,ensure_ascii=False).encode() if data is not None else None
        return opener.open(urllib.request.Request(args.url+path,data=body,method=method,headers={'Content-Type':'application/json'}),timeout=180)
    health=json.load(request('/api/health'))
    if health['status']!='ready':raise RuntimeError('Folio is not ready')
    rows=[]
    for case in json.loads((ROOT/'tests/eval_cases.json').read_text(encoding='utf-8')):
        if args.case_ids and case['id'] not in args.case_ids:continue
        sid=json.load(request('/api/sessions','POST'))['id']
        try:
            started=time.perf_counter();first_event=None;first_token=None;result=None;draft=''
            with request(f'/api/sessions/{sid}/chat','POST',{'question':case['question'],'mode':'answer' if args.generate else 'evidence'}) as stream:
                for line in stream:
                    if not line.startswith(b'data: '):continue
                    event=json.loads(line[6:]);elapsed=round((time.perf_counter()-started)*1000,1)
                    if first_event is None:first_event=elapsed
                    if event['event']=='token' and first_token is None:first_token=elapsed
                    if event['event']=='token':draft+=event['text']
                    if event['event']=='done':result=event['result']
                    if event['event']=='error':raise RuntimeError(event['message'])
            if result is None:raise RuntimeError('Stream ended without a final result')
            checks={'status':result['status']==case.get('status','generated')}
            if 'source' in case:
                sources=result['sources'];combined='\n'.join(s['text'] for s in sources)
                checks.update(source=bool(sources) and all(s['source']==case['source'] for s in sources),
                              page=any(s['page_no']==case['page'] for s in sources),
                              evidence_terms=all(t in combined for t in case.get('evidence_terms',[])))
                if args.generate:
                    guarded=result['backend']=='evidence' and any('一致性检查' in w for w in result.get('warnings',[]))
                    checks['model_or_guarded_fallback']=result['backend']=='local_model' or (guarded and result['metrics']['generation_ms']>0)
                    checks['answer_terms']=all(t in result['answer'] for t in case.get('answer_terms',[]))
                    checks['no_forbidden_terms']=all(t not in result['answer'] for t in case.get('forbidden_answer_terms',[]))
            row={'id':case['id'],'question':case['question'],'passed':all(checks.values()),'checks':checks,
                 'first_event_ms':first_event,'first_token_ms':first_token,'model_draft':draft if args.generate else None,'result':result}
            rows.append(row)
            print(f"{case['id']}: {'PASS' if row['passed'] else 'FAIL'} {checks} {result.get('metrics',{})}",flush=True)
        finally:
            request(f'/api/sessions/{sid}','DELETE').close()
    times=[r['result']['metrics']['total_ms'] for r in rows if r['result']['status']=='generated']
    report={'mode':'generation' if args.generate else 'retrieval','health':health,'passed':sum(r['passed'] for r in rows),
            'total':len(rows),'median_answer_ms':statistics.median(times) if times else None,
            'model_answers':sum(r['result']['backend']=='local_model' for r in rows),
            'guarded_fallbacks':sum(any('一致性检查' in w for w in r['result'].get('warnings',[])) for r in rows),
            'limitation':'Small fixed regression set; term checks do not establish full semantic faithfulness. Original pages require human review.',
            'cases':rows}
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return 0 if report['passed']==report['total'] else 1


if __name__=='__main__':raise SystemExit(main())
