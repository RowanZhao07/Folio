"""Run new manual conversations against real local models over HTTP.

Only sessions created here are deleted. Keyword checks are regression signals;
the saved answer/source records require factual review, not an accuracy claim.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request

from evaluate_dialogues import check_turn

ROOT=Path(__file__).resolve().parent.parent


def check_novel_turn(turn,result):
    expected=dict(turn)
    pairs=expected.pop('source_page_alternatives',None)
    if pairs:
        for field in ('sources','pages','page_groups'):expected.pop(field,None)
    checks=check_turn(expected,result)
    if 'figure_count' in turn:
        checks['relevant_figures']=sum(len(s.get('figures',[])) for s in result.get('sources',[]))==turn['figure_count']
    if pairs:
        allowed={(p['source'],p['page_no']) for p in pairs}
        actual={(p['source'],p['page_no']) for p in result.get('sources',[])}
        checks['source_page_pair']=bool(actual) and actual<=allowed
    return checks


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--url',default='http://127.0.0.1:7860')
    parser.add_argument('--dataset',type=Path,default=ROOT/'tests/novel_manual_cases_20261118.json')
    parser.add_argument('--models',nargs='+',default=['default','minimind2'])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--scenario',action='append')
    args=parser.parse_args()
    dataset=json.loads(args.dataset.read_text('utf8'))
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def request(path,method='GET',body=None):
        data=json.dumps(body,ensure_ascii=False).encode() if body is not None else None
        return opener.open(urllib.request.Request(args.url+path,data=data,method=method,
                           headers={'Content-Type':'application/json'}),timeout=180)
    health=json.load(request('/api/health'))
    if health['status']!='ready':raise RuntimeError('Folio is not ready')
    local_revision=hashlib.sha256(b''.join(str(p.relative_to(ROOT)).encode()+p.read_bytes() for p in sorted((ROOT/'src').glob('*.py')))).hexdigest()
    if health.get('code_sha256')!=local_revision:
        raise RuntimeError('Folio is running a different source revision. Relaunch the local service before this evaluation.')
    report={'dataset_sha256':hashlib.sha256(args.dataset.read_bytes()).hexdigest(),'dataset':str(args.dataset),
            'origin':dataset['origin'],'started':time.time(),'health':health,'local_code_sha256':local_revision,
            'server_code_sha256':health.get('code_sha256'),'models':args.models,'cases':[],
            'interpretation':'New diagnostic conversations; automatic checks do not establish blind accuracy.',
            'cleanup':{'created':[],'deleted':[],'errors':[]}}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    def save():
        # Readers/watchers may briefly hold the report on Windows. Publish a
        # complete JSON atomically and retry a bounded transient sharing error.
        pending=args.output.with_suffix(args.output.suffix+'.pending')
        payload=json.dumps(report,ensure_ascii=False,indent=2)
        for attempt in range(8):
            try:
                pending.write_text(payload,'utf8');os.replace(pending,args.output);return
            except OSError:
                if attempt==7:raise
                time.sleep(.05*(attempt+1))
    for model_id in args.models:
        for scenario in dataset['scenarios']:
            if args.scenario and scenario['id'] not in args.scenario:continue
            sid=json.load(request('/api/sessions','POST'))['id'];report['cleanup']['created'].append(sid);save()
            try:
                for number,turn in enumerate(scenario['turns'],1):
                    start=time.perf_counter();result=None;first_token=None
                    row={'model_id':model_id,'scenario':scenario['id'],'turn':number,'question':turn['q'],
                         'kind':turn.get('kind','manual'),'expected_review':turn['review'],'manual_review':'pending'}
                    try:
                        with request(f'/api/sessions/{sid}/chat','POST',{'question':turn['q'],'mode':'answer','model_id':model_id}) as stream:
                            for line in stream:
                                if not line.startswith(b'data: '):continue
                                event=json.loads(line[6:])
                                if event['event'] in ('token','replace') and first_token is None:first_token=round((time.perf_counter()-start)*1000,1)
                                if event['event']=='done':result=event['result']
                                if event['event']=='error':raise RuntimeError(event['message'])
                        if result is None:raise RuntimeError('Missing final SSE result')
                        if turn.get('kind')=='general':
                            checks={'answered':result.get('status')=='generated','nonempty':bool(result.get('answer')),
                                    'manual_context_preserved':bool(result.get('active_sources'))}
                        else:checks=check_novel_turn(turn,result)
                        checks['model_choice']=result.get('model_id')==model_id
                        saved=json.load(request(f'/api/sessions/{sid}'))
                        checks['persisted']=bool(saved['messages']) and saved['messages'][-1]['content']==result['answer']
                        row.update(checks=checks,passed=all(checks.values()),result=result,
                                   wall_ms=round((time.perf_counter()-start)*1000,1),first_answer_ms=first_token)
                    except Exception as exc:
                        row.update(passed=False,error=str(exc),checks={'request':False},wall_ms=round((time.perf_counter()-start)*1000,1))
                    report['cases'].append(row);save()
                    print(f"{model_id} {scenario['id']}:{number} {'PASS' if row['passed'] else 'FAIL'} {[k for k,v in row['checks'].items() if not v]}",flush=True)
            finally:
                try:
                    request(f'/api/sessions/{sid}','DELETE').close();report['cleanup']['deleted'].append(sid)
                except Exception as exc:report['cleanup']['errors'].append({'id':sid,'error':str(exc)})
                save()
    report.update(completed=time.time(),passed=sum(r['passed'] for r in report['cases']),total=len(report['cases']))
    report['by_model']={model:{'passed':sum(r['passed'] for r in report['cases'] if r['model_id']==model),
                               'total':sum(r['model_id']==model for r in report['cases'])} for model in args.models}
    save();print(json.dumps(report['by_model']),flush=True)
    return 0 if report['passed']==report['total'] else 1


if __name__=='__main__':raise SystemExit(main())
