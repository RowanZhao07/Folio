"""Run the user's exact 20 scenarios (24 turns), preserving raw evidence for review."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import statistics
import time
import urllib.request

ROOT = Path(__file__).resolve().parent.parent


def norm(value):
    return re.sub(r'[^a-z0-9\u4e00-\u9fff]', '', value.lower())


def contains(text, groups):
    return all(any(norm(t) in norm(text) for t in (g if isinstance(g, list) else [g])) for g in groups)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--url', default='http://127.0.0.1:7860')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def request(path, method='GET', data=None):
        body = None if data is None else json.dumps(data, ensure_ascii=False).encode()
        return opener.open(urllib.request.Request(args.url + path, data=body, method=method,
                          headers={'Content-Type':'application/json'}), timeout=180)
    def get(path):
        with request(path) as response:
            return json.load(response)
    health = get('/api/health')
    if health['status'] != 'ready' or health['model_state'] != 'ready':
        raise RuntimeError('Local Qwen is not ready')
    dataset_path = ROOT / 'tests' / 'twenty_cases.json'
    dataset = json.loads(dataset_path.read_text('utf8'))
    manuals = {m['id']:m for m in get('/api/manuals')}
    rows, pdf_checks, page_checks, cleanup = [], {}, {}, []
    report = {'origin':dataset['origin'], 'health':health, 'started_unix':time.time(),
              'dataset_sha256':hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
              'rows':rows, 'cleanup':cleanup}
    def save():
        (args.output / 'raw-results.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
    def page_ok(mid, page):
        key = (mid, page)
        if key not in page_checks:
            with request(f'/api/manuals/{mid}/pages/{page}') as response:
                data = response.read()
                page_checks[key] = response.headers.get_content_type() == 'image/png' and data.startswith(b'\x89PNG\r\n\x1a\n')
        return page_checks[key]
    def pdf_ok(mid):
        if mid not in pdf_checks:
            with request(f'/api/manuals/{mid}/pdf') as response:
                data = response.read()
                pdf_checks[mid] = response.headers.get_content_type() == 'application/pdf' and hashlib.sha256(data).digest() == hashlib.sha256((ROOT/'data'/'manuals'/manuals[mid]['name']).read_bytes()).digest()
        return pdf_checks[mid]
    for scenario in dataset['scenarios']:
        sid = get_session = None
        try:
            with request('/api/sessions', 'POST') as response:
                sid = json.load(response)['id']
            for turn_no, turn in enumerate(scenario['turns'], 1):
                started = time.perf_counter()
                row = {'group':scenario['id'], 'name':scenario['name'], 'turn':turn_no, 'question':turn['q'], 'expected':turn}
                try:
                    first_answer, result = None, None
                    with request(f'/api/sessions/{sid}/chat', 'POST', {'question':turn['q'], 'mode':'answer'}) as stream:
                        for line in stream:
                            if not line.startswith(b'data: '):
                                continue
                            event = json.loads(line[6:])
                            if event['event'] in ('token','replace') and event.get('text') and first_answer is None:
                                first_answer = round((time.perf_counter()-started)*1000, 1)
                            if event['event'] == 'done':
                                result = event['result']
                            if event['event'] == 'error':
                                raise RuntimeError(event['message'])
                    if result is None:
                        raise RuntimeError('Missing final SSE result')
                    answer, sources = result['answer'], result.get('sources', [])
                    figures = {f['id']:f for s in sources for f in s.get('figures', [])}
                    checks = {'status':result['status'] == turn.get('status','generated'),
                              'required_facts':contains(answer, turn['facts']),
                              'no_unrelated_operations':all(norm(t) not in norm(answer) for t in turn.get('forbidden', [])),
                              'step_order':all(0 <= norm(answer).find(norm(a)) < norm(answer).find(norm(b)) for a,b in turn.get('ordered', []))}
                    if 'source' in turn:
                        checks['local_qwen'] = result.get('backend') == 'local_model'
                        checks['product_scope'] = bool(sources) and all(s['source'] == turn['source'] for s in sources)
                        checks['expected_page'] = turn['page'] in {s['page_no'] for s in sources}
                    else:
                        checks['no_invented_evidence'] = not sources and not figures
                    refs = [int(n) for n in re.findall(r'\[(\d+)\]', answer)]
                    checks['citation_ids'] = (bool(refs) and all(any(s['citation'] == n for s in sources) for n in refs)) if result['status'] == 'generated' else not refs
                    checks['original_pages'] = all(page_ok(s['manual_id'], s['page_no']) for s in sources)
                    checks['original_pdf_identity'] = all(pdf_ok(s['manual_id']) for s in sources)
                    rendered = []
                    for f in figures.values():
                        with request(f['url']) as response:
                            data = response.read()
                            rendered.append(response.headers.get_content_type() == 'image/png' and data.startswith(b'\x89PNG\r\n\x1a\n'))
                            image_dir = args.output / 'figures'
                            image_dir.mkdir(exist_ok=True)
                            (image_dir / (f['id']+'.png')).write_bytes(data)
                    checks['figure_images'] = all(rendered)
                    if 'figures' in turn:
                        expected = turn['figures']
                        captions = '\n'.join(f['caption'] for f in figures.values())
                        checks['expected_figures'] = len(figures) == expected['count'] and contains(captions, expected['captions'])
                        checks['no_wrong_figures'] = all(norm(t) not in norm(captions) for t in expected['forbidden'])
                        checks['figure_source_page'] = all(f['source'] == turn['source'] and f['page_no'] == turn['page'] for f in figures.values())
                    saved = get(f'/api/sessions/{sid}')
                    saved_result = saved['messages'][-1]['result']
                    checks['saved_history'] = len(saved['messages']) == turn_no*2 and saved_result['answer'] == answer and saved_result['sources'] == sources
                    row.update(result=result, checks=checks, automatic_pass=all(checks.values()), first_answer_ms=first_answer,
                               answer_ms=result.get('metrics',{}).get('total_ms'), wall_ms=round((time.perf_counter()-started)*1000,1),
                               figure_count=len(figures))
                except Exception as exc:
                    row.update(automatic_pass=False, error=str(exc), checks={'request':False})
                rows.append(row)
                save()
                print(f"{scenario['id']:02d}.{turn_no} {'PASS' if row['automatic_pass'] else 'FAIL'} "+str([k for k,v in row['checks'].items() if not v]), flush=True)
        finally:
            if sid:
                try:
                    with request(f'/api/sessions/{sid}', 'DELETE'):
                        pass
                    cleanup.append({'group':scenario['id'], 'deleted':True})
                except Exception as exc:
                    cleanup.append({'group':scenario['id'], 'deleted':False, 'error':str(exc)})
                save()
    generated = [r for r in rows if r.get('result',{}).get('status') == 'generated']
    report.update(completed_unix=time.time(), total_turns=len(rows), total_groups=len(dataset['scenarios']),
                  automatic_pass_turns=sum(r['automatic_pass'] for r in rows),
                  automatic_pass_groups=sum(all(r['automatic_pass'] for r in rows if r['group'] == s['id']) for s in dataset['scenarios']),
                  model_answers=sum(r['result'].get('backend') == 'local_model' for r in rows if r.get('result')),
                  evidence_fallbacks=sum(r['result'].get('backend') == 'evidence' for r in rows if r.get('result')),
                  median_answer_ms=statistics.median([r['answer_ms'] for r in generated]),
                  max_answer_ms=max(r['answer_ms'] for r in generated))
    save()
    review = []
    for row in rows:
        result = row.get('result', {})
        review.extend([f"\n## {row['group']}.{row['turn']} {row['name']}", row['question'],
                       'Checks: '+str(row['checks']), 'Sources: '+str([(s['source'],s['page_no']) for s in result.get('sources',[])]),
                       result.get('answer',row.get('error','')),
                       'Figures: '+str([(f['caption'],f['page_no']) for s in result.get('sources',[]) for f in s.get('figures',[])])])
    (args.output / 'answers-for-review.md').write_text('\n\n'.join(review), encoding='utf8')
    print(json.dumps({k:v for k,v in report.items() if k not in {'rows','cleanup','health'}},ensure_ascii=True))


if __name__ == '__main__':
    main()
