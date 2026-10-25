"""Exercise real Qwen/SSE answers, operation-specific figures and saved sessions."""
import argparse
import json
from pathlib import Path
import re
import time
import urllib.request

ROOT = Path(__file__).resolve().parent.parent


def norm(text):
    return re.sub(r'\s+', '', text).lower()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', default='http://127.0.0.1:7860')
    parser.add_argument('--output', type=Path, default=ROOT / 'runtime' / 'figure-evaluation.json')
    args = parser.parse_args()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def request(path, method='GET', data=None):
        payload = json.dumps(data, ensure_ascii=False).encode() if data is not None else None
        return opener.open(urllib.request.Request(args.url + path, data=payload, method=method,
                           headers={'Content-Type': 'application/json'}), timeout=180)
    health = json.load(request('/api/health'))
    if health['status'] != 'ready' or health['model_state'] != 'ready':
        raise RuntimeError('Local model is not ready')
    rows = []
    for case in json.loads((ROOT / 'tests' / 'figure_cases.json').read_text('utf8')):
        sid = json.load(request('/api/sessions', 'POST'))['id']
        try:
            started = time.perf_counter()
            result = None
            with request(f'/api/sessions/{sid}/chat', 'POST', {'question': case['question']}) as stream:
                for line in stream:
                    if line.startswith(b'data: '):
                        event = json.loads(line[6:])
                        if event['event'] == 'done':
                            result = event['result']
            if result is None:
                raise RuntimeError('No final SSE result')
            figures = {f['id']: f for s in result['sources'] for f in s.get('figures', [])}
            captions = '\n'.join(f['caption'] for f in figures.values())
            images = []
            for figure in figures.values():
                with request(figure['url']) as response:
                    data = response.read()
                    images.append(response.headers.get_content_type() == 'image/png' and data.startswith(b'\x89PNG\r\n\x1a\n'))
            saved = json.load(request(f'/api/sessions/{sid}'))['messages'][-1]['result']
            saved_ids = {f['id'] for s in saved['sources'] for f in s.get('figures', [])}
            checks = {'answer_generated': result['status'] == 'generated',
                      'local_model': result['backend'] == 'local_model',
                      'figure_count': len(figures) == case['count'],
                      'expected_operations': all(norm(t) in norm(captions) for t in case['captions']),
                      'no_other_operations': all(norm(t) not in norm(captions) for t in case['forbidden']),
                      'source_page': bool(figures) and all(f['source'] == case['source'] and f['page_no'] == case['page'] for f in figures.values()),
                      'pngs': len(images) == len(figures) and all(images),
                      'session_persistence': saved_ids == set(figures)}
            row = {'id': case['id'], 'passed': all(checks.values()), 'checks': checks,
                   'elapsed_ms': round((time.perf_counter() - started) * 1000), 'result': result}
            rows.append(row)
            print(f"{case['id']}: {'PASS' if row['passed'] else 'FAIL'} {checks}", flush=True)
        finally:
            request(f'/api/sessions/{sid}', 'DELETE').close()
    report = {'health': health, 'passed': sum(r['passed'] for r in rows), 'total': len(rows), 'cases': rows,
              'scope': 'Operation-specific figures, source identity, rendering and persistence. This is not a general answer-accuracy score.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
    return 0 if report['passed'] == report['total'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
