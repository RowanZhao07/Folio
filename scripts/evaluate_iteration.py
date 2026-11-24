"""Repeat the v0.7 HTTP acceptance cases against a running local Folio instance.

These disclosed cases are regressions, not an independent accuracy benchmark.
Only sessions created by this script are removed after the run.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path


QUESTIONS = [
    ('literal', 'Osmo Action 5 Pro在使用的时候 使用外接麦克风时 降风噪功能是否还会生效？', ['外接麦克风', '不再生效'], 'generated'),
    ('continuous', 'Osmo Action 5 Pro外接麦克风时降风噪是不是仍然有效？', ['外接麦克风', '不再生效'], 'generated'),
    ('synonym', 'Osmo Action 5 Pro外置麦克风时降风噪还有用吗？', ['外接麦克风', '不再生效'], 'generated'),
    ('negation', 'Osmo Action 5 Pro外接麦克风时降风噪不是不生效吗？', ['外接麦克风', '不再生效'], 'generated'),
    ('activate', 'Osmo Action 5 Pro如何激活？', ['长按', 'Wi-Fi', '蓝牙', '激活'], 'generated'),
    ('connection_fault', 'Osmo Action 5 Pro激活时连接失败怎么办？', ['Wi-Fi', '蓝牙', '重置连接'], 'generated'),
    ('unsupported', 'Osmo Action 5 Pro可以通过量子纠缠瞬间传送吗？', [], 'no_answer'),
    ('ambiguous', '怎样连接手机？', [], 'clarification'),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:7860')
    parser.add_argument('--output', type=Path, default=Path('runtime/iteration-20261118.json'))
    args = parser.parse_args()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(path, body=None, method=None):
        payload = json.dumps(body, ensure_ascii=False).encode('utf8') if body is not None else None
        req = urllib.request.Request(args.url + path, data=payload, method=method,
                                     headers={'Content-Type': 'application/json'})
        return opener.open(req, timeout=180)

    health = json.load(request('/api/health'))
    if health['status'] != 'ready':
        raise RuntimeError('Wait until the local service is ready before evaluating.')
    models = json.load(request('/api/models'))
    rows = []
    for model_id, cases in [('default', QUESTIONS), ('minimind2', [QUESTIONS[0], QUESTIONS[4]])]:
        for case_id, question, expected, status in cases:
            sid = json.load(request('/api/sessions', {}))['id']
            try:
                started = time.perf_counter()
                with request(f'/api/sessions/{sid}/chat', {'question': question, 'model_id': model_id}) as response:
                    events = [json.loads(line[6:]) for line in response.read().decode('utf8').splitlines()
                              if line.startswith('data: ')]
                result = events[-1].get('result', {})
                saved = json.load(request(f'/api/sessions/{sid}'))['messages'][-1]['result']
                checks = {
                    'status': result.get('status') == status,
                    'expected_text': all(word in result.get('answer', '') for word in expected),
                    'selected_model_persisted': saved.get('model_id') == model_id,
                    'trace_persisted': saved.get('trace') == result.get('trace'),
                }
                if case_id in {'literal', 'continuous', 'synonym', 'negation'}:
                    checks.update(cited_page_21=any(s['page_no'] == 21 for s in result.get('sources', [])),
                                  concise=len(result.get('answer', '')) <= 50,
                                  no_unrelated_settings='声道' not in result.get('answer', ''),
                                  no_decorative_figure=not any(s.get('figures') for s in result.get('sources', [])))
                if case_id == 'activate':
                    checks['no_unrequested_reset'] = '重置连接' not in result.get('answer', '')
                if status != 'generated':
                    checks['no_unsupported_sources'] = not result.get('sources')
                rows.append({'case': case_id, 'question': question, 'model_id': model_id,
                             'seconds': round(time.perf_counter() - started, 2), 'checks': checks,
                             'passed': all(checks.values()), 'result': result})
                print(json.dumps({'case': case_id, 'model': model_id, 'passed': rows[-1]['passed'],
                                  'seconds': rows[-1]['seconds'], 'backend': result.get('backend'),
                                  'answer': result.get('answer')}, ensure_ascii=False), flush=True)
            finally:
                request(f'/api/sessions/{sid}', method='DELETE').close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({'health': health, 'models': models, 'cases': rows,
                                      'passed': sum(row['passed'] for row in rows), 'total': len(rows)},
                                     ensure_ascii=False, indent=2), encoding='utf8')
    return 0 if all(row['passed'] for row in rows) else 1


if __name__ == '__main__':
    raise SystemExit(main())
