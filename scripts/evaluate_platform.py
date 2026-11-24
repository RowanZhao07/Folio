"""Run the runtime fault checks and both local models against one Folio revision."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import urllib.request


ROOT = Path(__file__).resolve().parents[1]


def summarize(report):
    rows = report.get('cases') or report.get('scenarios') or report.get('rows') or []
    elapsed, backends, failed = [], Counter(), Counter()
    tokens = Counter()
    for row in rows:
        result = row.get('result', {})
        backends[result.get('backend', 'unknown')] += 1
        for key in ('input_tokens', 'output_tokens'):
            count = result.get('metrics', {}).get(key)
            if isinstance(count, int):
                tokens[key] += count
        latency = row.get('wall_ms', row.get('elapsed_ms'))
        if latency is None and 'seconds' in row:
            latency = row['seconds'] * 1000
        if latency is not None:
            elapsed.append(latency)
        if row.get('passed', row.get('verdict') == 'pass') is not True:
            failed.update([name for name, ok in row.get('checks', {}).items() if not ok] or ['review'])
    elapsed.sort()
    return {'passed': report.get('passed', report.get('structural_passed', 0)), 'total': len(rows),
            'backends': dict(backends), 'tokens_reported': dict(tokens), 'failed_checks': dict(failed),
            'wall_p50_ms': round(statistics.median(elapsed), 1) if elapsed else None,
            'wall_p95_ms': round(elapsed[math.ceil(len(elapsed)*.95)-1], 1) if elapsed else None}


def main():
    port_file = ROOT / 'runtime' / 'server.port'
    port = port_file.read_text('ascii').strip() if port_file.exists() else '7860'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default=f'http://127.0.0.1:{port}')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(args.url.rstrip('/')+'/api/health', timeout=5) as response:
        health = json.load(response)
    revision = hashlib.sha256(b''.join(str(p.relative_to(ROOT)).encode()+p.read_bytes()
                              for p in sorted((ROOT/'src').glob('*.py')))).hexdigest()
    if health.get('status') != 'ready' or health.get('code_sha256') != revision:
        parser.error('Start the current local Folio version before running acceptance.')
    if out.exists() and any(out.iterdir()):
        parser.error('Choose an empty output directory to preserve previous evaluations.')
    out.mkdir(parents=True, exist_ok=True)
    summary = {'version': health['version'], 'code_sha256': revision, 'service': args.url,
               'fault_tests_passed': False, 'suites': {}}
    def save():
        (out/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), 'utf8')
    tests = subprocess.run([sys.executable,'-X','utf8','-m','pytest','-q','tests/test_run_platform.py',
                            '--junitxml',str(out/'runtime-tests.xml')], cwd=ROOT)
    summary['fault_tests_passed'] = tests.returncode == 0
    save()
    suites = [
        ('acceptance','evaluate_iteration.py',[]),
        ('new-turns','evaluate_novel_manuals.py',['--dataset','tests/runtime_manual_cases.json']),
        ('manuals','evaluate_novel_manuals.py',[]),
        ('chat','evaluate_general_chat.py',[]),
        ('figures','evaluate_figure_delivery.py',[]),
        ('course40','evaluate_dialogues.py',['--dataset','tests/course_acceptance.json']),
    ]
    for name, script, extra in suites:
        path = out / (name+'.json')
        flags = ['--output', str(path)]
        if name == 'figures':
            flags = ['--output-dir', str(out/'figures'), '--prefix', 'release']
            path = out/'figures'/'release-review.json'
        code = subprocess.run([sys.executable, '-X', 'utf8', str(ROOT/'scripts'/script),
                               '--url', args.url, *extra, *flags], cwd=ROOT).returncode
        report = json.loads(path.read_text('utf8')) if path.exists() else {}
        item = summarize(report)
        recorded = report.get('health', report.get('health_before', {}))
        item['ok'] = (code == 0 and item['total'] > 0 and item['passed'] == item['total']
                      and recorded.get('code_sha256') == revision)
        item['exit_code'] = code
        summary['suites'][name] = item
        save()
    return int(not (summary['fault_tests_passed'] and all(s['ok'] for s in summary['suites'].values())))


if __name__ == '__main__':
    raise SystemExit(main())
