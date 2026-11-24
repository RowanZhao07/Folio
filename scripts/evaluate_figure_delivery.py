"""Rerun four visually reviewed figure questions with both local models over HTTP.

Byte-identical PNGs + unchanged source PDF hashes inherit the referenced review;
changed answers or figures are flagged for fresh review, never auto-approved.
Use a new output prefix for every run; existing evidence is never overwritten.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
REFERENCE_DIR = ROOT / 'docs/evaluations/20261118/novel-figures'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def safe_name(value):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', value):
        raise argparse.ArgumentTypeError('Use 1-64 ASCII letters, digits, hyphens or underscores, starting with a letter/digit')
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:7860', help='Running Folio server')
    parser.add_argument('--output-dir', type=Path, required=True, help='Directory for new JSON and PNG records')
    parser.add_argument('--prefix', type=safe_name, default=time.strftime('figures-%Y%m%d-%H%M%S'),
                        help='New filename prefix; existing files with this prefix cause an error')
    parser.add_argument('--reference-dir', type=Path, default=REFERENCE_DIR,
                        help='Directory containing cases.json, reference_review.json and final_review.json')
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    out, reference = args.output_dir.resolve(), args.reference_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob(f'{args.prefix}-*')):
        parser.error(f'Existing records use prefix {args.prefix!r}; choose a new prefix or output directory')
    target = out / f'{args.prefix}-review.json'
    # Exclusive reservation also prevents two simultaneous invocations from
    # sharing a prefix. Failed runs remain a record, so retries need a new name.
    try:
        with target.open('x', encoding='utf-8') as handle:
            json.dump({'status': 'starting', 'started': time.time(), 'prefix': args.prefix}, handle)
    except FileExistsError:
        parser.error('Another invocation reserved this prefix; choose a new prefix')
    cases = json.loads((reference / 'cases.json').read_text('utf-8'))
    for case in cases:
        safe_name(case['id'])
    prior = json.loads((reference / 'final_review.json').read_text('utf-8'))
    previous = {(row['requested_model'], row['case_id']): row for row in prior['rows']}
    references = {row['id']: row for row in json.loads((reference / 'reference_review.json').read_text('utf-8'))['cases']}
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(path, method='GET', body=None):
        if not path.startswith('/') or path.startswith('//'):
            raise ValueError('Only relative URLs from the local service are allowed')
        data = json.dumps(body, ensure_ascii=False).encode() if body is not None else None
        return opener.open(urllib.request.Request(args.url.rstrip('/') + path, data=data, method=method,
                           headers={'Content-Type': 'application/json'}), timeout=180)

    def save(path, value):
        pending = path.with_suffix(path.suffix + '.pending')
        payload = json.dumps(value, ensure_ascii=False, indent=2)
        for attempt in range(8):
            try:
                pending.write_text(payload, 'utf-8')
                os.replace(pending, path)
                return
            except OSError:
                if attempt == 7:
                    raise
                time.sleep(.05 * (attempt + 1))

    health = json.load(request('/api/health'))
    local_sha = hashlib.sha256(b''.join(str(p.relative_to(ROOT)).encode() + p.read_bytes()
                                      for p in sorted((ROOT / 'src').glob('*.py')))).hexdigest()
    if health['status'] != 'ready' or health.get('code_sha256') != local_sha:
        save(target, {'status': 'failed_before_inference', 'health_before': health,
                      'local_code_sha256': local_sha, 'prefix': args.prefix,
                      'error': 'Service not ready or code fingerprint differs from current source',
                      'model_requests': 0})
        raise RuntimeError('Service not ready or code fingerprint differs from current source')
    report = {'started': time.time(), 'health_before': health, 'local_code_sha256': local_sha,
              'server_code_sha256': health['code_sha256'],
              'prior_visual_review': os.path.relpath(reference / 'final_review.json', out),
              'prior_visual_review_sha256': digest(reference / 'final_review.json'),
              'question_set': os.path.relpath(reference / 'cases.json', out),
              'question_set_sha256': digest(reference / 'cases.json'), 'rows': [],
              'prefix': args.prefix, 'url': args.url,
              'cleanup': {'created': [], 'deleted': [], 'errors': []},
              'interpretation': 'Four already-developed figure questions, rerun with two local models; not blind accuracy.',
              'review_policy': 'Only identical answer, source, PDF bytes and actual HTTP PNG bytes inherit prior human review.'}
    save(target, report)
    for model in ['default', 'minimind2']:
        for case in cases:
            case_id = case['id']
            old, ref = previous[(model, case_id)], references[case_id]
            sid = json.load(request('/api/sessions', 'POST'))['id']
            report['cleanup']['created'].append(sid)
            save(target, report)
            try:
                start, result = time.perf_counter(), None
                with request(f'/api/sessions/{sid}/chat', 'POST',
                             {'question': case['question'], 'mode': 'answer', 'model_id': model}) as stream:
                    for line in stream:
                        if not line.startswith(b'data: '):
                            continue
                        event = json.loads(line[6:])
                        if event['event'] == 'done':
                            result = event['result']
                        elif event['event'] == 'error':
                            raise RuntimeError(event)
                if result is None:
                    raise RuntimeError('Missing final SSE result')
                sources = [{'source': source['source'], 'pdf_page': source['page_no']} for source in result['sources']]
                figures = [figure for source in result['sources'] for figure in source.get('figures', [])]
                images = []
                for figure in figures:
                    safe_name(figure['id'])
                    path = out / f'{args.prefix}-{model}-{case_id}-{figure["id"]}.png'
                    with request(figure['url']) as response:
                        with path.open('xb') as handle:
                            handle.write(response.read())
                    images.append({'figure_id': figure['id'], 'file': path.name, 'sha256': digest(path),
                                   'identical_to_reviewed_png': figure['id'] == old['figure_id'] and digest(path) == old['image_sha256']})
                saved = json.load(request(f'/api/sessions/{sid}'))
                checks = {
                    'completed': result.get('status') == 'generated',
                    'requested_model_used': result.get('model_id') == model and result.get('model_used') is True,
                    'real_model_backend': result.get('backend') == 'local_model',
                    'real_token_counts': any(event.get('input_tokens', 0) > 0 and event.get('output_tokens', 0) > 0 for event in result.get('trace', [])),
                    'answer_identical_to_reviewed': result['answer'] == old['answer'],
                    'sources_identical_to_reviewed': sources == old['actual_sources'],
                    'source_pdf_identical': digest(ROOT / 'data/manuals' / case['source']) == ref['source_sha256'],
                    'figure_ids_identical_to_reviewed': [figure['id'] for figure in figures] == ref['expected_figure_ids'],
                    'actual_png_bytes_identical_to_reviewed': len(images) == 1 and all(image['identical_to_reviewed_png'] for image in images),
                    'answer_persisted': bool(saved['messages']) and saved['messages'][-1]['content'] == result['answer'],
                }
                row = {'case_id': case_id, 'question': case['question'], 'requested_model': model,
                       'elapsed_ms': round((time.perf_counter() - start) * 1000), 'checks': checks,
                       'answer': result['answer'], 'sources': sources, 'images': images,
                       'prior_response_file': os.path.relpath(reference / old['response_file'], out),
                       'prior_image_file': os.path.relpath(reference / old['image_file'], out),
                       'prior_visual_review': old['visual_review'],
                       'visual_review_inherited_by_byte_identity': checks['source_pdf_identical'] and checks['actual_png_bytes_identical_to_reviewed'],
                       'verdict': 'pass' if all(checks.values()) else 'needs_review',
                       'result': result}
                save(out / f'{args.prefix}-{model}-{case_id}.json', row)
                report['rows'].append(row)
                save(target, report)
                print(json.dumps({'model': model, 'case': case_id, 'verdict': row['verdict'],
                                  'differences': [key for key, value in checks.items() if not value]}, ensure_ascii=False), flush=True)
            finally:
                try:
                    request(f'/api/sessions/{sid}', 'DELETE').close()
                    report['cleanup']['deleted'].append(sid)
                except Exception as exc:
                    report['cleanup']['errors'].append({'id': sid, 'error': str(exc)})
                save(target, report)
    report['health_after'] = json.load(request('/api/health'))
    report['service_identity_unchanged'] = report['health_after']['code_sha256'] == health['code_sha256']
    report['completed'] = time.time()
    report['total'] = len(report['rows'])
    report['passed'] = sum(row['verdict'] == 'pass' for row in report['rows'])
    report['by_model'] = {model: {'passed': sum(row['verdict'] == 'pass' for row in report['rows'] if row['requested_model'] == model),
                                  'total': sum(row['requested_model'] == model for row in report['rows'])}
                          for model in ['default', 'minimind2']}
    save(target, report)
    print(json.dumps({'passed': report['passed'], 'total': report['total'], 'service_identity_unchanged': report['service_identity_unchanged']}), flush=True)
    return 0 if report['passed'] == 8 and report['service_identity_unchanged'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
