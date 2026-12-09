# -*- coding: utf-8 -*-
"""在 product-v2 上评测：产品是否选对、是否答非所问、前置说明是否泄漏、追问是否离谱。"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FRONT_MATTER = re.compile(r'版权|所有权|Copyright|未经.{0,8}授权|注册商标|免责声明')
NONSENSE_FOLLOWUP = re.compile(r'阅读提示|目录|版权|前言|步骤|功能亮点|本章|[：:]$')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='Qwen/Qwen2.5-1.5B-Instruct')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()

    rows = [json.loads(line) for line in (ROOT / 'data' / 'benchmarks' / 'product-v2.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    if args.limit:
        rows = rows[: args.limit]

    from src.config import load_config
    from src.indexer import BM25Index
    from src.pipeline import auto_enable_dense, build_retriever
    from src.llm import build_llm
    from src.agent import ProductDocAgent

    cfg = auto_enable_dense(load_config())
    cfg.llm_model_path = args.model
    index = BM25Index.load(cfg.index_dir / 'bm25_index.pkl')
    agent = ProductDocAgent(build_retriever(cfg, index), build_llm(cfg), cfg)
    agent.llm._load()

    records = []
    for row in rows:
        began = time.time()
        result = agent.answer(row['question'], sources=row.get('sources'))
        answer = result.get('answer') or ''
        sources = [item['source'] for item in (result.get('sources') or [])]
        followups = result.get('followups') or []
        expect = row.get('expect_product')
        records.append({
            'id': row['id'], 'category': row['eval_category'], 'question': row['question'],
            'status': result.get('status'), 'route': result.get('route'),
            'backend': result.get('backend'), 'intent': result.get('intent'),
            'sources': sources, 'answer': answer[:300], 'followups': followups,
            'latency': round(time.time() - began, 1),
            'correct_product': (expect in sources) if expect else None,
            'front_matter': bool(FRONT_MATTER.search(answer)),
            'clarified': result.get('status') == 'clarification',
            'answered': result.get('status') == 'generated' and len(answer) >= 20,
            'nonsense_followup': any(NONSENSE_FOLLOWUP.search(item) for item in followups),
        })
        print(f"[{row['eval_category']}/{result.get('status')}/{result.get('backend')}] {row['question'][:24]}", flush=True)

    total = len(records)
    def rate(predicate, subset=None):
        pool = [r for r in records if subset is None or r['category'] == subset]
        return round(sum(1 for r in pool if predicate(r)) / max(len(pool), 1), 3)

    overview = [r for r in records if r['category'] == 'overview']
    cross = [r for r in records if r['category'] == 'cross']
    summary = {
        'n': total, 'model': args.model,
        'correct_product_rate': round(sum(1 for r in overview if r['correct_product']) / max(len(overview), 1), 3),
        'cross_clarified_rate': round(sum(1 for r in cross if r['clarified']) / max(len(cross), 1), 3),
        'cross_correct_rate': round(sum(1 for r in cross if r['correct_product']) / max(len(cross), 1), 3),
        'front_matter_rate': rate(lambda r: r['front_matter']),
        'answered_rate': rate(lambda r: r['answered']),
        'nonsense_followup_rate': rate(lambda r: r['nonsense_followup']),
        'avg_latency_s': round(statistics.mean(r['latency'] for r in records), 2),
        'by_category': {
            category: {
                'n': sum(1 for r in records if r['category'] == category),
                'correct_product': rate(lambda r: bool(r['correct_product']), category),
                'clarified': rate(lambda r: r['clarified'], category),
                'front_matter': rate(lambda r: r['front_matter'], category),
                'answered': rate(lambda r: r['answered'], category),
                'nonsense_followup': rate(lambda r: r['nonsense_followup'], category),
            } for category in sorted({r['category'] for r in records})
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({'summary': summary, 'records': records}, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f'写入 {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
