# -*- coding: utf-8 -*-
"""构建 product-v2 题集：概述、泛问、跨产品、前置说明四类。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def display(stem: str) -> str:
    return stem.removesuffix('.pdf').replace('_', ' ')


def main() -> int:
    from src.config import load_config
    from src.indexer import BM25Index

    cfg = load_config()
    index = BM25Index.load(cfg.index_dir / 'bm25_index.pkl')
    sources = sorted({chunk.source for chunk in index.chunks})
    rows = []

    for i, source in enumerate(sources[:12]):
        rows.append({
            "id": f"ov-{i+1:02d}", "eval_category": "overview",
            "question": f"请介绍一下{display(source)}", "sources": None,
            "expect_product": source,
        })

    generic = ["怎么操作", "怎么设置", "怎么连接手机", "使用时要注意什么",
               "打印文档怎么操作", "产品概述怎么操作", "怎么用", "有什么功能"]
    for i, question in enumerate(generic):
        rows.append({"id": f"gen-{i+1:02d}", "eval_category": "generic",
                     "question": question, "sources": None})

    for i, source in enumerate(sources[:8]):
        other = sources[(i + 1) % len(sources)]
        rows.append({
            "id": f"cross-{i+1:02d}", "eval_category": "cross",
            "question": f"请介绍一下{display(other)}", "sources": [source],
            "expect_product": other,
        })

    for i, source in enumerate(sources[:6]):
        rows.append({"id": f"fm-{i+1:02d}", "eval_category": "front_matter",
                     "question": f"{display(source)}怎么打印", "sources": [source]})

    out = ROOT / 'data' / 'benchmarks' / 'product-v2.jsonl'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join(json.dumps(row, ensure_ascii=False) for row in rows) + '\n', encoding='utf-8')
    print(f"product-v2: {len(rows)} 题 → {out}")
    from collections import Counter
    print(dict(Counter(row['eval_category'] for row in rows)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
