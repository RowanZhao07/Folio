# -*- coding: utf-8 -*-
"""诊断 feature 类问题的 Recall@5 缺口：切分 / 章节 / 查询，到底是哪一环。"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.indexer import BM25Index
from src.pipeline import auto_enable_dense, build_retriever
from src.intent import parse_intent

SET = ROOT / "data" / "benchmarks" / "retention-v1.jsonl"


def read_jsonl(path: Path):
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> int:
    rows = [r for r in read_jsonl(SET) if r.get("eval_category") == "feature"]
    print(f"feature 题 {len(rows)} 道")

    cfg = auto_enable_dense(load_config())
    index = BM25Index.load(cfg.index_dir / "bm25_index.pkl")
    retriever = build_retriever(cfg, index)

    pages = {}
    for chunk in index.chunks:
        pages.setdefault((chunk.source, chunk.page_no), []).append(chunk)

    stats = Counter()
    examples = []
    for row in rows:
        question = row["question"]
        ref_pages = set(row.get("reference_pages") or [])
        source = row.get("source")
        target = parse_intent(question).query
        result = retriever.retrieve(target, [source] if source else None)
        chunks = result.get("chunks") or []
        top5 = chunks[:5]
        top20 = chunks[:20]
        in_index = bool(ref_pages) and any((source, page) in pages for page in ref_pages)
        hit5 = any((not source or c.source == source) and (not ref_pages or c.page_no in ref_pages) for c in top5)
        hit20 = any((not source or c.source == source) and (not ref_pages or c.page_no in ref_pages) for c in top20)
        if hit5:
            stats["hit@5"] += 1
        elif hit20:
            stats["hit@6-20"] += 1
        elif in_index:
            stats["in_index_but_missed"] += 1
        else:
            stats["not_in_index"] += 1
        if not hit5 and len(examples) < 8:
            examples.append({
                "question": question, "query": target, "ref_pages": sorted(ref_pages),
                "in_index": in_index,
                "top5": [(c.section or "")[:18] + f" p{c.page_no}" for c in top5],
                "top20_pages": sorted({c.page_no for c in top20}),
            })

    print(dict(stats))
    for item in examples:
        print("\nQ:", item["question"][:50])
        print("  query:", item["query"][:60], "| ref", item["ref_pages"], "| in_index", item["in_index"])
        print("  top5:", item["top5"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
