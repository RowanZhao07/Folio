# -*- coding: utf-8 -*-
"""在保留集上计算 Recall@5、证据覆盖、草稿通过率、回退率、P50/P95 等指标。

用法：
    python scripts/evaluate_retention.py --model Qwen/Qwen2.5-1.5B-Instruct --out runtime/retention_base.json
    python scripts/evaluate_retention.py --model Qwen/Qwen2.5-1.5B-Instruct --category overview --out runtime/retention_ov.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_SET = ROOT / "data" / "benchmarks" / "retention-v1.jsonl"


def read_jsonl(path: Path):
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def keyword_hit(answer: str, groups) -> float:
    if not groups:
        return 0.0
    text = answer.lower()
    hit = sum(1 for group in groups if any(str(word).lower() in text for word in group))
    return hit / len(groups)


def percentile(values, ratio):
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round(ratio * (len(ordered) - 1))))
    return round(ordered[index], 2)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", type=Path, default=DEFAULT_SET)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--category", default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from src.config import load_config
    from src.indexer import BM25Index
    from src.pipeline import auto_enable_dense, build_retriever
    from src.llm import build_llm
    from src.agent import ProductDocAgent

    rows = [row for row in read_jsonl(args.set)
            if not args.category or row.get("eval_category") == args.category]
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        parser.error("保留集为空")

    cfg = auto_enable_dense(load_config())
    cfg.llm_model_path = args.model
    index = BM25Index.load(cfg.index_dir / "bm25_index.pkl")
    agent = ProductDocAgent(build_retriever(cfg, index), build_llm(cfg), cfg)
    started = time.time()
    agent.llm._load()
    load_ms = round((time.time() - started) * 1000)

    records = []
    for row in rows:
        begin = time.time()
        # 多轮题模拟真实 UI：上一轮的产品范围通过 dialogue_context 继承。
        context = None
        if row.get("eval_category") == "multi_turn" and row.get("source"):
            prior = next((m.get("content", "") for m in reversed(row.get("history") or [])
                          if m.get("role") == "user"), "")
            context = {"sources": [row["source"]], "evidence_topic": prior}
        result = agent.answer(row["question"], history=row.get("history"), dialogue_context=context)
        elapsed = round(time.time() - begin, 2)
        answer = result.get("answer") or ""
        check = result.get("grounding_check") or {}
        pages = set(row.get("reference_pages") or [])
        source = row.get("source")
        recalled = any(
            (not source or chunk.source == source) and (not pages or chunk.page_no in pages)
            for chunk in (result.get("chunks") or [])[:5]
        )
        expected = row.get("expected_status") or "generated"
        if expected == "generated":
            status_ok = result.get("status") == "generated"
        elif expected == "clarification":
            status_ok = result.get("status") in {"clarification", "no_answer"}
        elif expected == "conversational":
            status_ok = result.get("route") == "general"
        else:
            status_ok = result.get("status") == "no_answer"
        coverage = keyword_hit(answer, row.get("keywords") or [])
        soft_fallback = len(check.get("soft_fallback_claims") or [])
        records.append({
            "id": row.get("id"), "category": row.get("eval_category"),
            "question": row["question"], "status": result.get("status"),
            "backend": result.get("backend"), "route": result.get("route"), "style": result.get("answer_style"),
            "recall5": recalled, "coverage": round(coverage, 3),
            "accepted": bool(check.get("accepted")),
            "soft_fallback_claims": soft_fallback,
            "repair_attempts": check.get("repair_attempts", 0),
            "status_ok": status_ok,
            "latency": elapsed, "chars": len(answer),
            "answer": answer[:400],
        })
        print(f"[{result.get('status')}/{result.get('backend')}] {row['question'][:30]} "
              f"{elapsed}s recall={recalled} cov={coverage:.2f}", flush=True)

    total = len(records)
    def rate(predicate):
        return round(sum(1 for r in records if predicate(r)) / total, 3)

    by_category = defaultdict(list)
    for record in records:
        by_category[record["category"]].append(record)

    summary = {
        "model": args.model, "n": total, "load_ms": load_ms,
        "recall_at_5": rate(lambda r: r["recall5"]),
        "evidence_coverage": round(statistics.mean(r["coverage"] for r in records), 3),
        "status_accuracy": rate(lambda r: r["status_ok"]),
        "draft_accept_rate": rate(lambda r: r["accepted"]),
        "fallback_rate": rate(lambda r: r["backend"] == "evidence" and r["style"] != "synthesis"),
        "skeleton_rate": rate(lambda r: r["style"] == "synthesis"),
        "mixed_rate": rate(lambda r: r["style"] == "mixed"),
        "anchored_rate": rate(lambda r: r["backend"] == "local_model" and r["soft_fallback_claims"] == 0),
        "anchor_false_rejection": rate(lambda r: r["soft_fallback_claims"] > 0 and r["coverage"] >= 0.5),
        "repair_rescue_rate": rate(lambda r: r["repair_attempts"] > 0 and r["accepted"]),
        "hard_violation_rate": rate(lambda r: not r["accepted"] and r["status"] == "generated"),
        "p50_latency_s": percentile([r["latency"] for r in records], 0.50),
        "p95_latency_s": percentile([r["latency"] for r in records], 0.95),
        "by_category": {
            name: {
                "n": len(items),
                "recall_at_5": round(sum(1 for r in items if r["recall5"]) / len(items), 3),
                "status_accuracy": round(sum(1 for r in items if r["status_ok"]) / len(items), 3),
                "draft_accept_rate": round(sum(1 for r in items if r["accepted"]) / len(items), 3),
                "fallback_rate": round(sum(1 for r in items if r["backend"] == "evidence" and r["style"] != "synthesis") / len(items), 3),
                "skeleton_rate": round(sum(1 for r in items if r["style"] == "synthesis") / len(items), 3),
                "mixed_rate": round(sum(1 for r in items if r["style"] == "mixed") / len(items), 3),
                "avg_coverage": round(statistics.mean(r["coverage"] for r in items), 3),
            } for name, items in by_category.items()
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "records": records}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n" + json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
