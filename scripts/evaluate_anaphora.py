# -*- coding: utf-8 -*-
"""选定产品后的代词问法实验：这/它/这个 是否落到该产品的手册上。

用法：
    python scripts/evaluate_anaphora.py --out runtime/anaphora.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

QUESTIONS = ["这是什么", "这个怎么用", "它有哪些功能", "使用时要注意什么", "怎么连接手机"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--products", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from src.config import load_config
    from src.indexer import BM25Index
    from src.pipeline import auto_enable_dense, build_retriever
    from src.llm import build_llm
    from src.agent import ProductDocAgent

    cfg = auto_enable_dense(load_config())
    cfg.llm_model_path = args.model
    index = BM25Index.load(cfg.index_dir / "bm25_index.pkl")
    agent = ProductDocAgent(build_retriever(cfg, index), build_llm(cfg), cfg)
    agent.llm._load()

    sources = sorted({chunk.source for chunk in index.chunks})[: args.products]
    records = []
    for source in sources:
        for question in QUESTIONS:
            begin = time.time()
            result = agent.answer(question, sources=[source])
            answer = result.get("answer") or ""
            records.append({
                "product": source, "question": question,
                "route": result.get("route"), "status": result.get("status"),
                "backend": result.get("backend"), "style": result.get("answer_style"),
                "intent": result.get("intent"), "latency": round(time.time() - begin, 1),
                "chars": len(answer), "answer": answer[:200],
            })
            print(f"[{result.get('route')}/{result.get('status')}/{result.get('backend')}] "
                  f"{source[:18]} | {question}", flush=True)

    total = len(records)
    def rate(predicate):
        return round(sum(1 for r in records if predicate(r)) / total, 3)

    summary = {
        "n": total, "model": args.model,
        "manual_route_rate": rate(lambda r: r["route"] == "manual"),
        "generated_rate": rate(lambda r: r["status"] == "generated"),
        "answered_rate": rate(lambda r: r["status"] == "generated" and r["chars"] >= 20),
        "overview_rate": rate(lambda r: r["intent"] == "overview"),
        "skeleton_rate": rate(lambda r: r["style"] == "synthesis"),
        "avg_latency_s": round(statistics.mean(r["latency"] for r in records), 2),
        "by_question": {
            q: {
                "n": sum(1 for r in records if r["question"] == q),
                "manual": round(sum(1 for r in records if r["question"] == q and r["route"] == "manual")
                                / max(1, sum(1 for r in records if r["question"] == q)), 3),
                "answered": round(sum(1 for r in records if r["question"] == q and r["status"] == "generated")
                                  / max(1, sum(1 for r in records if r["question"] == q)), 3),
            } for q in QUESTIONS
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "records": records}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
