# -*- coding: utf-8 -*-
"""对比多款本地模型在 Folio 上的生成质量、延迟与降级率。

用法：
    python scripts/benchmark_models.py --index index/folio-v7 --limit 20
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

from src.config import load_config  # noqa: E402
from src.indexer import BM25Index  # noqa: E402
from src.pipeline import auto_enable_dense, build_retriever  # noqa: E402
from src.llm import build_llm  # noqa: E402
from src.agent import ProductDocAgent  # noqa: E402


def read_jsonl(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def ngram_overlap(a: str, b: str, n: int = 3) -> float:
    def grams(text):
        text = "".join(text.split())
        return {text[i:i + n] for i in range(max(0, len(text) - n + 1))}
    ga, gb = grams(a), grams(b)
    return len(ga & gb) / len(ga | gb) if ga and gb else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description="多模型跑分")
    parser.add_argument("--index", type=Path, default=ROOT / "index/folio-v7")
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/benchmarks/folio-v1/test.jsonl")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--models", nargs="*", default=None,
                        help="格式 label=path，例如 qwen1.5b=Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--out", type=Path, default=ROOT / "runtime/benchmark_models.json")
    args = parser.parse_args()

    rows = read_jsonl(args.dataset)[: args.limit]
    if not rows:
        print("测试集为空")
        return 1
    models = args.models or [
        "minimind2=models/MiniMind2",
        "minimind2-folio=models/folio-compose-minimind2-merged",
        "qwen1.5b=Qwen/Qwen2.5-1.5B-Instruct",
    ]
    specs = []
    for item in models:
        label, _, path = item.partition("=")
        specs.append((label, path))

    index = BM25Index.load(args.index / "bm25_index.pkl")
    report = {}
    for label, path in specs:
        cfg = auto_enable_dense(load_config())
        cfg.index_dir = args.index
        cfg.llm_model_path = path
        agent = ProductDocAgent(build_retriever(cfg, index), build_llm(cfg), cfg)
        started = time.time()
        try:
            agent.llm._load()
        except Exception as exc:
            report[label] = {"error": f"load failed: {exc}"}
            print(f"[{label}] load failed: {exc}")
            continue
        load_ms = round((time.time() - started) * 1000)
        records = []
        for row in rows:
            t = time.time()
            result = agent.answer(row["question"])
            elapsed = time.time() - t
            answer = result.get("answer") or ""
            check = result.get("grounding_check") or {}
            records.append({
                "question": row["question"],
                "status": result["status"],
                "backend": result["backend"],
                "style": result.get("answer_style"),
                "accepted": bool(check.get("accepted")),
                "soft_fallback_claims": len(check.get("soft_fallback_claims") or []),
                "latency": round(elapsed, 2),
                "chars": len(answer),
                "citations": len(__import__("re").findall(r"\[\d+\]", answer)),
                "similarity": round(ngram_overlap(answer, row.get("reference_answer", "")), 3),
            })
        generated = [r for r in records if r["status"] == "generated"]
        report[label] = {
            "model": path, "load_ms": load_ms, "n": len(records),
            "generated_rate": round(len(generated) / len(records), 3),
            "local_model_rate": round(sum(r["backend"] == "local_model" for r in records) / len(records), 3),
            "evidence_rate": round(sum(r["backend"] == "evidence" for r in records) / len(records), 3),
            "mixed_rate": round(sum(r["style"] == "mixed" for r in records) / len(records), 3),
            "draft_accept_rate": round(sum(r["accepted"] for r in records) / len(records), 3),
            "soft_fallback_rate": round(sum(r["soft_fallback_claims"] > 0 for r in records) / len(records), 3),
            "avg_latency_s": round(statistics.mean(r["latency"] for r in records), 2),
            "p50_latency_s": round(statistics.median(r["latency"] for r in records), 2),
            "avg_chars": round(statistics.mean(r["chars"] for r in records), 1),
            "avg_citations": round(statistics.mean(r["citations"] for r in records), 2),
            "avg_similarity": round(statistics.mean(r["similarity"] for r in records), 3),
        }
        print(f"[{label}] {report[label]}")
        # 释放上一个模型的显存，避免 4B + 1.5B 同时驻留导致 OOM
        try:
            if hasattr(agent.llm, "unload"):
                agent.llm.unload()
        except Exception:
            pass
        del agent
        import gc
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n报告已写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
