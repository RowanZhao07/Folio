# -*- coding: utf-8 -*-
"""在指定代码根目录（当前工作区或某个 git worktree）上跑同一组问题，输出可比对的 JSON。

用法：
    python scripts/compare_versions.py --root . --out runtime/ours.json
    python scripts/compare_versions.py --root D:/brat/folio-gh --out runtime/gh.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

QUESTIONS = [
    "请向我介绍一下大疆 Osmo Pocket 3",
    "怎样连接石头APP？",
    "华为 WATCH GT4 怎么测心率",
    "问界 M9 怎样闭锁车辆？",
    "打印机卡纸了怎么办？",
    "Pocket 3 能整啥",
    "这玩意儿是干嘛用的",
    "给我唠唠这相机",
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=len(QUESTIONS))
    args = parser.parse_args()

    root = args.root.resolve()
    sys.path.insert(0, str(root))
    from src.config import load_config
    from src.indexer import BM25Index
    from src.pipeline import build_retriever, auto_enable_dense
    from src.llm import build_llm
    from src.agent import ProductDocAgent

    cfg = auto_enable_dense(load_config())
    index = BM25Index.load(cfg.index_dir / "bm25_index.pkl")
    agent = ProductDocAgent(build_retriever(cfg, index), build_llm(cfg), cfg)
    started = time.time()
    try:
        agent.llm._load()
    except Exception as exc:
        print(f"模型加载失败：{exc}")
        return 1
    load_ms = round((time.time() - started) * 1000)

    records = []
    for question in QUESTIONS[: args.limit]:
        begin = time.time()
        result = agent.answer(question)
        answer = result.get("answer") or ""
        records.append({
            "question": question,
            "status": result.get("status"),
            "backend": result.get("backend"),
            "style": result.get("answer_style"),
            "latency_s": round(time.time() - begin, 1),
            "chars": len(answer),
            "citations": len(re.findall(r"\[\d+\]", answer)),
            "warnings": result.get("warnings") or [],
            "answer": answer[:500],
        })
        print(f"[{result.get('status')}/{result.get('backend')}] {question[:28]} "
              f"{records[-1]['latency_s']}s {records[-1]['chars']}字", flush=True)

    payload = {"root": str(root), "load_ms": load_ms, "records": records}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
