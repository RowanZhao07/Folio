# -*- coding: utf-8 -*-
"""测量本地模型与检索器的预热耗时，找出主要瓶颈。"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.indexer import BM25Index
from src.pipeline import auto_enable_dense, build_retriever
from src.llm import build_llm


def timed(label, fn):
    start = time.perf_counter()
    value = fn()
    print(f"{label}: {time.perf_counter() - start:.2f}s")
    return value


def main() -> int:
    cfg = auto_enable_dense(load_config())
    print("index:", cfg.index_dir.name, "dense:", cfg.enable_dense)
    index = timed("BM25Index.load", lambda: BM25Index.load(cfg.index_dir / "bm25_index.pkl"))
    retriever = timed("build_retriever", lambda: build_retriever(cfg, index))
    timed("dense.embed (first)", lambda: retriever.dense.embed(["预热"], False) if retriever.dense else None)

    models = [
        ("qwen3-4b-gguf", str(ROOT / "Qwen3" / "Qwen3-4B-Instruct-2507-Q4_K_M.gguf")),
        ("qwen2.5-1.5b", "Qwen/Qwen2.5-1.5B-Instruct"),
        ("minimind2", str(ROOT / "models" / "MiniMind2")),
    ]
    for label, path in models:
        local = load_config()
        local.llm_model_path = path
        llm = build_llm(local)
        started = time.perf_counter()
        try:
            llm._load()
            load = time.perf_counter() - started
            started = time.perf_counter()
            out = "".join(llm._stream("你是助手。", "你好", [], None, max_new_tokens=8))
            gen = time.perf_counter() - started
            print(f"{label}: load={load:.2f}s first_gen={gen:.2f}s out={out[:20]!r}")
        except Exception as exc:
            print(f"{label}: load failed ({type(exc).__name__}: {exc})")
        finally:
            if hasattr(llm, "unload"):
                llm.unload()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
