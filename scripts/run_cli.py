# -*- coding: utf-8 -*-
"""命令行交互 demo：python scripts/run_cli.py

需先执行 `python scripts/build_index.py` 完成离线建库。
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agent import ProductDocAgent  # noqa: E402
from src.config import load_config  # noqa: E402
from src.indexer import BM25Index  # noqa: E402
from src.llm import build_llm  # noqa: E402
from src.pipeline import build_retriever  # noqa: E402
from src.ui import run_cli  # noqa: E402


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config()
    index_path = cfg.index_dir / "bm25_index.pkl"
    if not index_path.exists():
        print(f"未找到索引 {index_path}，请先运行：python scripts/build_index.py")
        return 1
    index = BM25Index.load(index_path)
    retriever = build_retriever(cfg, index)
    llm = build_llm(cfg)
    agent = ProductDocAgent(retriever, llm, cfg)
    run_cli(agent)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
