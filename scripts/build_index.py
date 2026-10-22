# -*- coding: utf-8 -*-
"""离线建库入口：python scripts/build_index.py [--data-dir 目录]"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# 保证可 `python scripts/build_index.py` 直接运行（把仓库根加入 sys.path）
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import Config, load_config  # noqa: E402
from src.pipeline import build_index  # noqa: E402


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="离线建库：加载 → 切分 → BM25 索引（可加稠密向量库）")
    parser.add_argument("--data-dir", type=Path, default=None, help="知识库 PDF 目录")
    parser.add_argument("--output", type=Path, default=None, help="输出到独立索引目录（保留旧索引）")
    parser.add_argument("--chunk-size", type=int, default=None, help="块大小（字符）")
    parser.add_argument("--chunk-overlap", type=int, default=None, help="块重叠（字符）")
    parser.add_argument("--dense", action="store_true", help="启用稠密向量库（bge-small-zh-v1.5 + Chroma）与混合检索")
    parser.add_argument("--vector-store", choices=["chroma", "numpy"], default=None, help="向量库后端")
    args = parser.parse_args()

    cfg: Config = load_config()
    if args.output:
        cfg.index_dir = args.output.resolve()
    if args.data_dir:
        cfg.data_dir = args.data_dir
    if args.chunk_size:
        cfg.chunk_size = args.chunk_size
    if args.chunk_overlap is not None:
        cfg.chunk_overlap = args.chunk_overlap
    if args.dense:
        cfg.enable_dense = True
    if args.vector_store:
        cfg.vector_store = args.vector_store

    index, docs, chunks = build_index(cfg)
    print(f"\n完成：{len(docs)} 份 PDF，{len(chunks)} 个知识块，索引统计 {index.stats()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
