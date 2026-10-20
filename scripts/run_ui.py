# -*- coding: utf-8 -*-
"""Gradio 界面入口：python scripts/run_ui.py [--sparse]

需先执行 `python scripts/build_index.py --dense` 完成离线建库。
已建稠密库时自动启用混合检索；--sparse 强制只用 BM25（做对比）。
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agent import ProductDocAgent  # noqa: E402
from src.config import load_config  # noqa: E402
from src.indexer import BM25Index  # noqa: E402
from src.llm import build_llm  # noqa: E402
from src.pipeline import auto_enable_dense, build_retriever  # noqa: E402
from src.ui import build_gradio  # noqa: E402


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="启动产品文档问答 Agent（Gradio 界面）")
    parser.add_argument("--sparse", action="store_true", help="强制只用 BM25 稀疏检索（不启用稠密）")
    args = parser.parse_args()

    cfg = load_config()
    if not args.sparse:
        cfg = auto_enable_dense(cfg)
    index_path = cfg.index_dir / "bm25_index.pkl"
    if not index_path.exists():
        print(f"未找到索引 {index_path}，请先运行：python scripts/build_index.py --dense")
        return 1
    index = BM25Index.load(index_path)
    retriever = build_retriever(cfg, index)
    llm = build_llm(cfg)
    agent = ProductDocAgent(retriever, llm, cfg)
    print(f"检索模式：{'混合(BM25+bge+RRF)' if cfg.enable_dense else 'BM25 稀疏'}")

    demo = build_gradio(agent)
    launch_kwargs = dict(server_name=cfg.ui_host, server_port=cfg.ui_port, share=cfg.ui_share)
    # Gradio 6.x：theme/css 在 launch() 传入（旧版本回退）
    theme = getattr(demo, "_ui_theme", None)
    css = getattr(demo, "_ui_css", None)
    if theme is not None:
        try:
            demo.launch(theme=theme, css=css, **launch_kwargs)
            return 0
        except TypeError:
            pass
    demo.launch(**launch_kwargs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
