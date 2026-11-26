# -*- coding: utf-8 -*-
"""Folio 工作台入口：python scripts/run_ui.py [--sparse]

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


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="启动 Folio 产品手册工作台")
    parser.add_argument("--sparse", action="store_true", help="强制只用 BM25 稀疏检索（不启用稠密）")
    parser.add_argument("--legacy", action="store_true", help="启动原 Gradio 界面，供课程对照")
    parser.add_argument("--evidence-only", action="store_true", help="只查手册原文，不加载生成模型")
    parser.add_argument("--port", type=int, help="覆盖默认端口 7860")
    args = parser.parse_args()

    cfg = load_config()
    if args.port:
        cfg.ui_port = args.port
    if args.evidence_only:
        cfg.llm_backend = "rule"
    if not args.sparse:
        cfg = auto_enable_dense(cfg)
    if not args.legacy:
        import uvicorn
        from src.server import create_app
        print(f"Folio: http://{cfg.ui_host}:{cfg.ui_port}")
        uvicorn.run(create_app(cfg, allow_api=not args.evidence_only), host=cfg.ui_host, port=cfg.ui_port, log_level="info")
        return 0
    index_path = cfg.index_dir / "bm25_index.pkl"
    if not index_path.exists():
        print(f"未找到索引 {index_path}，请先运行：python scripts/build_index.py --dense")
        return 1
    index = BM25Index.load(index_path)
    retriever = build_retriever(cfg, index)
    llm = build_llm(cfg)
    agent = ProductDocAgent(retriever, llm, cfg)
    print(f"检索模式：{'混合(BM25+bge+RRF)' if cfg.enable_dense else 'BM25 稀疏'}")

    from src.ui import build_gradio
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
