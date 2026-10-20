# -*- coding: utf-8 -*-
"""离线建库流水线（Task 1：加载 → 切分 → 索引 → 存储）。"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

from .chunker import Chunk, split_document
from .config import Config
from .dense import DenseRetriever
from .indexer import BM25Index
from .loader import Document, load_pdf
from .retriever import Retriever
from .tokenizer import count_tokens

logger = logging.getLogger(__name__)


def discover_pdfs(data_dir: Path) -> List[Path]:
    """发现知识库目录下所有 PDF。"""
    if not data_dir.exists():
        raise FileNotFoundError(f"知识库目录不存在：{data_dir}")
    pdfs = sorted(data_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"知识库目录下未发现 PDF：{data_dir}")
    return pdfs


def build_index(cfg: Config) -> tuple[BM25Index, List[Document], List[Chunk]]:
    """加载全部 PDF → 切分 → 构建 BM25 索引（含可选稠密向量库）。返回 (index, documents, chunks)。"""
    cfg.ensure_dirs()
    pdfs = discover_pdfs(cfg.data_dir)
    logger.info("发现 %d 份 PDF，开始建库…", len(pdfs))

    index = BM25Index(k1=cfg.bm25_k1, b=cfg.bm25_b)
    all_chunks: List[Chunk] = []
    all_docs: List[Document] = []
    skipped: List[str] = []

    for p in pdfs:
        doc = load_pdf(p)
        if not doc.has_text_layer:
            # 无文字层（扫描件/转曲）→ OCR
            if cfg.ocr_enabled:
                try:
                    from .ocr import ocr_document
                    logger.info("  OCR 处理：%s", doc.source)
                    doc = ocr_document(doc, dpi=cfg.ocr_dpi)
                except Exception as e:
                    logger.warning("  OCR 失败，跳过：%s（%s）", doc.source, e)
                    skipped.append(doc.source)
                    continue
            else:
                skipped.append(doc.source)
                continue
        all_docs.append(doc)
        chunks = split_document(doc, cfg)
        for ch in chunks:
            ch.token_len = count_tokens(ch.text)
            index.add(ch)
        all_chunks.extend(chunks)
        logger.info("  %-45s 页数=%3d 块数=%d", doc.source, len(doc.pages), len(chunks))

    index.build()
    index.save(cfg.index_dir / "bm25_index.pkl")
    logger.info("稀疏索引完成：%s", index.stats())

    # 稠密向量库（v2）
    if cfg.enable_dense:
        dense = DenseRetriever(
            cfg.embedding_model,
            store=cfg.vector_store,
            persist_dir=cfg.index_dir / ("chroma" if cfg.vector_store == "chroma" else "dense"),
        )
        dense.build(all_chunks)
        logger.info("稠密向量库完成：%d 条向量（%s）", len(all_chunks), cfg.embedding_model)

    if skipped:
        logger.warning("以下 %d 份 PDF 无文字层，需 OCR 后补充：%s", len(skipped), ", ".join(skipped))
    return index, all_docs, all_chunks


def build_retriever(cfg: Config, index: BM25Index) -> Retriever:
    """构造检索器；enable_dense 时加载稠密向量库并启用混合检索。"""
    dense: Optional[DenseRetriever] = None
    if cfg.enable_dense:
        persist_dir = cfg.index_dir / ("chroma" if cfg.vector_store == "chroma" else "dense")
        dense = DenseRetriever(cfg.embedding_model, store=cfg.vector_store, persist_dir=persist_dir)
        dense.set_chunks(index.chunks)
        dense.load()
    return Retriever(index, cfg, dense)


def auto_enable_dense(cfg: Config) -> Config:
    """若已建好稠密向量库（index/chroma 或 index/dense），自动启用混合检索。

    让 `run_ui.py` / `run_cli.py` 开箱即用：建过稠密库就自动走 BM25 + bge 混合检索。
    """
    if (cfg.index_dir / "chroma").exists() or (cfg.index_dir / "dense").exists():
        cfg.enable_dense = True
    return cfg
