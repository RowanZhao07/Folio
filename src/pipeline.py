# -*- coding: utf-8 -*-
"""离线建库流水线（Task 1：加载 → 切分 → 索引 → 存储）。"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List

from .chunker import Chunk, split_document
from .config import Config
from .indexer import BM25Index
from .loader import Document, load_pdf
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
    """加载全部 PDF → 切分 → 构建 BM25 索引。返回 (index, documents, chunks)。"""
    cfg.ensure_dirs()
    pdfs = discover_pdfs(cfg.data_dir)
    logger.info("发现 %d 份 PDF，开始建库…", len(pdfs))

    index = BM25Index(k1=cfg.bm25_k1, b=cfg.bm25_b)
    all_chunks: List[Chunk] = []
    all_docs: List[Document] = []
    skipped: List[str] = []

    for p in pdfs:
        doc = load_pdf(p)
        all_docs.append(doc)
        if not doc.has_text_layer:
            skipped.append(doc.source)
            logger.warning("跳过（无文字层，需 OCR）：%s", doc.source)
            continue
        chunks = split_document(doc, cfg)
        for ch in chunks:
            ch.token_len = count_tokens(ch.text)
            index.add(ch)
        all_chunks.extend(chunks)
        logger.info("  %-45s 页数=%3d 块数=%d", doc.source, len(doc.pages), len(chunks))

    index.build()

    # 持久化索引（含 chunks 与元数据）
    index.save(cfg.index_dir / "bm25_index.pkl")
    logger.info("建库完成：%s", index.stats())
    if skipped:
        logger.warning("以下 %d 份 PDF 无文字层，需 OCR 后补充：%s", len(skipped), ", ".join(skipped))
    return index, all_docs, all_chunks
