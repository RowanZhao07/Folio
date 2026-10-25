# -*- coding: utf-8 -*-
"""离线建库流水线（Task 1：加载 → 切分 → 索引 → 存储）。"""
from __future__ import annotations

import logging
import json
import time
import hashlib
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


def reviewed_text_corrections(doc,path):
    """Apply only exact, source-fingerprinted transcription corrections."""
    if not path.is_file():return []
    data=json.loads(path.read_text(encoding='utf-8')).get('documents',{}).get(doc.source)
    if not data:return []
    if hashlib.sha256(doc.path.read_bytes()).hexdigest()!=data['sha256']:
        raise ValueError('已核对文字的源文件已改变，请重新核对校正记录')
    applied=[]
    for page in doc.pages:
        for fix in data.get('pages',{}).get(str(page.page_no),[]):
            if fix['original'] in page.text:
                page.text=page.text.replace(fix['original'],fix['replacement'])
                applied.append({'source':doc.source,'page_no':page.page_no,**fix})
    return applied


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
    building=cfg.index_dir/'.building'
    building.write_text('building; this index must not be opened by the application',encoding='utf-8')
    pdfs = discover_pdfs(cfg.data_dir)
    logger.info("发现 %d 份 PDF，开始建库…", len(pdfs))

    index = BM25Index(k1=cfg.bm25_k1, b=cfg.bm25_b)
    all_chunks: List[Chunk] = []
    all_docs: List[Document] = []
    skipped: List[str] = []
    corrections=[]
    dense = None
    encoder_tokenizer = None
    if cfg.enable_dense:
        dense = DenseRetriever(cfg.embedding_model,store=cfg.vector_store,
            persist_dir=cfg.index_dir / ('chroma' if cfg.vector_store=='chroma' else 'dense'))
        encoder = dense._load_model()
        encoder_tokenizer = encoder.tokenizer
        cfg.embedding_max_tokens=min(cfg.embedding_max_tokens,encoder.max_seq_length)

    for p in pdfs:
        doc = load_pdf(p)
        if any(len(page.text.strip()) < 10 or page.ocr_regions for page in doc.pages):
            # 无文字层（扫描件/转曲）→ OCR
            if cfg.ocr_enabled:
                try:
                    from .ocr import ocr_document
                    logger.info("  OCR 处理：%s", doc.source)
                    doc = ocr_document(doc, dpi=cfg.ocr_dpi, cache_dir=cfg.index_dir / "ocr")
                except Exception as e:
                    logger.warning("  OCR 失败，跳过：%s（%s）", doc.source, e)
                    skipped.append(doc.source)
                    if not doc.has_text_layer:
                        continue
            else:
                skipped.append(doc.source)
                if not doc.has_text_layer:
                    continue
        corrections.extend(reviewed_text_corrections(doc,Path(__file__).resolve().parent.parent/'data/text_corrections.json'))
        all_docs.append(doc)
        from .evidence import layout_headings
        headings=layout_headings(cfg.data_dir,{doc.source},cfg.index_dir)
        for page in doc.pages:
            page.headings=list(dict.fromkeys(page.headings+sorted(headings.get((doc.source,page.page_no),set()))))
        chunks = split_document(doc, cfg,encoder_tokenizer,cfg.embedding_max_tokens)
        for ch in chunks:
            if encoder_tokenizer is None:ch.token_len = count_tokens(ch.text)
            index.add(ch)
        all_chunks.extend(chunks)
        logger.info("  %-45s 页数=%3d 块数=%d", doc.source, len(doc.pages), len(chunks))

    index.build()
    index.save(cfg.index_dir / "bm25_index.pkl")
    (cfg.index_dir/'pages.json').write_text(json.dumps(
        [{'source':d.source,'page_no':p.page_no,'text':p.text,'headings':p.headings} for d in all_docs for p in d.pages],ensure_ascii=False),encoding='utf8')
    logger.info("稀疏索引完成：%s", index.stats())

    # 稠密向量库（v2）
    if cfg.enable_dense:
        dense.build(all_chunks)
        logger.info("稠密向量库完成：%d 条向量（%s）", len(all_chunks), cfg.embedding_model)

    if skipped:
        logger.warning("以下 %d 份 PDF 无文字层，需 OCR 后补充：%s", len(skipped), ", ".join(skipped))
    from .figures import build_figure_catalog
    from .config import REPO_ROOT
    figures = build_figure_catalog(cfg.data_dir, cfg.index_dir, REPO_ROOT / 'data' / 'figure_annotations.json')
    manifest = {"schema_version":6,"built_at":time.time(),"documents":len(all_docs),"chunks":len(all_chunks),"bm25_scoring":"positive_log1p",
                "dense":cfg.enable_dense,"chunk_size":cfg.chunk_size,"overlap":cfg.chunk_overlap,"ocr_failures":skipped,
                "embedding_model":cfg.embedding_model,"embedding_max_tokens":cfg.embedding_max_tokens,
                "max_chunk_tokens":max((c.token_len for c in all_chunks),default=0),
                "reviewed_text_corrections":corrections,
                "figure_count":len(figures['figures']),"figure_review_pages":len(figures['review_pages']),
                "files":[{"name":p.name,"size":p.stat().st_size,"mtime_ns":p.stat().st_mtime_ns,
                    "sha256":figures['documents'][p.name]['sha256']} for p in pdfs]}
    (cfg.index_dir / "manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    building.unlink(missing_ok=True)
    return index, all_docs, all_chunks


def build_retriever(cfg: Config, index: BM25Index) -> Retriever:
    """构造检索器；enable_dense 时加载稠密向量库并启用混合检索。"""
    dense: Optional[DenseRetriever] = None
    if cfg.enable_dense:
        persist_dir = cfg.index_dir / ("chroma" if cfg.vector_store == "chroma" else "dense")
        dense = DenseRetriever(cfg.embedding_model, store=cfg.vector_store, persist_dir=persist_dir)
        dense.set_chunks(index.chunks)
        try:
            dense.load()
        except Exception:
            logger.exception("稠密索引不可用，使用 BM25；运行状态将显示降级")
            dense = None
    return Retriever(index, cfg, dense)


def auto_enable_dense(cfg: Config) -> Config:
    """若已建好稠密向量库（index/chroma 或 index/dense），自动启用混合检索。

    让 `run_ui.py` / `run_cli.py` 开箱即用：建过稠密库就自动走 BM25 + bge 混合检索。
    """
    if (cfg.index_dir / "chroma" / "chroma.sqlite3").exists():
        cfg.enable_dense = True
        cfg.vector_store = "chroma"
    elif (cfg.index_dir / "dense" / "dense_emb.npy").exists():
        cfg.enable_dense = True
        cfg.vector_store = "numpy"
    return cfg
