# -*- coding: utf-8 -*-
"""检索器：统一封装稀疏检索（BM25）、稠密检索（bge）与混合检索（RRF）。

对应《深入理解 AI Agent》3.2 节：
    - 稀疏检索（BM25）：精确关键词匹配（3.2.3）
    - 稠密检索（bge-small-zh-v1.5）：语义匹配（3.2.2）
    - 混合检索：RRF（Reciprocal Rank Fusion，k=60）合并两路结果（3.2.4）

课程 Task 2 要求“将手册检索封装为可调用的工具/节点”，本类即检索工具；
`retrieve()` 是 Agent 检索节点调用的唯一入口，按配置自动选择稀疏/混合。
"""
from __future__ import annotations

import logging
import copy
import threading
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

from .chunker import Chunk
from .config import Config
from .dense import DenseRetriever
from .indexer import BM25Index
from .tokenizer import tokenize

logger = logging.getLogger(__name__)


def rrf_fuse(
    sparse: List[Tuple[Chunk, float]],
    dense: List[Tuple[Chunk, float]],
    k: int = 60,
) -> List[Tuple[Chunk, float]]:
    """RRF 融合：得分 = Σ 1/(k + rank)，rank 从 1 起。返回按融合分降序。"""
    fused: Dict[str, Tuple[Chunk, float]] = {}
    for rank, (chunk, _s) in enumerate(sparse, start=1):
        fused[chunk.chunk_id] = (chunk, fused.get(chunk.chunk_id, (chunk, 0.0))[1] + 1.0 / (k + rank))
    for rank, (chunk, _s) in enumerate(dense, start=1):
        fused[chunk.chunk_id] = (chunk, fused.get(chunk.chunk_id, (chunk, 0.0))[1] + 1.0 / (k + rank))
    return sorted(fused.values(), key=lambda x: x[1], reverse=True)


class Retriever:
    """检索工具：给定问题，返回相关片段（文字 + 元数据）。"""

    def __init__(self, index: BM25Index, cfg: Config, dense: Optional[DenseRetriever] = None):
        self.index = index
        self.cfg = cfg
        self.dense = dense
        self._cache = OrderedDict()
        self._cache_lock = threading.Lock()
        self.dense_error = "" if dense is not None or not cfg.enable_dense else "稠密索引未就绪"

    def sparse_search(self, query: str, top_k: Optional[int] = None) -> List[Tuple[Chunk, float]]:
        k = top_k or self.cfg.top_k
        return self.index.search(query, top_k=k)

    def dense_search(self, query: str, top_k: Optional[int] = None) -> List[Tuple[Chunk, float]]:
        if self.dense is None:
            raise RuntimeError("稠密检索未初始化（enable_dense=False 或未建稠密索引）")
        k = top_k or self.cfg.top_k
        return self.dense.search(query, top_k=k)

    def hybrid_search(self, query: str, top_k: Optional[int] = None) -> List[Tuple[Chunk, float]]:
        k = top_k or self.cfg.top_k
        # 两路各取 top_k*2 候选，RRF 融合后截断 top_k
        sparse = self.sparse_search(query, top_k=k * 2)
        dense = self.dense_search(query, top_k=k * 2)
        return rrf_fuse(sparse, dense, k=self.cfg.rrf_k)[:k]

    def retrieve(self, question: str, sources=None) -> dict:
        """Agent 可调用的检索节点输出（稀疏或混合，按配置自动选择）。"""
        # 稀疏路：coverage 相关性
        key = (question, tuple(sorted(sources)) if sources is not None else None, self.cfg.enable_dense, self.cfg.top_k)
        with self._cache_lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                result = copy.copy(self._cache[key])
                result["cache_hit"] = True
                return result
        sparse = self.index.search(question, top_k=self.cfg.top_k * 3, sources=sources)
        sparse_top = sparse[0][1] if sparse else 0.0
        q_terms = tokenize(question)
        total_idf = sum(self.index.idf.get(t, 0.0) for t in q_terms)
        sparse_coverage = (sparse_top / total_idf) if total_idf > 0 else 0.0
        sparse_relevant = bool(sparse) and sparse_top >= self.cfg.min_score and sparse_coverage >= self.cfg.min_coverage

        dense_hits = []
        dense_sim = None
        if self.dense is not None and self.cfg.enable_dense:
            try:
                # One embedding/query per turn, reused for fusion and relevance.
                dense_hits = self.dense.search(question, top_k=self.cfg.top_k * 3, sources=sources)
                self.dense_error = ""
            except Exception as exc:
                logger.warning("稠密检索降级：%s", exc)
                self.dense_error = type(exc).__name__
        if dense_hits:
            fused = rrf_fuse(sparse, dense_hits, k=self.cfg.rrf_k)
            dense_sim = dense_hits[0][1]
            dense_relevant = dense_sim >= self.cfg.dense_threshold
            hits = fused
            is_relevant = sparse_relevant or dense_relevant
            mode = "hybrid"
        else:
            hits = sparse
            is_relevant = sparse_relevant
            mode = "sparse"

        # Remove substantially duplicated chunks while preserving distinct steps on a page.
        selected = []
        for ch, score in hits:
            if any(ch.source == prev.source and ch.page_no == prev.page_no and
                   (ch.text in prev.text or prev.text in ch.text) for prev, _ in selected):
                continue
            selected.append((ch, score))
            if len(selected) >= self.cfg.top_k:
                break
        chunks = [ch for ch, _ in selected]
        scores = [round(s, 6) for _, s in selected]
        result = {
            "question": question,
            "mode": mode,
            "chunks": chunks,
            "scores": scores,
            "top_score": round(scores[0], 6) if scores else 0.0,
            "sparse_coverage": round(sparse_coverage, 4),
            "dense_similarity": round(dense_sim, 4) if dense_sim is not None else None,
            "is_relevant": is_relevant,
            "cache_hit": False,
            "warning": self.dense_error,
        }
        if not self.dense_error:
            with self._cache_lock:
                self._cache[key] = result
                if len(self._cache) > 128:
                    self._cache.popitem(last=False)
        return copy.copy(result)
