# -*- coding: utf-8 -*-
"""检索器：统一封装稀疏检索（BM25）与（v2）稠密/混合检索接口。

对应《深入理解 AI Agent》3.2 节：
    - 稀疏检索（BM25）：精确关键词匹配（本版本实现，可直接运行）
    - 稠密检索（bge-small-zh-v1.5）：语义匹配（v2 升级）
    - 混合检索：RRF（Reciprocal Rank Fusion，k=60）合并两路结果（v2 升级）

课程 Task 2 要求“将手册检索封装为可调用的工具/节点”，本类即检索工具。
"""
from __future__ import annotations

import logging
from typing import List, Tuple

from .chunker import Chunk
from .config import Config
from .indexer import BM25Index
from .tokenizer import tokenize

logger = logging.getLogger(__name__)


class Retriever:
    """检索工具：给定问题，返回相关片段（文字 + 元数据）。"""

    def __init__(self, index: BM25Index, cfg: Config):
        self.index = index
        self.cfg = cfg

    def search(self, query: str, top_k: int | None = None, verbose: bool = False) -> List[Tuple[Chunk, float]]:
        """稀疏检索（BM25）。返回 [(chunk, score), ...]。"""
        k = top_k or self.cfg.top_k
        return self.index.search(query, top_k=k, verbose=verbose)

    def retrieve(self, question: str) -> dict:
        """Agent 可调用的检索节点输出。

        返回结构化结果，含问题、候选块、最高分与相关性判定，便于状态机与界面使用。
        """
        results = self.search(question)
        top_score = results[0][1] if results else 0.0

        # 相关性判定：顶块得分占查询词总信息量(IDF 和)的比例。
        # 只命中一两个常见词（如"问题""使用"）的噪声结果会被判为不相关。
        q_terms = tokenize(question)
        total_idf = sum(self.index.idf.get(t, 0.0) for t in q_terms)
        coverage = (top_score / total_idf) if total_idf > 0 else 0.0
        is_relevant = (
            bool(results)
            and top_score >= self.cfg.min_score
            and coverage >= self.cfg.min_coverage
        )

        return {
            "question": question,
            "chunks": [ch for ch, _ in results],
            "scores": [round(s, 4) for _, s in results],
            "top_score": round(top_score, 4),
            "coverage": round(coverage, 4),
            "is_relevant": is_relevant,
        }

    # ---------------- v2 升级接口（占位，说明升级路径） ----------------
    def dense_search(self, query: str, top_k: int | None = None) -> List[Tuple[Chunk, float]]:
        """[v2] 稠密检索：用 bge-small-zh-v1.5 编码后按余弦相似度检索（需 Chroma/FAISS）。"""
        raise NotImplementedError(
            "v2 升级：安装 sentence-transformers 与 chromadb 后启用 "
            f"（嵌入模型 {self.cfg.embedding_model}）。当前版本请使用 BM25 稀疏检索。"
        )

    def hybrid_search(self, query: str, top_k: int | None = None) -> List[Tuple[Chunk, float]]:
        """[v2] 混合检索：BM25 + 稠密，RRF（k=60）融合。"""
        raise NotImplementedError(
            "v2 升级：合并 BM25 与稠密两路结果，用 RRF 融合（见《深入理解 AI Agent》3.2.4 节）。"
        )
