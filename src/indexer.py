# -*- coding: utf-8 -*-
"""稀疏检索：从零实现 BM25（Task 1 的索引与存储 + 检索）。

对应《深入理解 AI Agent》3.2.3 节（实验 3-5）：
    1. 文本预处理：分词 + 去停用词
    2. 构建倒排索引（term -> [(doc_id, tf), ...]）
    3. 计算 IDF 与文档长度，BM25 打分：
         Score(Q, D) = Σ IDF(t) * (tf*(k1+1)) / (tf + k1*(1 - b + b*|D|/avgdl))
         IDF(t) = ln((N - df + 0.5) / (df + 0.5))
    k1 控制词频饱和，b 控制长度归一化。

v2 升级：用 bge-small-zh-v1.5 做稠密嵌入，与本 BM25 做 RRF 混合检索
（见 retriever.py 的 dense/hybrid 接口说明）。
"""
from __future__ import annotations

import logging
import math
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .chunker import Chunk
from .config import Config
from .tokenizer import tokenize

logger = logging.getLogger(__name__)


class BM25Index:
    """从零实现的 BM25 稀疏索引（教学/可解释版本）。"""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.chunks: List[Chunk] = []
        self._doc_terms: List[List[str]] = []   # 每块的词项序列
        self._doc_len: List[int] = []           # 每块的词项数（长度）
        self.avgdl: float = 0.0
        self.df: Dict[str, int] = defaultdict(int)   # term -> 文档频率
        self.idf: Dict[str, float] = {}              # term -> idf
        self.inverted: Dict[str, List[Tuple[int, int]]] = defaultdict(list)  # term -> [(doc_id, tf)]

    # ---------------- 建库 ----------------
    def add(self, chunk: Chunk) -> None:
        terms = tokenize(chunk.text)
        self.chunks.append(chunk)
        self._doc_terms.append(terms)
        self._doc_len.append(len(terms))
        doc_id = len(self.chunks) - 1
        tf: Dict[str, int] = defaultdict(int)
        for t in terms:
            tf[t] += 1
        for t, c in tf.items():
            self.inverted[t].append((doc_id, c))

    def build(self) -> None:
        """结束写入后调用：计算 df / idf / avgdl。"""
        n = len(self.chunks)
        if n == 0:
            self.avgdl = 0.0
            return
        self.avgdl = sum(self._doc_len) / n
        for t, postings in self.inverted.items():
            self.df[t] = len(postings)
            # Positive BM25 IDF keeps a real match retrievable even in a
            # one-section library. Clamping the unsmoothed log to zero made
            # every term vanish whenever it occurred in >= half the corpus.
            self.idf[t] = math.log1p((n-len(postings)+.5)/(len(postings)+.5))
        self.scoring_version=2

    # ---------------- 检索 ----------------
    def score(self, query_terms: List[str], doc_id: int) -> float:
        """计算查询对某块文档的 BM25 得分。"""
        doc_terms = self._doc_terms[doc_id]
        tf: Dict[str, int] = defaultdict(int)
        for t in doc_terms:
            tf[t] += 1
        dl = self._doc_len[doc_id]
        denom_base = self.k1 * (1 - self.b + self.b * dl / max(self.avgdl, 1e-9))
        score = 0.0
        for q in query_terms:
            if q not in self.inverted:
                continue
            tfc = tf.get(q, 0)
            if tfc == 0:
                continue
            score += self.idf.get(q, 0.0) * (tfc * (self.k1 + 1)) / (tfc + denom_base)
        return score

    def search(self, query: str, top_k: int = 5, verbose: bool = False, sources=None) -> List[Tuple[Chunk, float]]:
        """检索 top_k 个相关块，返回 [(chunk, score), ...]（按得分降序）。"""
        query_terms = tokenize(query)
        if verbose:
            logger.info("查询分词：%s", query_terms)
            for q in query_terms:
                df = self.df.get(q, 0)
                if df:
                    logger.info("  词 %r：命中 %d 篇，IDF=%.3f", q, df, self.idf[q])

        if not query_terms:
            return []
        # Accumulate only matching postings; never rebuild every chunk's TF map.
        scores: Dict[int, float] = defaultdict(float)
        allowed = set(sources) if sources is not None else None
        for term in query_terms:
            idf = self.idf.get(term, 0.0)
            if idf <= 0:
                continue
            for doc_id, tf in self.inverted.get(term, []):
                if allowed is not None and self.chunks[doc_id].source not in allowed:
                    continue
                norm = self.k1 * (1 - self.b + self.b * self._doc_len[doc_id] / max(self.avgdl, 1e-9))
                scores[doc_id] += idf * tf * (self.k1 + 1) / (tf + norm)
        scored = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
        return [(self.chunks[doc_id], s) for doc_id, s in scored[:top_k]]

    # ---------------- 持久化 ----------------
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info("BM25 索引已保存：%s（%d 块）", path, len(self.chunks))

    @staticmethod
    def load(path: Path) -> "BM25Index":
        with open(path, "rb") as f:
            index=pickle.load(f)
        if getattr(index,'scoring_version',0)<2:index.build()
        return index

    def stats(self) -> dict:
        return {
            "num_chunks": len(self.chunks),
            "vocab_size": len(self.idf),
            "avgdl": round(self.avgdl, 2),
            "num_postings": sum(len(v) for v in self.inverted.values()),
        }
