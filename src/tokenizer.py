# -*- coding: utf-8 -*-
"""分词与 tokenization。

对应《深入理解 AI Agent》3.2.3 节（稀疏嵌入 / BM25）：
    - 分词是稀疏检索（BM25）的前提：把文本切成词项（term），再去停用词，构建倒排索引。
    - 中文没有天然空格分词，因此用 jieba 做中文分词；英文/数字/型号用正则切出独立词项。

提供的两个核心能力：
    1. tokenize(text)   —— 把文本切分为词项列表（jieba 优先，未安装时回退）。
    2. count_tokens(text) —— 估算 token 数（用于切分长度控制与报告说明）。
"""
from __future__ import annotations

import re
from typing import List

try:  # 优先使用 jieba 分词
    import jieba
    _HAS_JIEBA = True
except Exception:  # pragma: no cover
    jieba = None
    _HAS_JIEBA = False

from .config import STOPWORDS

# 英文单词 / 数字 / 型号（如 MB-FB40E551、WiFi6、G10S Pro、5GHz）
_ASCII_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-\./+#@]*")
# 中文字符连续段
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
# 纯标点/空白/符号词项（分词后应剔除，避免污染检索）
_PUNCT_ONLY_RE = re.compile(r"^[\W_]+$", re.UNICODE)


def has_jieba() -> bool:
    return _HAS_JIEBA


def tokenize(text: str, use_stopwords: bool = True) -> List[str]:
    """把文本切分为词项列表。

    - 有 jieba：先按 jieba 粗分，再从中分离英文/数字型号词项。
    - 无 jieba：正则切出英文/数字型号 + 中文按字符（退化为字级 n-gram 的近似）。
    """
    if not text:
        return []

    tokens: List[str] = []
    if _HAS_JIEBA:
        for seg in jieba.lcut(text):
            seg = seg.strip()
            if not seg:
                continue
            # 英文/数字/型号 单独成词，避免被 jieba 粘连
            if re.search(r"[A-Za-z0-9]", seg):
                tokens.extend(t for t in _ASCII_TOKEN_RE.findall(seg) if t)
            else:
                tokens.append(seg)
    else:
        # 回退：先取出英文/数字型号词，再对剩余中文按字符切分
        for m in _ASCII_TOKEN_RE.finditer(text):
            tokens.append(m.group())
        cjk = _CJK_RE.findall(text)
        for run in cjk:
            tokens.extend(list(run))

    tokens = [t.lower() for t in tokens if t.strip() and not _PUNCT_ONLY_RE.match(t)]
    if use_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS and len(t.strip()) > 0]
    return tokens


def count_tokens(text: str) -> int:
    """粗略估算 token 数。

    估算口径（用于切分长度控制，非精确分词器）：
        - 中文：约 1 字 ≈ 1 token
        - 英文/数字：连续串 ≈ 1 token
    说明：真实 LLM tokenizer（如 Qwen/MiniMind 的 BPE）会略不同，
    报告里应注明“字符数与 token 数并不相同”（指导书原文）。
    """
    if not text:
        return 0
    cjk_chars = sum(len(run) for run in _CJK_RE.findall(text))
    ascii_tokens = len(_ASCII_TOKEN_RE.findall(text))
    return cjk_chars + ascii_tokens


def split_sentences(text: str) -> List[str]:
    """按中英文句末标点切句，用于结构感知切分的最小单元。"""
    if not text:
        return []
    # 保留标点在句尾，避免丢失序号结尾
    parts = re.split(r"(?<=[。！？!?；;])", text)
    return [p.strip() for p in parts if p and p.strip()]
