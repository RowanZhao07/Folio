# -*- coding: utf-8 -*-
"""文档切分（Task 1：加载 → 切分 → 嵌入 → 存储 的第二步）。

采用《深入理解 AI Agent》3.2.1 节的“递归/结构感知切分”：
    先按文档自然边界（章节标题 / 段落 / 句子）递归切分，超过目标长度时再降级。
同时保留元数据（所属文档、章节、页码），以解决“分块切断上下文”的固有缺陷。

指导书参数建议：300~600 字符、相邻块重叠 50~100 字符；本实现默认 500 / 80。
"""
from __future__ import annotations

import dataclasses
import re
from typing import List, Optional

from .config import Config
from .loader import Document
from .tokenizer import split_sentences


@dataclasses.dataclass
class Chunk:
    """一个可独立检索的知识单元。"""
    chunk_id: str
    text: str
    source: str          # 所属文档文件名
    page_no: int         # 起始页码
    section: str         # 所在章节标题（可为空）
    char_len: int = 0
    token_len: int = 0
    # Optional, JSON-serializable PDF cell/region provenance. None also supplies
    # a class default for older pickled chunks which predate this attribute.
    provenance: dict | None = None

    def to_meta(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "source": self.source,
            "page_no": self.page_no,
            "section": self.section,
            "char_len": self.char_len,
            "token_len": self.token_len,
        }


# 常见章节标题模式：第N章 / N.N / 数字编号 / 粗体短行
_HEADING_RE = re.compile(
    r"^\s*(第[0-9一二三四五六七八九十]+[章部分].*|[0-9]{1,2}(\.[0-9]{1,2}){1,3}\s+[\u4e00-\u9fff].*)$"
)


def _looks_like_heading(line: str) -> bool:
    """判断一行是否像章节标题：短行 + 命中标题正则。"""
    line = line.strip()
    if not line or len(line) > 40:
        return False
    return bool(_HEADING_RE.match(line))


def _extract_sections(doc: Document) -> List[tuple[str, List[tuple[str, int]]]]:
    """按章节标题切分，返回 [(section_title, [(text, page_no), ...]), ...]。

    没有标题时，整个文档视为一个默认 section。
    """
    sections: List[tuple[str, List[tuple[str, int]]]] = []
    current_title = doc.source.removesuffix('.pdf').replace('_',' ')
    current_lines: List[tuple[str, int]] = []

    for page in doc.pages:
        if current_lines:
            sections.append((current_title, current_lines))
        current_lines = []
        if not page.text.strip():
            continue
        known={re.sub(r'\s+','',t).lower() for t in page.headings}
        for line in page.text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if _looks_like_heading(stripped) or re.sub(r'\s+','',stripped).lower() in known:
                if current_lines or current_title:
                    sections.append((current_title, current_lines))
                current_title = stripped
                current_lines = [(stripped, page.page_no)]
            else:
                current_lines.append((stripped, page.page_no))

    if current_lines or current_title:
        sections.append((current_title, current_lines))
    if not sections:
        sections.append(("", []))
    return sections


def _pack_sentences(
    sentences: List[tuple[str, int]],
    section: str,
    source: str,
    chunk_size: int,
    overlap: int,
    max_chunk_size: int,
    start_index: int,
) -> List[Chunk]:
    """把句子流按目标大小打包成块，带重叠（块间共享尾部 overlap 字符）。"""
    chunks: List[Chunk] = []
    buf: List[str] = []
    buf_page = 0
    buf_len = 0

    def flush() -> None:
        nonlocal buf, buf_page, buf_len
        if not buf:
            return
        text = "\n".join(buf).strip()
        if text:
            chunks.append(Chunk(
                chunk_id="",
                text=text,
                source=source,
                page_no=buf_page,
                section=section,
                char_len=len(text),
            ))
        buf, buf_page, buf_len = [], 0, 0

    for s, pno in sentences:
        if buf and pno != buf_page:
            flush()
        # Split very long OCR lines without truncating or dropping the tail.
        safe_size = min(chunk_size, max_chunk_size - max(overlap, 0) - 1)
        if len(s) > safe_size:
            flush()
            for offset in range(0, len(s), safe_size):
                buf_page = pno
                buf = [s[offset:offset + safe_size]]
                buf_len = len(buf[0])
                flush()
            continue
        if buf_len > 0 and buf_len + len(s) + 1 > safe_size:
            flush()
        if not buf:
            buf_page = pno
        buf.append(s)
        buf_len += len(s) + 1

    flush()

    # 重排：块间重叠 —— 把前一块末尾 overlap 字符拼到后一块开头
    overlapped: List[Chunk] = []
    for ch in chunks:
        ch.chunk_id = f"{source}#{start_index + len(overlapped)}"
        overlapped.append(ch)

    if overlap <= 0 or len(chunks) <= 1:
        return overlapped

    result: List[Chunk] = []
    for i, ch in enumerate(overlapped):
        prefix = ""
        if i > 0 and overlapped[i - 1].page_no == ch.page_no:
            prev_text = overlapped[i - 1].text
            prefix = prev_text[-overlap:] if len(prev_text) > overlap else prev_text
        text = (prefix + "\n" + ch.text).strip() if prefix else ch.text
        ch.text = text
        ch.char_len = len(text)
        result.append(ch)

    return result


def split_document(doc: Document, cfg: Config, tokenizer=None, max_tokens=None) -> List[Chunk]:
    """把一份文档切分为若干 Chunk。"""
    all_chunks: List[Chunk] = []
    sections = _extract_sections(doc)
    idx = 0
    for section, lines in sections:
        # 句子级切分（保留原页码）
        sentences: List[tuple[str, int]] = []
        for text, pno in lines:
            for s in split_sentences(text):
                sentences.append((s, pno))
        chunks = _pack_sentences(
            sentences, section, doc.source,
            cfg.chunk_size, cfg.chunk_overlap, cfg.max_chunk_size,
            start_index=idx,
        )
        all_chunks.extend(chunks)
        idx += len(chunks)

    if tokenizer is not None:
        all_chunks = bound_embedding_tokens(all_chunks,tokenizer,max_tokens or cfg.embedding_max_tokens)
    # 补齐 chunk_id（含源文档，保证全局唯一）
    for i, ch in enumerate(all_chunks):
        ch.chunk_id = f"{doc.source}#{i}"
    return all_chunks


def bound_embedding_tokens(chunks,tokenizer,max_tokens):
    """Split before embedding; include special tokens, preserve every character.

    Character targets are only a layout preference. The actual encoder's
    tokenizer is the authoritative input budget.
    """
    if max_tokens<8:raise ValueError('embedding token budget is too small')
    result=[]
    def length(text):return len(tokenizer.encode(text,add_special_tokens=True))
    for chunk in chunks:
        remaining=chunk.text
        while remaining:
            if length(remaining)<=max_tokens:
                cut=len(remaining)
            else:
                low,high=1,len(remaining)
                while low<high:
                    mid=(low+high+1)//2
                    if length(remaining[:mid])<=max_tokens:low=mid
                    else:high=mid-1
                cut=low
                # Prefer a natural boundary, but never truncate or drop a tail.
                boundaries=[m.end() for m in re.finditer(r'[。！？；\n]',remaining[:cut])]
                if boundaries and boundaries[-1]>=cut*.65:cut=boundaries[-1]
            text=remaining[:cut];remaining=remaining[cut:]
            if text.strip():
                result.append(dataclasses.replace(chunk,text=text,char_len=len(text),token_len=length(text)))
    return result
