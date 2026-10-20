# -*- coding: utf-8 -*-
"""文档加载（Task 1：加载 → 切分 → 嵌入 → 存储 的第一步）。

使用 PyMuPDF 提取 PDF 的：
    - 逐页文本（保留页码）
    - 图片关联（每页嵌入图片数 + 渲染页面缩略图，供图文问答 Task 4 使用）

对“无可提取文字层”的 PDF（纯扫描/转曲），本模块记录 warning，
后续由 OCR（文字识别）步骤处理（见指导书任务要求 1.1）。
"""
from __future__ import annotations

import dataclasses
import logging
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class PageText:
    """单页抽取结果。"""
    page_no: int            # 1-based 页码
    text: str
    num_images: int = 0     # 该页嵌入图片数
    width: float = 0.0
    height: float = 0.0


@dataclasses.dataclass
class Document:
    """一份产品手册的抽取结果。"""
    source: str             # 文件名
    path: Path
    pages: List[PageText]

    @property
    def text(self) -> str:
        return "\n\n".join(p.text for p in self.pages if p.text.strip())

    @property
    def total_images(self) -> int:
        return sum(p.num_images for p in self.pages)

    @property
    def has_text_layer(self) -> bool:
        return len(self.text.strip()) > 0


def load_pdf(path: Path, min_text_len: int = 10) -> Document:
    """用 PyMuPDF 加载单个 PDF，返回 Document。

    Raises:
        ImportError: 未安装 PyMuPDF（pip install pymupdf）
    """
    try:
        import fitz  # PyMuPDF
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "缺少依赖 PyMuPDF，请执行：pip install pymupdf"
        ) from e

    doc = fitz.open(str(path))
    pages: List[PageText] = []
    try:
        for i, page in enumerate(doc):
            text = page.get_text("text") or ""
            images = page.get_images(full=True)
            rect = page.rect
            pages.append(PageText(
                page_no=i + 1,
                text=text.strip(),
                num_images=len(images),
                width=rect.width,
                height=rect.height,
            ))
    finally:
        doc.close()

    d = Document(source=path.name, path=path, pages=pages)
    if not d.has_text_layer:
        logger.warning(
            "[%s] 无可提取文字层（可能是扫描件或文字已转曲），需要 OCR 处理。",
            path.name,
        )
    return d


def render_page_to_png(path: Path, page_no: int, out_path: Path, dpi: int = 120) -> Optional[Path]:
    """把指定页渲染为 PNG（用于图文问答展示手册原图）。"""
    try:
        import fitz
    except ImportError:  # pragma: no cover
        return None
    doc = fitz.open(str(path))
    try:
        if page_no < 1 or page_no > doc.page_count:
            return None
        pix = doc[page_no - 1].get_pixmap(dpi=dpi)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pix.save(str(out_path))
        return out_path
    finally:
        doc.close()
