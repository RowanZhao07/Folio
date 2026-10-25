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
import hashlib
import logging
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)


def extract_page_text(page) -> str:
    """Respect clear column gutters on landscape manuals; preserve every text block."""
    blocks = [b for b in page.get_text("blocks") if b[6] == 0 and b[4].strip()]
    if page.rect.width < page.rect.height * 1.2:
        return page.get_text("text") or ""
    width = page.rect.width
    # Ignore tiny captions and spanning titles when finding vertical gutters.
    intervals = sorted((b[0], b[2]) for b in blocks if width*.1 < b[2]-b[0] < width*.48)
    merged = []
    for left, right in intervals:
        if merged and left <= merged[-1][1] + width*.012:
            merged[-1][1] = max(merged[-1][1], right)
        else:
            merged.append([left,right])
    if not 2 <= len(merged) <= 4:
        return page.get_text("text",sort=True) or ""
    # A diagram beside its instructions is not a pair of text columns. Require
    # at least two aligned body rows on either side of a proposed gutter.
    if len(merged)==2:
        midpoint=(merged[0][1]+merged[1][0])/2
        left=[b for b in blocks if b[2]<midpoint and b[3]<page.rect.height*.94]
        right=[b for b in blocks if b[0]>midpoint and b[3]<page.rect.height*.94]
        aligned=sum(any(abs((a[1]+a[3]-b[1]-b[3])/2)<25 for b in right) for a in left)
        if aligned<2:return page.get_text('text',sort=True) or ''
    boundaries = [(a[1]+b[0])/2 for a,b in zip(merged,merged[1:])]
    def key(block):
        if block[2]-block[0] > width*.65:
            return (-1, block[1])
        column = sum(block[0] > boundary for boundary in boundaries)
        return (column, block[1])
    return "\n".join(b[4].strip() for b in sorted(blocks,key=key))


@dataclasses.dataclass
class PageText:
    """单页抽取结果。"""
    page_no: int            # 1-based 页码
    text: str
    num_images: int = 0     # 该页嵌入图片数
    width: float = 0.0
    height: float = 0.0
    headings: list[str] = dataclasses.field(default_factory=list)
    ocr_regions: list[list[float]] = dataclasses.field(default_factory=list)


def textless_regions(page):
    """Find substantial raster or vector panels without native text.

    Some PDFs mix native text on one side and outlined/scanned text on the
    other. A page-level 'has text' check alone loses that second panel.
    """
    import pymupdf
    blocks=[b for b in page.get_text('blocks') if b[6]==0 and b[4].strip()]
    if sum(len(b[4].strip()) for b in blocks)<10:return []
    def native(rect):
        return sum(len(b[4].strip()) for b in blocks if
            (rect & pymupdf.Rect(b[:4])).get_area()/max(1,pymupdf.Rect(b[:4]).get_area())>.5)
    regions=[]
    # Facing-page layouts also occur with outlined (vector) text rather than
    # an embedded bitmap. Preserve each half's native text independently.
    if page.rect.width>page.rect.height*1.35:
        middle=page.rect.width/2
        halves=[pymupdf.Rect(0,0,middle,page.rect.height),pymupdf.Rect(middle,0,page.rect.width,page.rect.height)]
        counts=[native(rect) for rect in halves]
        for n,rect in enumerate(halves):
            if counts[n]<20 and counts[1-n]>40:regions.append(rect)
    for info in page.get_image_info():
        rect=pymupdf.Rect(info['bbox']) & page.rect
        if rect.get_area()>=page.rect.get_area()*.18 and native(rect)<40:
            if not any(existing.contains(rect) for existing in regions):regions.append(rect)
    return [[round(v,2) for v in rect] for rect in regions if not rect.is_empty]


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
        import pymupdf as fitz
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "缺少依赖 PyMuPDF，请执行：pip install pymupdf"
        ) from e

    doc = fitz.open(str(path))
    pages: List[PageText] = []
    try:
        for i, page in enumerate(doc):
            text = extract_page_text(page)
            images = page.get_images(full=True)
            rect = page.rect
            pages.append(PageText(
                page_no=i + 1,
                text=text.strip(),
                num_images=len(images),
                width=rect.width,
                height=rect.height,
                ocr_regions=textless_regions(page),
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
        import pymupdf as fitz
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


def render_page_cached(source_name: str, page_no: int, data_dir: Path, cache_dir: Path, dpi: int = 110) -> Optional[Path]:
    """渲染源文档某页为 PNG，带磁盘缓存（避免重复渲染）。

    缓存命名：<cache_dir>/page_images/<source>#p<page_no>.png
    用于 Task 4 图文问答：把检索命中的章节页码渲染成手册原图展示。
    """
    src = data_dir / source_name
    if not src.exists():
        logger.warning("渲染页面失败：找不到源文档 %s", src)
        return None
    stat = src.stat()
    fingerprint = hashlib.sha256(f'{stat.st_size}:{stat.st_mtime_ns}:{dpi}'.encode()).hexdigest()[:16]
    out = cache_dir / "page_images" / f"{source_name}#p{page_no}-{fingerprint}.png"
    if out.exists():
        return out
    return render_page_to_png(src, page_no, out, dpi=dpi)
