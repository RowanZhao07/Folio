# -*- coding: utf-8 -*-
"""OCR（文字识别）：对无可提取文字层的 PDF（扫描件/文字转曲）逐页识别。

对应课程任务一：“对于没有可直接提取文字的页面，采用文字识别等适当方法完成解析，
并检查结果。”

实现：PyMuPDF 把页面渲染成高分辨率位图 → RapidOCR(ONNX) 逐页识别中文/英文 →
按识别框的阅读顺序拼接成页文本，回填到 Document，供后续切分与建库。
"""
from __future__ import annotations

import logging
import hashlib
import json
import re
import statistics
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

from .loader import Document, PageText

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _get_engine():
    """惰性加载 RapidOCR 引擎（首次调用较慢，之后复用）。"""
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "缺少依赖 rapidocr-onnxruntime，请执行：pip install rapidocr-onnxruntime"
        ) from e
    # RapidOCR 1.2.x does not expose ORT thread options. Limit its three
    # independent pools during construction to avoid oversubscribing laptop CPUs.
    # This adapter restores the module immediately and never edits site-packages.
    from rapidocr_onnxruntime import utils
    factory = utils.SessionOptions
    def options():
        value = factory()
        value.intra_op_num_threads = 4
        value.inter_op_num_threads = 1
        value.add_session_config_entry("session.intra_op.allow_spinning", "0")
        return value
    utils.SessionOptions = options
    try:
        return RapidOCR()
    finally:
        utils.SessionOptions = factory


def reading_order(records):
    """Recursive whitespace cuts: columns first, then separated rows/panels.

    Coordinates belong to OCR, not to a particular manual or question. Every
    recognized box is emitted once, including captions and numbered steps.
    """
    boxes=[]
    for box,text,score in records:
        if str(text).strip():
            xs=[p[0] for p in box];ys=[p[1] for p in box]
            boxes.append((min(xs),min(ys),max(xs),max(ys),str(text).strip()))
    def order(items,depth=0):
        if len(items)<3 or depth>14:return sorted(items,key=lambda b:(b[1],b[0]))
        h=statistics.median(b[3]-b[1] for b in items)
        for axis,threshold in [(0,max(h*.9,(max(b[2] for b in items)-min(b[0] for b in items))*.025)),(1,h*.75)]:
            intervals=sorted((b[axis],b[axis+2]) for b in items);right=intervals[0][1];gaps=[]
            for start,end in intervals[1:]:
                if start-right>threshold:gaps.append((start-right,(start+right)/2))
                right=max(right,end)
            if gaps:
                _,cut=max(gaps);left=[b for b in items if b[axis]<cut];right=[b for b in items if b[axis]>=cut]
                return order(left,depth+1)+order(right,depth+1)
        return sorted(items,key=lambda b:(round(b[1]/max(h*.7,1)),b[0]))
    return order(boxes)

def ocr_layout(img,engine):
    result,_=engine(img)
    boxes=reading_order(result or [])
    heights=[b[3]-b[1] for b in boxes if len(b[4])>8]
    body=statistics.median(heights) if heights else 20
    headings=[b[4] for b in boxes if 2<=len(b[4])<=35 and b[3]-b[1]>=body*1.18
              and not re.match(r'^\d',b[4]) and not re.search(r'[，。；]',b[4])]
    lines=[re.sub(r'^(\d{1,2})(?=[\u4e00-\u9fff])',r'\1 ',b[4]) for b in boxes]
    return '\n'.join(lines),headings

def ocr_image(img: "numpy.ndarray", engine) -> str:
    """对单张图像 OCR，返回按阅读顺序拼接的文本。"""
    return ocr_layout(img,engine)[0]


def ocr_document(doc: Document, dpi: int = 200, cache_dir: Optional[Path] = None) -> Document:
    """对无文字层的 Document 逐页 OCR，返回带文本的新 Document。"""
    try:
        import pymupdf as fitz
        import numpy as np
    except ImportError as e:  # pragma: no cover
        raise ImportError("缺少依赖 PyMuPDF / numpy") from e

    engine = None
    pages: List[PageText] = []
    pdf = fitz.open(str(doc.path))
    try:
        for page in pdf:
            existing = doc.pages[page.number]
            if len(existing.text.strip()) >= 10:
                pages.append(existing)
                continue
            stat = doc.path.stat()
            layout_version=':xycut-v1' if page.rect.width>page.rect.height*1.2 else ''
            key = hashlib.sha256(f"{doc.source}:{stat.st_size}:{stat.st_mtime_ns}:{page.number}:{dpi}{layout_version}".encode()).hexdigest()
            cache = cache_dir / f"{key}.json" if cache_dir else None
            if cache and cache.exists():
                cached = json.loads(cache.read_text(encoding="utf-8"));text=cached['text']
                pages.append(PageText(page_no=page.number+1,text=text,num_images=existing.num_images,width=page.rect.width,height=page.rect.height,headings=cached.get('headings',[])))
                continue
            if engine is None:
                engine = _get_engine()
            pix = page.get_pixmap(dpi=dpi)
            # pix.samples -> bytes；转为 RGB numpy 数组
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            if pix.n == 4:  # RGBA → RGB
                img = img[:, :, :3]
            text,headings = ocr_layout(img, engine)
            if cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(json.dumps({"text":text,"headings":headings},ensure_ascii=False),encoding="utf-8")
            pages.append(PageText(
                page_no=page.number + 1,
                text=text.strip(),
                num_images=0,
                width=page.rect.width,
                height=page.rect.height,
                headings=headings,
            ))
            logger.info("  OCR 第 %d/%d 页（%d 字）", page.number + 1, pdf.page_count, len(text))
    finally:
        pdf.close()

    return Document(source=doc.source, path=doc.path, pages=pages)
