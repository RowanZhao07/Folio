# -*- coding: utf-8 -*-
"""为每本手册生成可追溯的 Manual Manifest（身份 / 能力 / 限制 / 章节）。

每条记录都带 page/section，供概述骨架与检索直接引用，不引入模型自由编写的内容。
输出：data/manifests/<source_stem>.json
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.indexer import BM25Index

OUT = ROOT / "data" / "manifests"


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[。！？])", text or "") if len(s.strip()) >= 12]


def first_sentences(text, count=2):
    picked = sentences(text)[:count]
    return "".join(picked).strip()


def main() -> int:
    cfg = load_config()
    index = BM25Index.load(cfg.index_dir / "bm25_index.pkl")
    by_source = defaultdict(list)
    for chunk in index.chunks:
        by_source[chunk.source].append(chunk)

    OUT.mkdir(parents=True, exist_ok=True)
    built = 0
    curated_path = OUT / 'curated.json'
    curated = json.loads(curated_path.read_text(encoding='utf-8')) if curated_path.exists() else {}
    caps_path = OUT / 'curated_capabilities.json'
    curated_caps = json.loads(caps_path.read_text(encoding='utf-8')) if caps_path.exists() else {}
    banned = re.compile(r"版权|所有权|Copyright|版权所有|注册商标|未经.*授权|"
                        r"感谢您选择|为了您使用方便|请您在使用之前|免责声明|阅读提示|文档资料|教学视频|售后服务|目录")
    descriptive = re.compile(r"是|采用|支持|配备|搭载|拥有|提供|能够|用于")
    for source, chunks in sorted(by_source.items()):
        chunks.sort(key=lambda c: (c.page_no or 0, c.chunk_id))

        def usable(chunk):
            text = chunk.text or ""
            return bool(text) and not banned.search(text) and bool(descriptive.search(text))

        # 章节标题优先：只认真正像“产品概述”的短标题，且位于手册前部；
        overview_like = [c for c in chunks
                         if re.fullmatch(r"(?:产品概述|产品简介|产品介绍|概述|简介|关于本产品|了解(?:本)?产品)",
                                         (c.section or "").strip())
                         and (c.page_no or 99) <= 6
                         and len(c.text or "") >= 30 and "。" in c.text and usable(c)]
        identity_chunk = (overview_like or [None])[0]

        capability_sections = {}
        for chunk in chunks:
            section = chunk.section or ""
            if not re.search(r"功能|特点|亮点|特色|使用|操作", section):
                continue
            if re.search(r"部件|外观|参数|规格|配件|清单|目录|按键|指示灯", section):
                continue
            if section and section not in capability_sections and "。" in (chunk.text or ""):
                capability_sections[section] = chunk
        capabilities = [
            {"name": section, "text": first_sentences(chunk.text, 1),
             "page": chunk.page_no, "section": section}
            for section, chunk in list(capability_sections.items())[:6]
        ]

        limitations = []
        for chunk in chunks:
            for sentence in sentences(chunk.text):
                if re.search(r"注意|禁止|请勿|仅支持|不得|不支持|限制|警告|务必", sentence):
                    limitations.append({"text": sentence, "page": chunk.page_no,
                                        "section": chunk.section or ""})
                    break
            if len(limitations) >= 6:
                break

        chapters, seen = [], set()
        for chunk in chunks:
            section = (chunk.section or "").strip()
            if len(section) >= 2 and section not in seen:
                seen.add(section)
                chapters.append({"title": section, "page": chunk.page_no})

        identity = curated.get(source.removesuffix('.pdf')) or (
            {"text": first_sentences(identity_chunk.text, 2),
             "page": identity_chunk.page_no,
             "section": identity_chunk.section or ""}
            if identity_chunk else {})
        if curated.get(source.removesuffix('.pdf')):
            identity = dict(identity, curated=True)
        manifest = {
            "source": source,
            "product": source.removesuffix(".pdf").replace("_", " "),
            "identity": identity,
            "capabilities": curated_caps.get(source.removesuffix('.pdf')) or capabilities,
            "limitations": limitations,
            "chapters": chapters,
        }
        target = OUT / (source.removesuffix(".pdf") + ".json")
        target.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        built += 1
        print(f"{source}: identity={bool(manifest['identity'])} caps={len(capabilities)} "
              f"limits={len(limitations)} chapters={len(chapters)}")
    print(f"完成 {built} 份 → {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
