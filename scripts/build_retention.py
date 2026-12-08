# -*- coding: utf-8 -*-
"""构建 100–150 题的保留集（retention set），用于每次改动的 A/B 对比。

组成：
- 从 test.jsonl 分层抽样（feature/procedure/constraint/troubleshooting）；
- 15 道产品概述题（每个手册一道）；
- 8 道模糊指代/资料不足题；
- 5 道多轮追问（带 history）。

输出：data/benchmarks/retention-v1.jsonl
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT / "data" / "benchmarks" / "folio-v1" / "test.jsonl"
OUT = ROOT / "data" / "benchmarks" / "retention-v1.jsonl"
MANUALS = ROOT / "data" / "manuals"


def read_jsonl(path: Path):
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def product_name(source: str) -> str:
    return source.removesuffix(".pdf").replace("_", " ")


def main() -> int:
    rows = read_jsonl(TEST)
    random.Random(42).shuffle(rows)
    quota = {"feature": 45, "procedure": 35, "constraint": 8, "troubleshooting": 7}
    buckets = defaultdict(list)
    for row in rows:
        buckets[row.get("category")].append(row)

    selected = []
    for category, count in quota.items():
        selected.extend(buckets[category][:count])
    for index, row in enumerate(selected):
        row = dict(row)
        row["eval_category"] = row.get("category")
        row["eval_index"] = index + 1
        selected[index] = row

    sources = sorted({path.name for path in MANUALS.glob("*.pdf")})
    overviews = []
    for source in sources[:15]:
        name = product_name(source)
        overviews.append({
            "id": f"ov-{len(overviews)+1:02d}",
            "question": f"请向我介绍一下{name}",
            "source": source,
            "eval_category": "overview",
            "expected_status": "generated",
            "reference_answer": "",
            "reference_pages": [],
            "keywords": [],
        })

    ambiguity = [
        ("这玩意儿是干嘛用的", "ambiguous"),
        ("这个怎么用", "ambiguous"),
        ("它能连手机吗", "ambiguous"),
        ("给我讲讲这个产品", "ambiguous"),
        ("量子纠缠红烧肉", "conversational"),
        ("这产品能穿越时空吗", "conversational"),
        ("帮忙写一首关于相机的诗", "conversational"),
        ("今天的天气怎么样", "conversational"),
    ]
    ambiguous = [{
        "id": f"amb-{i+1:02d}", "question": q, "source": None,
        "eval_category": kind,
        "expected_status": "clarification" if kind == "ambiguous" else "conversational",
        "reference_answer": "", "reference_pages": [], "keywords": [],
    } for i, (q, kind) in enumerate(ambiguity)]

    followups = []
    for index, row in enumerate(buckets["procedure"][35:40]):
        followups.append({
            "id": f"mt-{index+1:02d}",
            "question": "那操作时需要注意什么？",
            "history": [
                {"role": "user", "content": row["question"]},
                {"role": "assistant", "content": row.get("reference_answer", "")[:200]},
            ],
            "source": row.get("source"),
            "eval_category": "multi_turn",
            "expected_status": "generated",
            "reference_answer": row.get("reference_answer", ""),
            "reference_pages": row.get("reference_pages", []),
            "keywords": row.get("keywords", []),
        })

    retention = selected + overviews + ambiguous + followups
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as handle:
        for row in retention:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"保留集 {len(retention)} 题 → {OUT}")
    print("分布：", {kind: sum(1 for r in retention if r.get('eval_category') == kind)
                     for kind in sorted({r.get('eval_category') for r in retention})})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
