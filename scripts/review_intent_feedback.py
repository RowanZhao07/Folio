# -*- coding: utf-8 -*-
"""查看 / 纠正低置信意图样本（方案 C 的数据回收）。

用法：
    python scripts/review_intent_feedback.py            # 列出待纠正样本
    python scripts/review_intent_feedback.py --id 3 --intent overview --note "口语概述"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    from src.intent_feedback import correct, load, summary
    from src.intent_router import INTENTS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", type=int, help="样本序号（0 起，见列表）")
    parser.add_argument("--intent", choices=list(INTENTS), help="人工纠正后的意图")
    parser.add_argument("--note", default="", help="备注")
    parser.add_argument("--limit", type=int, default=30)
    args = parser.parse_args()

    if args.id is not None and args.intent:
        row = correct(args.id, args.intent, args.note)
        print(f"已纠正 #{args.id} → {args.intent}：{row['question']}")
        return 0

    info = summary()
    print(f"样本 {info['total']} 条，已纠正 {info['labelled']} 条，待纠正 {info['pending']} 条")
    print(f"文件：{info['path']}\n")
    rows = load()
    pending = [i for i, row in enumerate(rows) if not row.get("corrected")]
    for index in pending[: args.limit]:
        row = rows[index]
        scores = row.get("scores") or {}
        top = sorted(scores.items(), key=lambda item: -item[1])[:2]
        print(f"#{index:<3} {row.get('predicted'):<14} {row.get('confidence')} "
              f"{row.get('source'):<9} {row['question'][:48]}  {top}")
    if not pending:
        print("没有待纠正样本。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
