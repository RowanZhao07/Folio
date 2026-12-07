"""低置信意图样本与人工纠正的回收（方案 C 的数据闭环）。

- `record`：把非正则来源、且置信度偏低的判定追加到 `runtime/intent_feedback.jsonl`；
- `correct`：人工给出正确意图（写入 `corrected` 字段），供蒸馏小分类头使用；
- `load`：读取全部样本，`labelled` 只返回有纠正标签的（真正可信的训练数据）。
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FEEDBACK = ROOT / "runtime" / "intent_feedback.jsonl"
_LOCK = threading.Lock()
_SEEN: set[tuple[str, str]] = set()


def _append(entry: dict) -> dict:
    FEEDBACK.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK, open(FEEDBACK, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def record(question: str, result, corrected: str | None = None, note: str = "") -> dict:
    """记录一条判定；低置信/人工纠正都会落到同一个文件。"""
    data = result.as_dict() if hasattr(result, "as_dict") else dict(result)
    key = ((question or "").strip(), str(data.get("intent")))
    with _LOCK:
        duplicate = key in _SEEN
        _SEEN.add(key)
    if duplicate and not corrected:
        return {}
    entry = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "question": (question or "").strip(),
        "predicted": data.get("intent"),
        "confidence": data.get("confidence"),
        "source": data.get("source"),
        "scores": data.get("scores") or {},
        "corrected": corrected,
        "note": note,
    }
    return _append(entry)


def correct(index: int, intent: str, note: str = "") -> dict:
    """给第 index 条（0 起）打人工纠正标签。"""
    rows = load()
    if not 0 <= index < len(rows):
        raise IndexError(f"只有 {len(rows)} 条样本")
    rows[index]["corrected"] = intent
    rows[index]["note"] = note or rows[index].get("note", "")
    FEEDBACK.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK, open(FEEDBACK, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows[index]


def load(path: Path | None = None) -> list[dict]:
    path = path or FEEDBACK
    if not path.exists():
        return []
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return rows


def labelled(path: Path | None = None) -> list[dict]:
    """只返回有人工纠正标签的样本。"""
    return [row for row in load(path) if row.get("corrected")]


def summary(path: Path | None = None) -> dict:
    rows = load(path)
    pending = [i for i, row in enumerate(rows) if not row.get("corrected")]
    return {"total": len(rows), "labelled": len(rows) - len(pending),
            "pending": len(pending), "pending_indexes": pending[:20],
            "path": str(path or FEEDBACK)}
