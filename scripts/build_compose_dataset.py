# -*- coding: utf-8 -*-
"""用 DeepSeek 生成「理解器/合成」训练集（并行版）。

输入：基准问题（data/benchmarks/folio-v1/*.jsonl）+ 已跑过的检索 trace（含证据单元）
输出：data/qa/compose_{train,val}.jsonl，每条含 question / units / answer。

训练脚本会用同一个 compose_prompt() 还原输入，保证训练与推理一致。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from tempfile import TemporaryDirectory
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.grounding import COMPOSE_SYSTEM, anchor_check, compose_prompt, echo_check, parse_draft, prepare_units  # noqa: E402

DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"


def read_jsonl(path: Path):
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_traces(path: Path) -> dict:
    out = {}
    for row in read_jsonl(path):
        units = (row.get("diagnostics") or {}).get("units") or []
        if units:
            out[row["id"]] = units
    return out


def call_deepseek(system: str, user: str, model: str, api_key: str, timeout: float = 120.0) -> str:
    import httpx
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": 0.2,
        "thinking": {"type": "disabled"},
        "max_tokens": 700,
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(DEEPSEEK_URL, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
        choice = data["choices"][0]
        if choice.get("finish_reason") != "stop":
            raise ValueError("教师答案未完整生成")
        return choice["message"]["content"].strip(), data.get("model")


def process(row, units, model, api_key):
    question = row.get("question", "").strip()
    if not question or not units:
        return None
    units = prepare_units(question, [{**u, 'source': u.get('source') or row.get('source', '')} for u in units])
    prompt = compose_prompt(question, units, question)
    try:
        answer, served_model = call_deepseek(COMPOSE_SYSTEM, prompt, model, api_key)
    except Exception as exc:
        return {"error": str(exc)}
    claims, errors = parse_draft(answer, units)
    cited = {i for c in claims for i in c['units']}
    if (not claims or errors or any(u['mandatory'] and u['id'] not in cited for u in units)
            or echo_check(claims, question) or anchor_check(claims, units)):
        return None
    return {
        "id": row.get("id"), "question": question, "source": row.get("source"),
        "units": units, "answer": answer, "reference_answer": row.get("reference_answer", ""),
        "group_id": row["group_id"], "teacher_requested": model, "teacher_returned": served_model,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="DeepSeek 合成训练集（并行）")
    parser.add_argument("--traces", type=Path,
                        default=ROOT / "runtime/benchmark-v1/train-traces/results.jsonl")
    parser.add_argument("--benchmark", type=Path,
                        default=ROOT / "data/benchmarks/folio-v1/train.jsonl")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data/qa")
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--limit", type=int, default=800)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    traces = load_traces(args.traces)
    rows = [r for r in read_jsonl(args.benchmark) if r.get("id") in traces][: args.limit]
    if not rows or any(r.get("split") != "train" or not r.get("group_id") for r in rows):
        parser.error("需要带 group_id 的 train 分区问题和对应轨迹。")
    print(f"待处理 {len(rows)} 条（带检索轨迹）")

    api_key = os.getenv("DEEPSEEK_API_KEY", "")
    if not api_key:
        print("缺少 DEEPSEEK_API_KEY")
        return 1

    results = []
    failed = 0
    started = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process, r, traces[r["id"]], args.model, api_key): r for r in rows}
        for future in as_completed(futures):
            record = future.result()
            if record and "error" not in record:
                results.append(record)
            elif record:
                failed += 1
            if record and "error" not in record and len(results) % 20 == 0:
                print(f"  {len(results)} 条，用时 {time.time() - started:.0f}s")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    groups = sorted({r["group_id"] for r in results}, key=lambda g: hashlib.sha256(g.encode()).digest())
    if len(groups) < 2:
        print(f"只有 {len(groups)} 个可用组，无法建立独立验证集。教师调用失败 {failed} 条。")
        return 1
    validation = set(groups[:max(1, len(groups)//5)])
    with TemporaryDirectory(dir=args.out_dir) as staging:
        dataset = Path(staging) / "dataset"
        dataset.mkdir()
        with (dataset / "compose_train.jsonl").open("w", encoding="utf-8") as ft, (
                dataset / "compose_val.jsonl").open("w", encoding="utf-8") as fv:
            for record in sorted(results, key=lambda r: r["id"]):
                target = fv if record["group_id"] in validation else ft
                target.write(json.dumps(record, ensure_ascii=False) + "\n")
        output = args.out_dir / (time.strftime("compose-%Y%m%d-%H%M%S-") + Path(staging).name)
        dataset.rename(output)
    print(f"完成：{len(results)}/{len(rows)} 条 → {output}，教师调用失败 {failed} 条（用时 {time.time() - started:.0f}s）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
