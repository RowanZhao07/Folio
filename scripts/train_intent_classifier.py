# -*- coding: utf-8 -*-
"""蒸馏 6 层小意图分类头（方案 C）。

数据来源：
1. `intent_router.PROTOTYPES`（人工原型，金标）；
2. `runtime/intent_feedback.jsonl` 中带 `corrected` 的人工纠正（金标）；
3. 基准问题（`data/qa/compose_train.jsonl`）的口语变体：正则能判的作为金标，
   否则用 bge 原型路由的高置信结果作为银标。

输出：`models/intent-classifier.pt`（state_dict + labels + 验证准确率）。
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.intent_router import INTENTS, PROTOTYPES, IntentRouter, build_classifier, _regex_intent  # noqa: E402


def read_jsonl(path: Path):
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def collect(embed, limit_benchmark=400):
    rows = []                       # (text, label, source)
    for intent in INTENTS:
        for text in PROTOTYPES[intent]:
            rows.append((text, intent, "prototype"))

    try:
        from src.intent_feedback import labelled
        for row in labelled():
            if row.get("corrected") in INTENTS:
                rows.append((row["question"], row["corrected"], "feedback"))
    except Exception:
        pass

    try:
        from train_compose_lora import spoken_variant
        router = IntentRouter(embed=embed)
        benchmark = read_jsonl(ROOT / "data/qa/compose_train.jsonl")[:limit_benchmark]
        for item in benchmark:
            question = spoken_variant(item.get("question", ""))
            if not question:
                continue
            rule = _regex_intent(question)
            if rule:
                rows.append((question, rule, "benchmark-regex"))
                continue
            classified, _ = router._embed_classify(question)
            if classified is not None and classified.confidence >= 0.60:
                rows.append((question, classified.intent, "benchmark-embedding"))
    except Exception as exc:
        print(f"跳过基准扩展：{exc}")

    # 去重（同一文本只保留第一个标签）
    seen, unique = set(), []
    for text, label, source in rows:
        key = (text.strip(), label)
        if text.strip() and key not in seen:
            seen.add(key)
            unique.append((text.strip(), label, source))
    return unique


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "models" / "intent-classifier.pt")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--limit-benchmark", type=int, default=400)
    args = parser.parse_args()
    if args.out.suffix.lower() == '.npz':
        parser.error('--out must name the PyTorch checkpoint, e.g. classifier.pt')

    import torch
    from torch import nn
    from src.dense import DenseRetriever

    dense = DenseRetriever("BAAI/bge-small-zh-v1.5", store="numpy")
    embed = dense.embed
    rows = collect(embed, args.limit_benchmark)
    print(f"样本 {len(rows)} 条；来源：", {source: sum(1 for r in rows if r[2] == source) for source in {r[2] for r in rows}})

    texts = [r[0] for r in rows]
    labels = [INTENTS.index(r[1]) for r in rows]
    vectors = embed(texts, False)
    print("向量", vectors.shape)

    order = list(range(len(rows)))
    random.Random(42).shuffle(order)
    cut = max(1, int(len(order) * 0.8))
    train_idx, val_idx = order[:cut], order[cut:]
    x = torch.tensor(vectors, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.long)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_classifier(vectors.shape[1]).to(device)
    counts = torch.bincount(y, minlength=len(INTENTS)).float()
    weights = (counts.sum() / (counts.clamp(min=1) * len(INTENTS))).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)

    train_x, train_y = x[train_idx].to(device), y[train_idx].to(device)
    val_x, val_y = x[val_idx].to(device), y[val_idx].to(device)
    started = time.time()
    for epoch in range(args.epochs):
        model.train()
        permutation = torch.randperm(len(train_x), device=device)
        total = 0.0
        for start in range(0, len(train_x), args.batch):
            batch = permutation[start:start + args.batch]
            optimizer.zero_grad()
            loss = criterion(model(train_x[batch]), train_y[batch])
            loss.backward()
            optimizer.step()
            total += float(loss) * len(batch)
        if (epoch + 1) % 10 == 0 or epoch == args.epochs - 1:
            model.eval()
            with torch.inference_mode():
                train_acc = float((model(train_x).argmax(-1) == train_y).float().mean())
                val_acc = float((model(val_x).argmax(-1) == val_y).float().mean()) if len(val_x) else 0.0
            print(f"epoch {epoch + 1:3d} loss {total / len(train_x):.3f} train_acc {train_acc:.3f} val_acc {val_acc:.3f}")

    model.eval()
    with torch.inference_mode():
        val_acc = float((model(val_x).argmax(-1) == val_y).float().mean()) if len(val_x) else 0.0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "labels": list(INTENTS), "input_dim": int(vectors.shape[1]),
        "hidden": list((256, 128, 64, 32, 16)), "val_acc": round(val_acc, 4),
        "samples": len(rows), "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }, args.out)
    import numpy as np
    np.savez(args.out.with_suffix('.npz'), checkpoint_sha256=sha256(args.out.read_bytes()).hexdigest(),
             labels=INTENTS, **{k: v.cpu().numpy() for k, v in model.state_dict().items()})
    print(f"完成：{args.out}（val_acc={val_acc:.3f}，{time.time() - started:.0f}s）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
