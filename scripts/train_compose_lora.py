# -*- coding: utf-8 -*-
"""用教师答案对齐本地学生模型，按验证损失选择 LoRA 检查点。

数据：data/qa/compose_{train,val}.jsonl（由 build_compose_dataset.py 用 DeepSeek 生成）
默认基座：Qwen2.5-1.5B-Instruct，可通过 --base 指定其他本地权重。

用法：
    python scripts/train_compose_lora.py --dry-run
    python scripts/train_compose_lora.py --epochs 2 --merge
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.grounding import COMPOSE_SYSTEM, compose_prompt  # noqa: E402


def read_jsonl(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def independent_rows(train, val):
    """Exclude repeated questions, known split groups, sections and verbatim evidence."""
    def keys(row):
        values = {('question', row['question'].strip())}
        for field in ('id', 'group_id'):
            if row.get(field):
                values.add((field, row[field]))
        for unit in row['units']:
            if unit.get('section'):
                values.add(('section', row.get('source'), unit['section']))
            values.add(('text', unit['text'].strip()))
        return values

    seen = {key for row in train for key in keys(row)}
    return [row for row in val if keys(row).isdisjoint(seen)]


def build_messages(row: dict):
    prompt = compose_prompt(row["question"], row["units"], row["question"])
    return [
        {"role": "system", "content": COMPOSE_SYSTEM},
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": row["answer"]},
    ]


def spoken_variant(question):
    """Rewrite only the fixed benchmark scaffolding, preserving subject and constraints."""
    templates = [
        (r'(.+?)怎样(.+?)？请说明手册中的操作和必要条件。', r'我用的是\1，想问下“\2”具体怎么弄？要先准备什么？'),
        (r'(.+?)的“(.+?)”有什么作用或使用规则？', r'\1里的“\2”是干嘛的？用的时候有什么讲究？'),
        (r'(.+?)遇到“(.+?)”相关问题，手册要求怎样排查或处理？', r'我用\1碰到了“\2”，该从哪儿查起？'),
        (r'(.+?)关于“(.+?)”有哪些条件或注意事项？', r'用\1时，“\2”这块有什么条件、要留意什么？'),
    ]
    for pattern, replacement in templates:
        if re.fullmatch(pattern, question):
            return re.sub(pattern, replacement, question, count=1)
    return question


def encode_example(row, tokenizer, max_length):
    """Supervise the complete answer and EOS, or exclude the example explicitly."""
    messages = build_messages(row)
    prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    prefix = tokenizer(prompt, add_special_tokens=False)['input_ids']
    target = tokenizer(messages[-1]['content'], add_special_tokens=False)['input_ids']
    if not target or len(prefix) + len(target) + 1 > max_length:
        return None
    target.append(tokenizer.eos_token_id)
    return {'input_ids': prefix + target, 'attention_mask': [1] * (len(prefix) + len(target)),
            'labels': [-100] * len(prefix) + target}


def main() -> int:
    parser = argparse.ArgumentParser(description="LoRA 手册回答蒸馏与验证")
    parser.add_argument("--train", type=Path, default=ROOT / "data/qa/compose_train.jsonl")
    parser.add_argument("--val", type=Path, default=ROOT / "data/qa/compose_val.jsonl")
    parser.add_argument("--base", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=1536)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--spoken", action="store_true", help="训练时将交替样本的模板问法改为等义口语，保留原验证集")
    parser.add_argument("--merge", action="store_true", help="训练后合并 LoRA 并保存完整模型")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.out is None:
        args.out = ROOT / "models" / time.strftime("folio-compose-%Y%m%d-%H%M%S")
    if not args.dry_run and (args.out.exists() or (args.merge and args.out.with_name(args.out.name + "-merged").exists())):
        parser.error("输出目录已存在。请指定新的 --out。")
    train_rows = read_jsonl(args.train)
    val_rows = read_jsonl(args.val)
    independent = independent_rows(train_rows, val_rows)
    print(f"剔除与训练数据重叠的验证样本 {len(val_rows) - len(independent)} 条")
    val_rows = independent
    if args.limit:
        train_rows = random.Random(42).sample(train_rows, min(len(train_rows), args.limit))
    if args.spoken:
        train_rows = [{**r, 'question': spoken_variant(r['question'])} if i % 2 == 0 else r
                      for i, r in enumerate(train_rows)]
    print(f"训练 {len(train_rows)} 条，验证 {len(val_rows)} 条")
    import torch
    from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq,
                              EarlyStoppingCallback, Trainer, TrainingArguments, set_seed)
    from peft import LoraConfig, TaskType, get_peft_model

    torch.set_num_threads(4)
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"device={device} dtype={dtype}")

    train_ds, val_ds = (
        [item for row in rows if (item := encode_example(row, tokenizer, args.max_length)) is not None]
        for rows in (train_rows, val_rows)
    )
    print(f"完整监督样本：训练 {len(train_ds)}/{len(train_rows)}，验证 {len(val_ds)}/{len(val_rows)}")
    if not train_ds or not val_ds:
        parser.error("训练与验证均需要至少一条完整样本，请检查输入和 --max-length。")
    if args.dry_run:
        return 0

    model = AutoModelForCausalLM.from_pretrained(
        args.base, torch_dtype=dtype, low_cpu_mem_usage=True, attn_implementation="sdpa",
        local_files_only=True,
    ).to(device)
    lora = LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    training = TrainingArguments(
        output_dir=str(args.out), num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size, gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr, logging_steps=5, save_strategy="epoch", report_to=[],
        eval_strategy="epoch", per_device_eval_batch_size=1, prediction_loss_only=True,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        save_total_limit=2,
        bf16=(dtype == torch.bfloat16), fp16=(dtype == torch.float16 and device == "cuda"),
        remove_unused_columns=False, dataloader_pin_memory=False,
        gradient_checkpointing=(device == "cuda"),
        optim="adamw_torch",
    )
    trainer = Trainer(model=model, args=training, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True),
                      callbacks=[EarlyStoppingCallback(early_stopping_patience=1)])
    started = time.time()
    trainer.train()
    trainer.save_state()
    print(f"最佳验证损失 {trainer.state.best_metric}，检查点 {trainer.state.best_model_checkpoint}")
    print(f"训练完成，用时 {time.time() - started:.0f}s")
    model.save_pretrained(str(args.out))
    tokenizer.save_pretrained(str(args.out))

    if args.merge:
        merged_dir = args.out.with_name(args.out.name + "-merged")
        merged = model.merge_and_unload()
        merged.save_pretrained(str(merged_dir))
        tokenizer.save_pretrained(str(merged_dir))
        print(f"已合并保存：{merged_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
