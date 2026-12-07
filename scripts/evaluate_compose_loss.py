"""比较本地学生检查点，在同一批留出回答上计算逐 token 交叉熵。"""
import argparse
import json
from pathlib import Path

from train_compose_lora import ROOT, encode_example, independent_rows, read_jsonl, spoken_variant


def main():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', default='Qwen/Qwen2.5-1.5B-Instruct')
    parser.add_argument('--adapters', nargs='*', type=Path, default=[])
    parser.add_argument('--train', type=Path, default=ROOT / 'data/qa/compose_train.jsonl')
    parser.add_argument('--val', type=Path, default=ROOT / 'data/qa/compose_val.jsonl')
    parser.add_argument('--benchmark', type=Path, default=ROOT / 'data/benchmarks/folio-v1/train.jsonl')
    parser.add_argument('--max-length', type=int, default=1536)
    parser.add_argument('--split-unit', choices=['section','group'], default='section')
    parser.add_argument('--spoken', action='store_true', help='在等义口语模板上评估同一批教师答案')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    train, val = read_jsonl(args.train), read_jsonl(args.val)
    if args.split_unit == 'group':
        groups = {r['id']: r['group_id'] for r in read_jsonl(args.benchmark)}
        train, val = ([{**r, 'group_id': r.get('group_id') or groups[r['id']]} for r in rows]
                      for rows in (train, val))
    held = independent_rows(train, val)
    changed = sum(spoken_variant(r['question']) != r['question'] for r in held) if args.spoken else 0
    if args.spoken:
        held = [{**r, 'question': spoken_variant(r['question'])} for r in held]
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    samples = [(r['id'], enc) for r in held
               if (enc := encode_example(r, tokenizer, args.max_length)) is not None]
    if not samples:
        parser.error('没有可评估的独立完整样本')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = torch.bfloat16 if device == 'cuda' and torch.cuda.is_bf16_supported() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=dtype, local_files_only=True).to(device)
    report = {'base': args.base, 'split_unit': args.split_unit, 'spoken_questions': changed,
              'validation_rows': len(val), 'overlap_excluded': len(val)-len(held),
              'length_excluded': len(held)-len(samples), 'ids': [key for key, _ in samples], 'scores': {}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for adapter in [None, *args.adapters]:
        if adapter:
            model = PeftModel.from_pretrained(model, str(adapter), local_files_only=True)
        model.eval()
        total_loss, tokens = 0., 0
        with torch.inference_mode():
            for _, enc in samples:
                count = sum(i != -100 for i in enc['labels'][1:])
                batch = {k: torch.tensor([v], device=device) for k, v in enc.items()}
                loss = model(**batch, use_cache=False).loss.item()
                total_loss += loss * count
                tokens += count
        key = str(adapter or args.base)
        report['scores'][key] = {'answer_tokens': tokens, 'token_nll': total_loss/tokens}
        print(key, report['scores'][key], flush=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        if adapter:
            model = model.unload()


if __name__ == '__main__':
    main()
