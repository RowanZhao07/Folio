"""Bounded CUDA LoRA pilot for the actual Folio evidence-selection protocol.

Train/validation labels are weak source-alignment labels, not teacher guesses.
The test file is never opened by prepare/train. No automatic model deployment.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.config import load_config
from src.llm import SELECTOR_SYSTEM, selection_prompt, parse_selection, EvidenceSelectionError
from scripts.evaluate_benchmark import read_jsonl, write_json, norm, ngrams, sha


def quality_reasons(row):
    text=row['reference_answer']; title=row['title']; issues=[]
    # Missing icon labels and misnamed multi-model manuals are not safe SFT data.
    if re.search(r'(?:点击|长按|短按|轻触|出现|点击右上角|右下角的)\s*(?:[，。；]|\n\s*[，。；后])',text):issues.append('missing_icon')
    if 'WATCH_GT4' in row['source'] and re.search(r'GT\s*[2356]|WATCH\s*[345]|Ultimate|DIVE',text,re.I):issues.append('different_watch_variant')
    if 'WATCH_GT4' in row['source'] and any(p>=46 for p in row['reference_pages']):issues.append('general_rating_not_gt4_applicability')
    if re.search(r'视图|概览|水位线|零件清单|按键功能|产品规格|电气规格|快速入门',title):issues.append('diagram_or_table_requires_visual_review')
    if len(text)>750:issues.append('long_mixed_excerpt')
    if not row['keywords'] or len([g for g in row['keywords'] if g[0] not in {'点击','选择','设置','请以','产品','实际','车辆','使用','功能','设备'}])<2:issues.append('weak_keywords')
    return issues


def align(row,trace):
    diag=trace.get('diagnostics',{});units=diag.get('units',[])
    if not units:return None,'no_candidates'
    ref=norm(row['reference_answer']); refgrams=ngrams(ref,5); selected=[]
    for u in units:
        value=norm(u['text']);grams=ngrams(value,5)
        overlap=len(grams&refgrams)/max(1,len(grams))
        if len(value)>=12 and (value in ref or overlap>=.9):selected.append(u['id'])
    if not selected:return None,'no_high_confidence_positive'
    relevant=''.join(u['text'] for u in units if u['id'] in selected)
    # Only use examples whose aligned units cover >=80% of reference keywords.
    coverage=sum(any(norm(v) in norm(relevant) for v in g) for g in row['keywords'])/len(row['keywords'])
    if coverage<.8:return None,'incomplete_alignment'
    return dict(id=row['id'],group_id=row['group_id'],split=row['split'],source=row['source'],
                question=diag['resolved_question'],units=units,target=selected,
                label_quality='silver_exact_source_alignment',keyword_coverage=coverage),None


def prepare(args):
    args.output.mkdir(parents=True,exist_ok=True);counts={};excluded=[]
    for split,trace_dir in [('train',args.train_traces),('validation',args.validation_traces)]:
        cases=read_jsonl(args.dataset/(split+'.jsonl'))
        traces={r['id']:r for r in read_jsonl(trace_dir/'results.jsonl') if r['arm'] in ('evidence','agent')}
        examples=[]; reasons=Counter()
        for row in cases:
            flags=quality_reasons(row)
            if flags:
                reasons.update(flags);excluded.append(dict(id=row['id'],split=split,reasons=flags));continue
            example,reason=align(row,traces.get(row['id'],{}))
            if reason:
                reasons[reason]+=1;excluded.append(dict(id=row['id'],split=split,reasons=[reason]));continue
            examples.append(example)
            # Omit all known supporting passages; keep only dissimilar distractors.
            # These are explicitly candidate-level no-answer examples, not claims
            # that the original knowledge base has no answer.
            rest=[u for u in example['units'] if u['id'] not in example['target'] and
                  len(ngrams(u['text'],5)&ngrams(row['reference_answer'],5))/max(1,len(ngrams(u['text'],5)))<.1]
            if len(rest)>=2 and len(examples)%4==0:
                examples.append(dict(example,id=example['id']+'-missing',units=[dict(u,id=i) for i,u in enumerate(rest,1)],
                                     target=[],label_quality='silver_candidate_omission_negative'))
        path=args.output/(split+'.jsonl')
        path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in examples),encoding='utf8')
        counts[split]=dict(accepted=len(examples),reasons=dict(reasons),sha256=sha(path))
    write_json(args.output/'preparation.json',dict(counts=counts,excluded=excluded,
        policy='Test labels never read. Source-aligned weak supervision; no independent human approval implied.'))
    print(json.dumps(counts,ensure_ascii=False,indent=2))


def encode_example(row,tokenizer,max_length):
    messages=[dict(role='system',content=SELECTOR_SYSTEM),dict(role='user',content=selection_prompt(row['question'],row['units']))]
    prefix=tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True)
    if hasattr(prefix,'input_ids'):prefix=prefix.input_ids
    suffix=tokenizer.encode(json.dumps(row['target'],ensure_ascii=False)+tokenizer.eos_token,add_special_tokens=False)
    if len(prefix)+len(suffix)>max_length:return None
    return dict(input_ids=prefix+suffix,labels=[-100]*len(prefix)+suffix)


def train(args):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from peft import LoraConfig,get_peft_model
    if not torch.cuda.is_available():raise RuntimeError('This pilot requires a local CUDA GPU')
    random.seed(args.seed);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed);torch.set_num_threads(4)
    cfg=load_config();tokenizer=AutoTokenizer.from_pretrained(cfg.llm_model_path,local_files_only=True)
    rows=read_jsonl(args.data/'train.jsonl'); validation=read_jsonl(args.data/'validation.jsonl')
    if {r['group_id'] for r in rows}&{r['group_id'] for r in validation}:raise ValueError('Training/validation group leak')
    encoded=[v for r in rows if (v:=encode_example(r,tokenizer,args.max_length))]
    val=[v for r in validation if (v:=encode_example(r,tokenizer,args.max_length))]
    if len(encoded)<32 or len(val)<8:raise ValueError('Too few quality-filtered samples')
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model=AutoModelForCausalLM.from_pretrained(cfg.llm_model_path,local_files_only=True,dtype=dtype,attn_implementation='sdpa').to('cuda')
    model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False});model.enable_input_require_grads();model.config.use_cache=False
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=args.lr,weight_decay=.01)
    scaler=torch.amp.GradScaler('cuda',enabled=dtype==torch.float16)
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'training.json').exists():raise ValueError('Refusing to overwrite previous experiment')
    record=dict(seed=args.seed,model=cfg.llm_model_path,device=torch.cuda.get_device_name(0),torch=torch.__version__,dtype=str(dtype),
        train_samples=len(encoded),validation_samples=len(val),skipped_overlength_train=len(rows)-len(encoded),
        skipped_overlength_validation=len(validation)-len(val),
        max_length=args.max_length,epochs=args.epochs,lr=args.lr,rank=8,alpha=16,target_modules=['q_proj','v_proj'],
        gradient_accumulation=args.accumulation,train_sha256=sha(args.data/'train.jsonl'),validation_sha256=sha(args.data/'validation.jsonl'),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),history=[],status='running')
    write_json(args.output/'training.json',record)
    def tensors(row):return {k:torch.tensor([v],device='cuda') for k,v in row.items()}
    def evaluate_loss():
        model.eval();total=0;tokens=0
        with torch.no_grad(),torch.autocast('cuda',dtype=dtype):
            for row in val:
                data=tensors(row);n=(data['labels']!=-100).sum().item();loss=model(**data).loss
                total+=float(loss)*n;tokens+=n
        return total/max(tokens,1)
    started=time.perf_counter();record['base_validation_loss']=evaluate_loss();best=record['base_validation_loss'];best_epoch=0;step=0
    for epoch in range(1,args.epochs+1):
        order=list(encoded);random.Random(args.seed+epoch).shuffle(order);model.train();optimizer.zero_grad(set_to_none=True);losses=[]
        for i,row in enumerate(order):
            with torch.autocast('cuda',dtype=dtype):loss=model(**tensors(row)).loss
            if not torch.isfinite(loss):raise RuntimeError('Non-finite training loss')
            # Last partial accumulation window uses its actual size.
            window=min(args.accumulation,len(order)-(i//args.accumulation)*args.accumulation)
            scaler.scale(loss/window).backward();losses.append(float(loss.detach()))
            if (i+1)%args.accumulation==0 or i+1==len(order):
                scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.0)
                scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True);step+=1
            if (i+1)%50==0:print(json.dumps(dict(epoch=epoch,samples=i+1,total=len(order),steps=step,loss=statistics_mean(losses[-50:]),elapsed_seconds=round(time.perf_counter()-started)),ensure_ascii=False),flush=True)
        vl=evaluate_loss();record['history'].append(dict(epoch=epoch,train_loss=statistics_mean(losses),validation_loss=vl,steps=step,elapsed_seconds=time.perf_counter()-started))
        # Always save trial checkpoints; promotion remains a separate decision.
        checkpoint=args.output/f'epoch-{epoch}';model.save_pretrained(checkpoint);tokenizer.save_pretrained(checkpoint)
        if vl<best:
            best=vl;best_epoch=epoch;model.save_pretrained(args.output/'best');tokenizer.save_pretrained(args.output/'best')
        write_json(args.output/'training.json',record);print(json.dumps(record['history'][-1]),flush=True)
        if epoch>1 and record['history'][-1]['validation_loss']>=record['history'][-2]['validation_loss']:break
    record.update(status='completed',best_epoch=best_epoch,best_validation_loss=best,elapsed_seconds=time.perf_counter()-started,
                  peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),deployed=False)
    write_json(args.output/'training.json',record);print(json.dumps(record,ensure_ascii=False,indent=2))


def statistics_mean(values):return sum(values)/len(values)


def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('prepare');a.add_argument('--dataset',type=Path,default=ROOT/'data/benchmarks/folio-v1');a.add_argument('--train-traces',type=Path,default=ROOT/'runtime/benchmark-v1/train-traces');a.add_argument('--validation-traces',type=Path,default=ROOT/'runtime/benchmark-v1/validation-base');a.add_argument('--output',type=Path,default=ROOT/'runtime/benchmark-v1/selector-data')
    a=sub.add_parser('train');a.add_argument('--data',type=Path,default=ROOT/'runtime/benchmark-v1/selector-data');a.add_argument('--output',type=Path,default=ROOT/'models/folio-selector-v1');a.add_argument('--epochs',type=int,default=2);a.add_argument('--max-length',type=int,default=1600);a.add_argument('--accumulation',type=int,default=8);a.add_argument('--lr',type=float,default=1e-4);a.add_argument('--seed',type=int,default=20261026)
    args=p.parse_args();prepare(args) if args.command=='prepare' else train(args)


if __name__=='__main__':main()
