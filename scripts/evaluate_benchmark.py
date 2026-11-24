"""Frozen, paired, local benchmark with separate retrieval/selection/answer metrics.

The Agent receives question and (for scoped experiments) the product, never labels.
Synthetic keyword assertions are deliberately called proxies, not accuracy.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.agent import ProductDocAgent
from src.config import load_config
from src.indexer import BM25Index
from src.llm import TransformersLLM, RuleBasedLLM
from src.pipeline import auto_enable_dense, build_retriever
from src.maintenance import verify_index_sources


def norm(s): return re.sub(r'[^a-z0-9\u4e00-\u9fff]','',s.lower())
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def read_jsonl(path): return [json.loads(s) for s in path.read_text('utf-8').splitlines() if s.strip()]
def write_json(path,value): path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def validate_dataset(root):
    manifest=json.loads((root/'manifest.json').read_text('utf-8'))
    rows=[]; ownership={}; questions={}; answers={}; page_owners={}
    for split in ('train','validation','test'):
        path=root/(split+'.jsonl')
        if sha(path)!=manifest['file_sha256'][path.name]: raise ValueError('Dataset changed after freezing: '+path.name)
        for row in read_jsonl(path):
            if row['split']!=split: raise ValueError('Wrong split')
            for registry,key in ((ownership,row['group_id']),(questions,norm(row['question'])),(answers,norm(row['reference_answer']))):
                if key in registry and registry[key]!=split: raise ValueError('Split leakage: '+str(key)[:80])
                registry[key]=split
            for page in row['reference_pages']:
                key=(row['source'],page)
                if key in page_owners and page_owners[key]!=split: raise ValueError('Page leakage')
                page_owners[key]=split
            if not row['keywords'] or not all(any(norm(v) in norm(row['reference_answer']) for v in g) for g in row['keywords']):
                raise ValueError('Keywords not supported by reference: '+row['id'])
            rows.append(row)
    if len({r['id'] for r in rows})!=len(rows): raise ValueError('Duplicate ID')
    return rows


def ngrams(text,n=3):
    text=norm(text); return {text[i:i+n] for i in range(max(0,len(text)-n+1))}


def grade(case,result,require_citation=True):
    text=result.get('answer',''); key=norm(text)
    fractions=[any(norm(term) in key for term in group) for group in case['keywords']]
    sources=result.get('sources',[])
    refs=[int(v) for v in re.findall(r'\[(\d+)\]',text)]
    expected={(case['source'],p) for p in case['reference_pages']}
    actual={(s['source'],s['page_no']) for s in sources}
    a,b=ngrams(text),ngrams(case['reference_answer'])
    precision=len(a&b)/max(1,len(a)); recall=len(a&b)/max(1,len(b))
    cite=bool(refs) and all(1<=n<=len(sources) for n in refs)
    status=result.get('status')=='generated'
    # Strict keyword proxy intentionally separate from semantic grading.
    return dict(keyword_recall=sum(fractions)/max(1,len(fractions)), all_keywords=all(fractions),
                expected_page=bool(expected&actual),valid_citation=cite,
                reference_3gram_precision=precision,reference_3gram_recall=recall,
                strict_proxy=bool(status and all(fractions) and (bool(expected&actual) and cite if require_citation else True)),
                answer_chars=len(text),generated=status)


class CapturingAgent(ProductDocAgent):
    def _generate(self,state):
        self.captured={'resolved_question':state.get('resolved_question',state['question']),
                       'units':[dict(u) for u in state.get('units',[])],
                       'sources':[{'source':c.source,'page_no':c.page_no,'text':c.text} for c in state['chunks']]}
        return super()._generate(state)


def baseline_result(chunks,mode,ms):
    chunks=chunks[:1]
    return dict(answer='\n\n'.join(c.text+f' [{i}]' for i,c in enumerate(chunks,1)),
        status='generated' if chunks else 'no_answer',backend=mode,
        sources=[dict(source=c.source,page_no=c.page_no,text=c.text) for c in chunks],
        metrics=dict(total_ms=ms))


def summarize(rows):
    output={}
    for arm in sorted({r['arm'] for r in rows}):
        group=[r for r in rows if r['arm']==arm]; scores=[r['score'] for r in group]
        times=sorted(r['result'].get('metrics',{}).get('total_ms',0) for r in group)
        output[arm]=dict(n=len(group),strict_proxy_pass=sum(s['strict_proxy'] for s in scores),
            keyword_recall_mean=statistics.mean(s['keyword_recall'] for s in scores),
            expected_page_rate=statistics.mean(s['expected_page'] for s in scores),
            reference_3gram_precision_mean=statistics.mean(s['reference_3gram_precision'] for s in scores),
            reference_3gram_recall_mean=statistics.mean(s['reference_3gram_recall'] for s in scores),
            answer_chars_mean=statistics.mean(s['answer_chars'] for s in scores),
            statuses=dict(Counter(r['result']['status'] for r in group)),
            backends=dict(Counter(r['result'].get('backend') for r in group)),
            latency_median_ms=statistics.median(times), latency_p95_ms=times[max(0,math.ceil(len(times)*.95)-1)])
    return output


def paired_bootstrap(rows,first,second,seed=20261026):
    by=defaultdict(dict)
    for r in rows: by[r['group_id']][(r['id'],r['arm'])]=int(r['score']['strict_proxy'])
    clusters=[]
    for group in by.values():
        diffs=[group[(i,second)]-v for (i,a),v in group.items() if a==first and (i,second) in group]
        if diffs: clusters.append(diffs)
    if not clusters: return None
    rng=random.Random(seed);values=[]
    for _ in range(4000):
        sampled=[d for cluster in rng.choices(clusters,k=len(clusters)) for d in cluster]
        values.append(statistics.mean(sampled))
    values.sort()
    return dict(first=first,second=second,unit='indivisible source topic/page group',clusters=len(clusters),
                delta=statistics.mean(d for c in clusters for d in c),ci95=[values[100],values[3899]])


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',type=Path,default=ROOT/'data/benchmarks/folio-v1')
    p.add_argument('--split',choices=['train','validation','test'],default='validation')
    p.add_argument('--arms',default='bm25,hybrid,evidence,agent')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--adapter',type=Path)
    p.add_argument('--unscoped',action='store_true')
    p.add_argument('--validate-only',action='store_true')
    args=p.parse_args()
    all_cases=validate_dataset(args.dataset)
    if args.validate_only:
        print(json.dumps({'validated':len(all_cases)},ensure_ascii=False));return
    cfg=auto_enable_dense(load_config());verify_index_sources(cfg)
    cases=[r for r in all_cases if r['split']==args.split]
    if args.limit:cases=cases[:args.limit]
    arms=args.arms.split(','); allowed={'bm25','hybrid','evidence','agent','closed_book'}
    if set(arms)-allowed:raise ValueError('Unknown arm')
    llm=TransformersLLM(cfg.llm_model_path,cfg.llm_device,cfg.llm_max_new_tokens,True,cfg.generation_timeout) if set(arms)&{'agent','closed_book'} else RuleBasedLLM()
    index=BM25Index.load(cfg.index_dir/'bm25_index.pkl')
    retriever=build_retriever(cfg,index)
    agent=CapturingAgent(retriever,llm,cfg)
    args.output.mkdir(parents=True,exist_ok=True)
    freeze=dict(dataset_sha256=sha(args.dataset/(args.split+'.jsonl')),split=args.split,
                code_sha256=hashlib.sha256(b''.join(p.read_bytes() for p in sorted((ROOT/'src').glob('*.py')))).hexdigest(),
                index_sha256=sha(cfg.index_dir/'manifest.json'), config={k:str(v) if isinstance(v,Path) else v for k,v in asdict(cfg).items()},
                adapter_sha256=sha(args.adapter/'adapter_model.safetensors') if args.adapter else None,
                unscoped=args.unscoped,arms=arms,limit=args.limit)
    freeze_path=args.output/'freeze.json'
    if freeze_path.exists() and json.loads(freeze_path.read_text('utf-8'))!=freeze:raise ValueError('Cannot mix different run configurations')
    write_json(freeze_path,freeze)
    if isinstance(llm,TransformersLLM):
        llm._load()
        if args.adapter:
            from peft import PeftModel
            llm._model=PeftModel.from_pretrained(llm._model,str(args.adapter),is_trainable=False).eval()
        # Warm-up excluded from latency and score.
        llm.select('是否支持蓝牙？',[dict(id=1,title='连接',text='本产品支持蓝牙连接。')])
    if retriever.dense: retriever.dense.embed(['初始化'],is_query=True)
    path=args.output/'results.jsonl'; previous=read_jsonl(path) if path.exists() else []
    done={(r['id'],r['arm']) for r in previous};rows=previous
    with path.open('a',encoding='utf-8') as f:
        for i,case in enumerate(cases):
            scope=None if args.unscoped else [case['source']]
            order=arms[i%len(arms):]+arms[:i%len(arms)]
            raw={}
            for arm in order:
                if (case['id'],arm) in done:continue
                retriever._cache.clear();agent.captured={};started=time.perf_counter()
                if arm=='bm25':
                    hits=index.search(case['question'],5,sources=scope)
                    result=baseline_result([c for c,_ in hits],arm,(time.perf_counter()-started)*1000)
                    raw={'retrieved_pages':[(c.source,c.page_no) for c,_ in hits]}
                elif arm=='hybrid':
                    hit=retriever.retrieve(case['question'],sources=scope)
                    result=baseline_result(hit['chunks'],arm,(time.perf_counter()-started)*1000)
                    raw={'retrieved_pages':[(c.source,c.page_no) for c in hit['chunks']], 'retrieval_mode':hit['mode']}
                elif arm=='closed_book':
                    answer=''.join(llm._stream('你是产品手册助手。准确回答问题；不知道时明确说明。不要编造参数。',case['question'],[],max_new_tokens=192))
                    result=dict(answer=answer,status='generated',sources=[],backend='closed_book',metrics=dict(total_ms=(time.perf_counter()-started)*1000));raw={}
                else:
                    result=agent.answer(case['question'],sources=scope,response_mode='evidence' if arm=='evidence' else 'answer')
                    result.pop('chunks',None);raw=dict(agent.captured)
                row=dict(id=case['id'],group_id=case['group_id'],split=args.split,category=case['category'],
                    arm=arm,question=case['question'],source=case['source'],reference_pages=case['reference_pages'],
                    score=grade(case,result,arm!='closed_book'),result=result,diagnostics=raw)
                f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush();rows.append(row)
            if (i+1)%10==0 or i+1==len(cases):
                print(json.dumps({'cases_done':i+1,'total':len(cases),'scores':{a:v['strict_proxy_pass'] for a,v in summarize(rows).items()}},ensure_ascii=False),flush=True)
                write_json(args.output/'summary.json',dict(arms=summarize(rows),paired=paired_bootstrap(rows,'evidence','agent'),limitations='Synthetic automated proxy; inspect raw answers for semantics. No human accuracy claim.'))
    print(json.dumps(summarize(rows),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
