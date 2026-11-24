"""Audit frozen silver labels and compare existing runs without calling models."""
import argparse
from collections import Counter
import json
import re
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.evaluate_benchmark import validate_dataset, read_jsonl, write_json, norm, summarize, paired_bootstrap
from scripts.train_selector import quality_reasons


def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,default=ROOT/'data/benchmarks/folio-v1')
    p.add_argument('--output',type=Path,default=ROOT/'runtime/benchmark-v1/audit')
    p.add_argument('--runs',type=Path,default=ROOT/'runtime/benchmark-v1');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    cases=validate_dataset(a.dataset)
    pages={(r['source'],r['page_no']):r['text'] for r in json.loads((ROOT/'index/folio-v6/pages.json').read_text('utf8'))}
    quarantine=[];eligible=[];counts={};source_errors=[]
    for c in cases:
        original='\n'.join(pages[(c['source'],n)] for n in c['reference_pages'])
        # The builder removes standalone page/step numbers and copyright lines.
        # Audit against the same documented deletion-only transform.
        retained='\n'.join(line.strip() for line in original.splitlines() if not re.fullmatch(r'\d{1,3}',line.strip())
                           and not re.search(r'版权所有|Copyright|^©',line.strip(),re.I))
        if norm(c['reference_answer']) not in norm(retained):
            source_errors.append(c['id'])
        reasons=quality_reasons(c)
        if reasons:quarantine.append(dict(id=c['id'],split=c['split'],reasons=reasons))
        else:eligible.append(c['id'])
    for split in ('train','validation','test'):
        bad=[r for r in quarantine if r['split']==split]
        counts[split]=dict(total=sum(r['split']==split for r in cases),quarantined=len(bad),
                           reasons=dict(Counter(x for r in bad for x in r['reasons'])))
        counts[split]['eligible']=counts[split]['total']-counts[split]['quarantined']
    write_json(a.output/'data_quality.json',dict(total=len(cases),counts=counts,source_quote_errors=source_errors,
        eligible_ids=eligible,quarantine=quarantine,
        limitations='Eligibility means passing heuristic checks only, not semantic correctness or human approval. Adjacent-topic contamination and keyword ambiguity may remain.'))
    comparisons={};eligible=set(eligible)
    for split in ('validation','test'):
        rows=[]
        for suffix in ('base','lora'):
            path=a.runs/(split+'-'+suffix)/'results.jsonl'
            if not path.exists():continue
            for row in read_jsonl(path):
                if suffix=='lora':row['arm']='lora'
                rows.append(row)
        if not rows:continue
        comparisons[split]={}
        for subset,values in [('all_silver',rows),('heuristic_eligible',[r for r in rows if r['id'] in eligible])]:
            comparisons[split][subset]=dict(arms=summarize(values),paired=[paired_bootstrap(values,x,y) for x,y in
                [('bm25','agent'),('hybrid','agent'),('evidence','agent'),('agent','lora')]])
    write_json(a.output/'comparison.json',comparisons)
    print(json.dumps(dict(counts=counts,source_quote_errors=len(source_errors),comparison_path=str(a.output/'comparison.json')),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
