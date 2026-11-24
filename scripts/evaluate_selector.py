"""Paired selector validation on frozen weak labels, before rule completion."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.evaluate_benchmark import read_jsonl,write_json,sha
from src.config import load_config
from src.llm import TransformersLLM,EvidenceSelectionError


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=ROOT/'runtime/benchmark-v1/selector-data-v2/validation.jsonl')
    p.add_argument('--adapter',type=Path,default=ROOT/'models/folio-selector-v2/best');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    from peft import PeftModel
    cfg=load_config();llm=TransformersLLM(cfg.llm_model_path,cfg.llm_device,128,True,cfg.generation_timeout);llm._load()
    llm._model=PeftModel.from_pretrained(llm._model,str(a.adapter),is_trainable=False).eval()
    rows=[];summary={}
    from contextlib import nullcontext
    for arm in ('base','lora'):
        with llm._model.disable_adapter() if arm=='base' else nullcontext():
            for c in read_jsonl(a.data):
                error=None
                try:chosen,metrics=llm.select(c['question'],c['units'])
                except (EvidenceSelectionError,RuntimeError) as exc:chosen=[];metrics={};error=str(exc)
                pred=set(chosen);gold=set(c['target']);tp=len(pred&gold)
                f1=2*tp/(len(pred)+len(gold)) if pred or gold else 1.0
                rows.append(dict(id=c['id'],arm=arm,target=c['target'],selected=chosen,error=error,exact=error is None and pred==gold,f1=f1 if error is None else 0,metrics=metrics))
        values=[r for r in rows if r['arm']==arm]
        summary[arm]=dict(n=len(values),exact=sum(r['exact'] for r in values),invalid=sum(r['error'] is not None for r in values),macro_f1=sum(r['f1'] for r in values)/len(values))
        print(json.dumps({arm:summary[arm]}),flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    write_json(a.output,dict(dataset_sha256=sha(a.data),adapter_sha256=sha(a.adapter/'adapter_model.safetensors'),summary=summary,rows=rows,
                           limitations='Source-aligned weak labels, not human-approved choices. Includes two validation prompts excluded from training loss for length.'))


if __name__=='__main__':main()
