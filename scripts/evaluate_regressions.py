"""Run legacy and authored dialogues through the real in-process Agent."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.evaluate_benchmark import CapturingAgent,write_json,sha
from scripts.evaluate_dialogues import check_turn
from src.config import load_config
from src.llm import build_llm
from src.indexer import BM25Index
from src.pipeline import auto_enable_dense,build_retriever


def check_case(turn,result):
    # Historical files use both singular and plural expectation keys.
    expected=dict(turn)
    if 'status' in turn:expected['statuses']=[turn['status']]
    if 'source' in turn:expected['sources']=[turn['source']]
    if 'page' in turn:expected['pages']=[turn['page']]
    return check_turn(expected,result)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--adapter',type=Path);p.add_argument('--dataset',action='append',type=Path);a=p.parse_args()
    cfg=auto_enable_dense(load_config());llm=build_llm(cfg);llm._load()
    if a.adapter:
        from peft import PeftModel
        llm._model=PeftModel.from_pretrained(llm._model,str(a.adapter),is_trainable=False).eval()
    agent=CapturingAgent(build_retriever(cfg,BM25Index.load(cfg.index_dir/'bm25_index.pkl')),llm,cfg)
    paths=a.dataset or [ROOT/'tests'/n for n in ('regression_cases.json','holdout_v05.json','course_acceptance.json','course_holdout_v06.json','twenty_cases.json')]+[ROOT/'data/benchmarks/folio-v1/challenge.json']
    a.output.mkdir(parents=True,exist_ok=True);summary={}
    for path in paths:
        dataset=json.loads(path.read_text('utf8'));rows=[]
        for scenario in dataset['scenarios']:
            history=[];active=[];context={}
            for turn_no,turn in enumerate(scenario['turns'],1):
                result=agent.answer(turn['q'],history=history,sources=[turn['selected']] if turn.get('selected') else None,
                                    active_sources=active,dialogue_context=context)
                result.pop('chunks',None);checks=check_case(turn,result)
                rows.append(dict(id=scenario['id'],turn=turn_no,question=turn['q'],checks=checks,passed=all(checks.values()),result=result))
                if result['status'] in ('generated','no_answer','clarification'):
                    active=result['active_sources'];context=result['dialogue_context'];history.extend([dict(role='user',content=turn['q']),dict(role='assistant',content=result['answer'])])
        report=dict(dataset=path.name,sha256=sha(path),passed=sum(r['passed'] for r in rows),total=len(rows),rows=rows)
        write_json(a.output/(path.stem+'.json'),report);summary[path.name]={k:report[k] for k in ('passed','total')};print(json.dumps({path.name:summary[path.name]}),flush=True)
    write_json(a.output/'summary.json',summary)


if __name__=='__main__':main()
