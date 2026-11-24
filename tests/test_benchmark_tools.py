"""Checks for data isolation, training masking and portable local model lookup."""
import json
from pathlib import Path
import pytest
from scripts.local_models import model_environment, cached_model_files
from scripts.train_selector import encode_example
from scripts.evaluate_benchmark import grade, paired_bootstrap
from src.llm import selection_prompt, SELECTOR_SYSTEM
from scripts.evaluate_regressions import check_case


def test_launcher_preserves_standard_cache_and_explicit_model(tmp_path):
    env=model_environment({'HF_HOME':'external-cache','FOLIO_MODEL_PATH':'my-model'},tmp_path)
    assert env['HF_HOME']=='external-cache' and env['FOLIO_MODEL_PATH']=='my-model'
    assert 'HF_HOME' not in model_environment({},tmp_path)


def test_sharded_model_requires_every_shard(tmp_path):
    (tmp_path/'config.json').write_text('{}')
    (tmp_path/'tokenizer.json').write_text('{}')
    (tmp_path/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{'a':'part1','b':'part2'}}))
    (tmp_path/'part1').write_text('one')
    assert not cached_model_files(str(tmp_path))[0]
    (tmp_path/'part2').write_text('two')
    assert cached_model_files(str(tmp_path))[0]


def test_sft_masks_prompt_and_refuses_truncation():
    class Tokenizer:
        eos_token='<eos>'
        def apply_chat_template(self,messages,**kwargs):
            assert messages[0]['content']==SELECTOR_SYSTEM
            return [1,2,3]
        def encode(self,text,**kwargs):return [4,5]
    row=dict(question='开启蓝牙？',units=[dict(id=1,title='连接',text='点击蓝牙')],target=[1])
    value=encode_example(row,Tokenizer(),5)
    assert value['labels']==[-100,-100,-100,4,5]
    assert encode_example(row,Tokenizer(),4) is None


def test_keyword_match_without_source_is_not_answer_success():
    case=dict(keywords=[['蓝牙']],source='A.pdf',reference_pages=[1],reference_answer='开启蓝牙')
    result=dict(answer='开启蓝牙 [1]',status='generated',sources=[dict(source='B.pdf',page_no=1)])
    assert not grade(case,result)['strict_proxy']


def test_selection_prompt_matches_followup_contract():
    prompt=selection_prompt('背景；追问：怎么关闭？',[dict(id=1,title='蓝牙',text='关闭蓝牙')])
    assert prompt.startswith('对话背景（仅用于理解指代，不要重复回答）：背景\n当前问题：怎么关闭？')
    assert '可用编号为1至1' in prompt and '例如 [1]' in prompt


def test_historical_singular_expectations_are_enforced():
    assert all(check_case({'status':'clarification'}, {'status':'clarification','answer':'请补充型号'}).values())
    turn={'source':'A.pdf','page':8,'facts':['蓝牙']}
    wrong={'status':'generated','answer':'开启蓝牙 [1]','sources':[{'source':'B.pdf','page_no':9}]}
    checks=check_case(turn,wrong)
    assert not checks['product_scope'] and not checks['evidence_pages']
