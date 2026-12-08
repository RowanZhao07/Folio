"""Meaningful prose, adversarial fact changes, withheld drafts and safe fallback."""
import json
import threading
import pytest
from src.agent import ProductDocAgent
from src.chunker import Chunk
from src.config import Config
from src.indexer import BM25Index
from src.retriever import Retriever
from src.grounding import parse_draft,parse_review,compose_prompt,prepare_units
from src.llm import RuleBasedLLM,build_prompt,TransformersLLM


def unit(text,**kw):return dict(id=1,text=text,citation=1,title='连接方式',**kw)


def test_natural_paraphrase_with_a_literal_conclusion_is_allowed():
    units=[unit('蓝牙连接手机时，内录和降噪功能不可用。')]
    claims,errors=parse_draft('不能。用蓝牙连接手机后，内录和降噪都不能使用。[E1]',units)
    assert not errors and claims[0]['units']==[1]


def test_structured_prose_binds_each_natural_language_claim_to_evidence():
    draft=json.dumps({'answer':[{'text':'内录和降噪都不能使用。','evidence':[1]}]},ensure_ascii=False)
    claims,errors=parse_draft(draft,[unit('内录和降噪功能不可用。')])
    assert not errors and claims[0]['units']==[1]
    assert parse_draft(draft.replace('"evidence": [1]','"evidence": [true]'),[unit('原文')])[1]


@pytest.mark.parametrize('source,answer,error',[
    ('输入电压为5V。','输入电压为5W。[E1]','changed_quantity_or_unit'),
    ('仅支持2.4GHz，暂不支持5GHz。','支持5GHz连接。[E1]','reversed_polarity'),
    ('打开设置，选择「简易模式」。','打开「超级模式」。[E1]','invented_menu_or_label'),
    ('使用F1键进入菜单。','使用F2键进入菜单。[E1]','unsupported_identifier'),
    ('最多可添加6个镜头。','最多添加8个镜头。[E1]','changed_quantity_or_unit'),
    ('输入电压100-240V。','输入电压200-240V。[E1]','changed_quantity_or_unit'),
    ('工作温度最低-10℃。','工作温度最低10℃。[E1]','changed_quantity_or_unit'),
    ('时间为22:00至08:00。','时间为23:00至08:00。[E1]','changed_quantity_or_unit'),
    ('关闭设备后连接电脑。','关闭设备。[E9]','missing_or_invalid_evidence'),
    ('关闭设备后连接电脑。','调整一个未说明的设置。','missing_or_invalid_evidence'),
    ('打开设置，选择辅助功能。','先往下滑几下，再选择辅助功能。[1]','unsupported_operation_or_effect'),
    ('打开设置，选择辅助功能。','选择辅助功能会弹出窗口。[1]','unsupported_operation_or_effect'),
    ('按确认完成设置。','按确认后设备会自动重启。[1]','unsupported_operation_or_effect'),
    ('打开设置。','打开设置就不用担心了。[1]','unsupported_operation_or_effect'),
])
def test_changed_facts_cannot_pass_even_if_a_model_would_approve(source,answer,error):
    assert error in parse_draft(answer,[unit(source)])[1]


def test_table_cells_cannot_exchange_values_present_elsewhere_in_the_row():
    units=[unit('西红柿：70g\n花生油：20g',table=True)]
    assert 'table_column_mismatch' in parse_draft('西红柿用20g。[E1]',units)[1]
    assert not parse_draft('西红柿用70g，花生油用20g。[E1]',units)[1]


def test_equivalent_chinese_numeral_is_allowed_without_changing_a_measurement():
    assert not parse_draft('用4根手指轻扫。[E1]',[unit('用四根手指轻扫。')])[1]
    assert not parse_draft('输入电压为100至240V。[E1]',[unit('输入电压为100-240V。')])[1]


def test_leading_decimal_and_negative_values_are_not_list_markers():
    assert not parse_draft('2.4GHz网络受支持。[1]',[unit('支持2.4GHz网络。')])[1]
    assert not parse_draft('-10℃。[1]',[unit('最低温度为-10℃。')])[1]
    assert 'changed_quantity_or_unit' in parse_draft('-10℃。[1]',[unit('最低温度为10℃。')])[1]


def test_repeated_claims_and_neutral_source_headings_are_not_repeated_to_the_user():
    units=[dict(id=1,text='出现徽标时按F1进入菜单。',citation=1,title='进入菜单')]
    claims,errors=parse_draft('进入菜单 [1]\n出现徽标时按F1进入菜单。[1]\n出现徽标时按F1进入菜单。[1]',units)
    assert not errors and len(claims)==1
    # Repeating an operation after a different step can be meaningful.
    units=[unit('按下按钮。等待指示灯后可再次按下按钮。')]
    claims,errors=parse_draft('按下按钮。[1]\n等待指示灯。[1]\n按下按钮。[1]',units)
    assert not errors and len(claims)==3


def test_prose_prompt_preserves_more_than_three_sources_and_mandatory_steps():
    units=[dict(id=i,text=f'执行操作{i}。',title='操作',citation=i,procedure=True) for i in range(1,6)]
    prepared=prepare_units('完整操作流程',units)
    prompt=compose_prompt('完整操作流程',prepared)
    assert all(u['mandatory'] for u in prepared) and '[5]' in prompt
    chunks=[Chunk(str(i),u['text'],'Device.pdf',i,'操作') for i,u in enumerate(units,1)]
    assert '[5]' in build_prompt('', '操作流程',chunks)
    assert '请摘录' not in build_prompt('','操作流程',chunks)


def test_overview_paragraphs_bind_only_their_input_facts_and_still_need_semantic_review():
    class Model(TransformersLLM):
        def __init__(self):self.max_new_tokens=768;self.prompts=[];self.answers=iter(['设备有彩色触屏，可记录运动数据。','否'])
        def _stream(self,system,prompt,*args,**kw):
            self.prompts.append(prompt);kw['metrics'].update(input_tokens=20,output_tokens=12)
            yield next(self.answers)
    units=[unit('设备采用彩色触摸屏。',source='Device.pdf'),
           dict(id=2,text='设备支持记录运动数据。',source='Device.pdf',citation=2,title='运动')]
    model=Model();draft,metrics=model._compose_brief('产品概述',units)
    assert draft.endswith('[E1][E2]') and metrics['citation_binding']=='group_input'
    claims,errors=parse_draft(draft,units)
    assert not errors and claims[0]['units']==[1,2]
    # Even correct program-bound citations cannot override a failed factual check.
    review,_=model.review_claims('产品概述',claims,units)
    assert not review['accepted']


def test_a_truncated_overview_paragraph_is_not_turned_into_a_cited_answer():
    class Model(TransformersLLM):
        def __init__(self):self.max_new_tokens=160
        def _stream(self,*args,**kw):
            kw['metrics'].update(finish_reason='length',input_tokens=20,output_tokens=160)
            yield '设备支持'
    with pytest.raises(ValueError,match='overview_paragraph_truncated'):
        Model().compose('产品概述',[unit('设备支持触屏。',source='Device.pdf')])


def test_requested_prerequisites_are_mandatory_even_without_numbered_steps():
    units=[unit('设备需升级至版本A。',focused=True),
           dict(id=2,text='需要登录同一账号。',citation=1,title='协同',focused=True)]
    assert all(u['mandatory'] for u in prepare_units('版本和账号有什么前提？',units))


def test_fallback_preserves_mandatory_version_and_other_prerequisites(tmp_path):
    agent=app(tmp_path,ProseModel('unused'))
    units=[dict(id=1,text='设备需升级至版本A。',citation=1,title='协同',section='s',procedure=False,mandatory=True),
           dict(id=2,text='需要登录同一账号。',citation=1,title='协同',section='s',procedure=False,mandatory=True)]
    text=agent._evidence_answer({'composition_units':units,'resolved_question':'账号和版本有什么前提','question':'q'})
    assert '版本A' in text and '同一账号' in text


def test_one_fault_table_row_does_not_hide_missing_bullet_checks():
    raw='• 检查网络开关是否开启；    • 确保信号覆盖良好；   • 重新下载客户端。'
    prepared=prepare_units('连接失败应检查哪些地方',[unit(raw,focused=True)])
    assert len(prepared)==3 and all(u['mandatory'] for u in prepared)
    assert len({u['id'] for u in prepared})==3


def test_semantic_review_fails_closed_on_wrong_schema_or_claim_ids():
    claims=[dict(id=1,text='请断电',units=[1])];units=[unit('先断电。',mandatory=True)]
    for value in ({'unsupported':[]}, {'unsupported':[2],'missing':[]},
                  {'unsupported':[],'missing':[9]}, {'unsupported':False,'missing':[]}):
        with pytest.raises(ValueError):parse_review(json.dumps(value),claims,units)


def test_semantic_review_checks_support_and_completeness_separately():
    class Model(TransformersLLM):
        def __init__(self,answers):self.answers=iter(answers);self.prompts=[]
        def _stream(self,system,prompt,*args,**kw):
            self.prompts.append(prompt);kw['metrics'].update(input_tokens=20,output_tokens=1)
            yield next(self.answers)
    claims=[dict(id=1,text='先关闭电源。',units=[1])]
    units=[unit('先关闭电源，再连接电池。',mandatory=True)]
    model=Model(['是','否'])
    check,metrics=model.review_claims('连接电池流程',claims,units)
    assert not check['accepted'] and len(model.prompts)==2
    assert metrics['input_tokens']==40 and metrics['complete_verdict']=='否'
    with pytest.raises(ValueError):Model(['也许']).review_claims('操作流程',claims,units)


def test_compact_identifier_formatting_never_repairs_an_unknown_reference():
    value='[{"text":"先关闭电源。","evidence":[E1]}]'
    assert not parse_draft(value,[unit('关闭电源。')])[1]
    assert parse_draft(value.replace('E1','E9'),[unit('关闭电源。')])[1]


def test_unambiguous_source_alignment_still_requires_independent_semantic_review():
    claims,errors=parse_draft('先关闭设备电源，再将充电线连接到设备。',[unit('关闭设备电源，将充电线连接到设备。')])
    assert not errors and claims[0]['citation_origin']=='aligned'
    assert parse_draft('先关闭设备电源。',[unit('关闭设备电源。'),dict(id=2,text='关闭设备电源。',citation=2,title='另一条件')])[1]


class ProseModel:
    def __init__(self,draft,review=None):self.draft=draft;self.review=review or {'unsupported':[],'missing':[]};self.calls=[]
    def compose(self,q,units,cancel,original_question=''):
        self.calls.append(('compose',q));return self.draft,{'input_tokens':80,'output_tokens':25}
    def review_claims(self,q,claims,units,cancel):
        self.calls.append(('review',q));return self.review,{'input_tokens':100,'output_tokens':12}


def test_local_replacement_keeps_the_attached_condition_and_other_verified_claim(tmp_path):
    agent = app(tmp_path, ProseModel('unused'))
    units = [unit('连接电源。仅在指示灯常亮后才可操作。'),
             dict(id=2, text='选择端口（2）。', citation=2)]
    claims, errors = parse_draft('连接电源。[1]\n选择端口（2）。[2]', units)
    assert not errors
    answer = agent._render_with_fallback(claims, units, {1})
    assert '仅在指示灯常亮后才可操作。 [1]' in answer and '端口（2）。 [2]' in answer


def app(tmp_path,model):
    idx=BM25Index();idx.add(Chunk('one','蓝牙连接\n蓝牙连接手机时，内录和降噪功能不可用。','Device.pdf',7,'蓝牙连接'));idx.build()
    cfg=Config(data_dir=tmp_path,index_dir=tmp_path/'index',min_score=.1,min_coverage=0)
    return ProductDocAgent(Retriever(idx,cfg),model,cfg)


def test_verified_paraphrase_is_published_and_bound_to_original_figure_evidence(tmp_path):
    model=ProseModel('不能。用蓝牙连接手机时，内录和降噪都不能使用。[E1]')
    agent=app(tmp_path,model);events=[];seen=[]
    agent.figure_index.associate=lambda source,page,text,citation:seen.append(text) or []
    result=agent.answer('蓝牙连接手机时内录和降噪是否可用？',sources=['Device.pdf'],emit=events.append)
    assert result['backend']=='local_model' and result['answer_style']=='grounded_paraphrase'
    assert result['grounding_check']['accepted'] and '不能使用。 [1]' in result['answer']
    assert [name for name,_ in model.calls]==['compose']
    assert result['grounding_check']['review']=={'method':'anchor'}
    assert result['metrics']['output_tokens']==25
    assert any('内录和降噪功能不可用' in t for t in seen)
    text_events=[e for e in events if e['event'] in {'token','replace'}]
    assert len(text_events)==1 and '[E1]' not in text_events[0]['text']
    # Raw draft is not the SSE answer or the public result.
    assert 'draft_answer' not in result


def test_relevant_raw_passage_without_section_units_still_gets_anchor_verification(tmp_path):
    model=ProseModel('不能。通过蓝牙连接手机后，内录与降噪都无法使用。[1]')
    agent=app(tmp_path,model);events=[]
    agent.planner.plan=lambda q,sources,chunks,complex_query:(chunks,[])
    result=agent.answer('蓝牙连接手机时内录和降噪是否可用？',sources=['Device.pdf'],emit=events.append)
    assert result['backend']=='local_model' and result['grounding_check']['accepted']
    assert [kind for kind,_ in model.calls]==['compose']
    assert not any('原文一致性' in warning for warning in result['warnings'])


def test_unsupported_explanation_falls_back_without_ever_publishing_the_draft(tmp_path):
    model=ProseModel('因为蓝牙芯片性能不足，所以内录不能用。[E1]',{'unsupported':[1],'missing':[]})
    events=[];result=app(tmp_path,model).answer('蓝牙连接手机时内录是否可用？',sources=['Device.pdf'],emit=events.append)
    assert result['backend'] in {'evidence','local_model'} and not result['warnings']
    assert '芯片性能' not in result['answer']
    assert not any('芯片性能' in e.get('text','') for e in events)


def test_uncited_extra_advice_is_removed_only_if_supported_answer_remains_complete(tmp_path):
    model=ProseModel('蓝牙连接手机时，内录和降噪功能不可用。[E1]\n可以用热水清洗发射器。')
    events=[];result=app(tmp_path,model).answer('蓝牙连接手机时内录和降噪是否可用？',sources=['Device.pdf'],emit=events.append)
    assert result['backend']=='local_model' and result['grounding_check']['accepted']
    assert result['grounding_check']['discarded_draft_errors'] and not result['warnings']
    assert not any('热水' in e.get('text','') for e in events)


def test_cancel_during_review_does_not_publish_a_fallback(tmp_path):
    class Cancel(ProseModel):
        def review_claims(self,q,claims,units,cancel):cancel.set();return {},{}
    model=Cancel('内录和降噪都不能使用。[E1]');events=[]
    agent=app(tmp_path,model)
    agent.cfg.semantic_review=True
    result=agent.answer('蓝牙连接手机时内录是否可用？',sources=['Device.pdf'],emit=events.append,cancel=threading.Event())
    assert result['status']=='cancelled'
    assert not any(e['event'] in {'token','replace'} for e in events)


def test_generation_checkpoint_resumes_verification_without_repeating_generation(tmp_path):
    from src.workflow import checkpointing
    model=ProseModel('蓝牙连接手机时，内录和降噪都不能使用。[1]')
    first=app(tmp_path,model);snapshots=[]
    def crash(state):raise RuntimeError('simulated verification interruption')
    first._verify=crash
    question='蓝牙连接手机时内录和降噪是否可用？'
    with checkpointing({},lambda node,data:snapshots.append((node,data))):
        with pytest.raises(RuntimeError,match='simulated'):first.answer(question,sources=['Device.pdf'])
    node,data=snapshots[-1]
    assert node=='verify' and data['draft_answer'] and data['answer']==''
    second=app(tmp_path,model)
    with checkpointing({'node':node,'checkpoint':data},lambda *args:None):
        result=second.answer(question,sources=['Device.pdf'])
    assert result['grounding_check']['accepted']
    assert [kind for kind,_ in model.calls]==['compose']


def test_filtering_an_extra_line_must_not_hide_a_missing_required_step(tmp_path):
    idx=BM25Index();idx.add(Chunk('one','连接设备\n1. 关闭电源。\n2. 插入连接线。','Device.pdf',1,''));idx.build()
    cfg=Config(data_dir=tmp_path,index_dir=tmp_path/'index',min_score=.1,min_coverage=0)
    model=ProseModel('关闭电源。[1]\n用热水清洗外壳。')
    result=ProductDocAgent(Retriever(idx,cfg),model,cfg).answer('连接设备的完整操作流程',sources=['Device.pdf'])
    assert result['backend']=='evidence' and '插入连接线' in result['answer']
    assert not result['grounding_check']['accepted']


def test_failed_draft_can_be_repaired_once_and_only_verified_text_is_published(tmp_path):
    class Repair(ProseModel):
        repairs=0
        def repair_answer(self,*args,**kwargs):
            self.repairs+=1
            return '蓝牙连接手机时，内录和降噪都不可用。[1]',{'input_tokens':30,'output_tokens':20}
    model=Repair('内录和降噪都可用。[99]');events=[]
    result=app(tmp_path,model).answer('蓝牙连接手机时内录和降噪是否可用？',sources=['Device.pdf'],emit=events.append)
    assert model.repairs==1 and result['grounding_check']['accepted']
    assert result['grounding_check']['repair_attempts']==1
    assert not any('[99]' in e.get('text','') for e in events)


def test_auxiliary_selector_filters_context_but_never_becomes_the_final_answer(tmp_path):
    class Filter(ProseModel):
        def select(self,q,units,cancel):return [2],{'input_tokens':25,'output_tokens':3}
        def compose(self,q,units,cancel,original_question=''):
            assert len(units)==1 and '300mAh' in units[0]['text']
            return '电池容量是300mAh。[1]',{'input_tokens':40,'output_tokens':10}
    agent=app(tmp_path,Filter('unused'));events=[]
    units=[dict(id=i,text='电池容量为300mAh。' if i==2 else f'其他模式的说明文字{i}。',citation=1,
                title='参数',section='s',procedure=False) for i in range(1,7)]
    state=dict(question='电池容量是多少',resolved_question='电池容量是多少',units=units,
               chunks=[Chunk('one','电池容量为300mAh。','Device.pdf',1,'参数')],
               task_coverage={},cancel=threading.Event(),warnings=[],trace=[],emit=events.append,
               started=__import__('time').perf_counter(),response_mode='answer')
    draft=agent._compose_answer(state)
    assert draft['answer']=='' and draft['draft_answer'].startswith('电池容量')
    assert draft['model_metrics']['input_tokens']==65
    assert not any(e['event'] in {'token','replace'} for e in events)


def test_evidence_only_mode_does_not_invoke_prose_or_review(tmp_path):
    model=ProseModel('unused')
    result=app(tmp_path,model).answer('蓝牙连接手机时内录是否可用？',sources=['Device.pdf'],response_mode='evidence')
    assert result['backend']=='evidence' and not model.calls


def test_internal_prompt_labels_never_become_user_visible_facts():
    units=[unit('内录和降噪功能不可用。',required=True)]
    claims,errors=parse_draft('必须保留其事实，可合并改述。[1]\n内录和降噪功能不可用。[1]',units)
    assert 'internal_prompt_scaffolding' in errors
    assert len(claims)==1 and '必须保留' not in claims[0]['text']


def test_task_understanding_preserves_unknown_concepts_and_numeric_conditions(tmp_path):
    class Rewrite(ProseModel):
        def rewrite_query(self,q,cancel):return '蓝牙连接手机时内录和降噪是否可用',{}
    model=Rewrite('unused');agent=app(tmp_path,model)
    state={'response_mode':'answer','question':'q','cancel':threading.Event(),'emit':lambda e:None,'trace':[],
           'started':__import__('time').perf_counter()}
    task='使用火星通信连接手机以后，是否还能进行内录并开启降噪功能'
    result={'status':'prepared','query':task,'resolved_question':task,'active_sources':['Device.pdf']}
    assert agent._understand_task(state,result)['query']==task
    numbered='使用蓝牙连接手机以后，录音超过5小时，是否还能进行内录并开启降噪'
    result={**result,'query':numbered,'resolved_question':numbered}
    assert agent._understand_task(state,result)['query']==numbered


def test_valid_task_understanding_preserves_the_original_retrieval_variant(tmp_path):
    class Rewrite(ProseModel):
        def rewrite_query(self,q,cancel):return '蓝牙连接手机后，内录和降噪是否可用',{'accepted':True}
    agent=app(tmp_path,Rewrite('unused'))
    import time
    state={'response_mode':'answer','question':'q','cancel':threading.Event(),'emit':lambda e:None,'trace':[],'started':time.perf_counter()}
    task='设备通过蓝牙连接到手机以后，能不能使用内录和降噪这两项功能'
    result={'status':'prepared','query':task,'resolved_question':task,'active_sources':['Device.pdf']}
    resolved=agent._understand_task(state,result)
    assert resolved['alternate_query']==task and '是否可用' in resolved['query']
    assert resolved['resolved_question']==task
    assert resolved['query_understanding']['rewritten']
