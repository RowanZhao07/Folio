"""General regressions for the failure classes found in the user test report."""
import pytest

from src.agent import ProductDocAgent
from src.chunker import Chunk
from src.config import Config
from src.dialogue import DialogueResolver
from src.evidence import EvidencePlanner, render_units, join_wrapped_headings
from src.indexer import BM25Index
from src.intent import parse_intent, procedural_question
from src.llm import BaseLLM, EvidenceSelectionError, TransformersLLM, parse_selection
from src.retriever import Retriever


def make_planner(*texts):
    index=BM25Index()
    for n,text in enumerate(texts):
        index.add(Chunk(str(n),text,'Device.pdf',n+1,''))
    index.build()
    return EvidencePlanner(index)


def test_generic_manual_words_do_not_support_an_unknown_task():
    p=make_planner('资料范围\n本手册收录驾驶和泊车操作。','连接设备\n按配对键连接设备。')
    assert not p.support('请根据产品手册教我制作草莓慕斯',p.index.chunks)['ok']
    recipe=make_planner('草莓慕斯\n本设备可用于制作草莓慕斯。')
    assert recipe.support('请根据产品手册教我制作草莓慕斯',recipe.index.chunks)['ok']


def test_prose_facts_are_atomic_but_numbered_conditions_stay_together():
    units=EvidencePlanner._units('本机可采样十二小时。\n短按按键开始，再次短按结束。\n连接电脑可导出文件。\n1. 如果指示灯闪烁，请先等待。\n然后点击确认。')
    assert len(units)==4
    assert '导出' not in units[1]
    assert '如果' in units[3] and '然后点击确认' in units[3]


def test_fact_selection_does_not_expand_the_whole_setup_procedure():
    units=[{'id':1,'text':'1. Open the control page.','citation':1,'section':'setup','procedure':True},
           {'id':2,'text':'2. Set a password of 8 to 20 characters.','citation':1,'section':'setup','procedure':True},
           {'id':3,'text':'3. Configure the wireless network.','citation':2,'section':'setup','procedure':True}]
    answer,ids=render_units(units,[2],complete=False)
    assert ids==[2] and 'wireless' not in answer
    _,ids=render_units(units,[2],complete=True)
    assert ids==[1,2,3]


def test_explicit_format_filters_other_formats_and_export_operations():
    p=make_planner('存储\n不同采样格式有不同的时长。')
    units=[{'id':1,'text':'12-bit格式可记录八小时。','citation':1,'section':'sampling','procedure':False},
           {'id':2,'text':'20-bit格式可记录六小时。','citation':1,'section':'sampling','procedure':False},
           {'id':3,'text':'连接电脑可导出文件。','citation':1,'section':'sampling','procedure':False}]
    focused=p.focus_units('20-bit格式可以记录多久？',units)
    assert len(focused)==1 and focused[0]['text']==units[1]['text'] and focused[0]['id']==1


def test_condition_and_its_remedy_stay_in_one_bullet():
    units=EvidencePlanner._units('• 等待超过两小时会自动断开。\n如需重新连接，请按重置键。\n• 设备只支持短距离传输。')
    assert len(units)==2 and '重置键' in units[0]


def test_lettered_substeps_are_completed_with_their_parent_operation():
    p=make_planner('连接设备\n1. 打开设备。\n• 如果仍然失败，请依次检查：\na. 打开连接开关。\nb. 更新控制软件。\nc. 重新设置连接密码。')
    chunks,units=p.plan('连接设备失败后完整检查步骤',['Device.pdf'],[],True)
    answer,_=render_units(units,[1],complete=True,include_notes=True)
    assert '更新控制软件' in answer and '重新设置连接密码' in answer


def test_short_ocr_logos_do_not_split_a_numbered_procedure():
    p=make_planner('如何充电\nUniti\n1．断开设备。\nJnitre\n2．连接交流电源。\nbot\n3．连接电池。',
                   '更换滤网\n用干布擦拭滤网。','存储\n存储空间为八百兆。')
    _,units=p.plan('完整充电接线顺序',['Device.pdf'],[],True)
    answer,_=render_units(units,[1],complete=True)
    assert '连接交流电源' in answer and '连接电池' in answer


def test_single_character_heading_wrap_is_joined_before_a_bullet():
    lines=join_wrapped_headings(['长时间存放要充多少小','时','• 按电量指示充电。'])
    assert lines[0]=='长时间存放要充多少小时' and len(lines)==2


def test_excluding_one_feature_does_not_drop_other_features_on_the_page():
    p=make_planner('导出\n• 可以用无线速传。\n• 可以用数据线连接电脑导出。',
                   '更换滤网\n用干布擦拭滤网。','存储\n存储空间为八百兆。')
    _,units=p.plan('不要无线速传，想用数据线导出',['Device.pdf'],[],False)
    assert units and any('数据线' in u['text'] for u in units)
    assert all('无线速传' not in u['text'] for u in units)


def test_address_question_keeps_url_near_the_target_setting():
    p=make_planner('设置控制密码\n密码支持8到20个字符。')
    units=[{'id':1,'text':'1. 打开 control.example 页面。','citation':1,'section':'setup','procedure':True},
           {'id':2,'text':'2. 设置控制密码，长度为8到20个字符。','citation':1,'section':'setup','procedure':True},
           {'id':3,'text':'3. 设置无线网络。','citation':2,'section':'setup','procedure':True},
           {'id':4,'text':'4. 在 accounts.example 注册账户。','citation':3,'section':'setup','procedure':True}]
    focused=p.focus_units('访问哪个地址设置控制密码，密码长度是多少？',units)
    assert [u['text'] for u in focused]==[units[0]['text'],units[1]['text']]


def test_procedural_intro_keeps_the_actions_but_fact_question_does_not():
    p=make_planner('连接设备\n配对方式用于传输数据。')
    units=[{'id':1,'text':'通过蓝牙连接手机可传输数据。','citation':1,'section':'pairing','procedure':False},
           {'id':2,'text':'1. 长按配对按键。','citation':1,'section':'pairing','procedure':True},
           {'id':3,'text':'2. 选择目标设备完成配对。','citation':1,'section':'pairing','procedure':True},
           {'id':4,'text':'蓝牙连接时不能独立存储。','citation':1,'section':'pairing','procedure':False}]
    focused=p.focus_units('如何通过蓝牙连接手机？',units)
    answer,ids=render_units(focused,[1],complete=True)
    assert '长按配对按键' in answer and '选择目标设备' in answer
    fact=p.focus_units('蓝牙连接时能独立存储吗？',units)
    assert len(fact)==1 and fact[0]['text']==units[3]['text']


def test_previous_numbered_operation_is_not_a_prerequisite():
    p=make_planner('连接设备\n1. 确保配对开关已打开。\n2. 等待连接成功。\n存储\n短按按键开始存储采样数据，再次短按停止。')
    chunks,_=p.plan('存储采样数据如何开始和停止',['Device.pdf'],[])
    assert chunks and all('配对开关' not in c.text for c in chunks)


def test_fact_questions_and_explicit_procedures_are_distinguished():
    assert not procedural_question('首次设置控制密码，地址和密码长度是多少？')
    assert not procedural_question('这种连接方式下还能保存吗？')
    assert procedural_question('请给出完整设置步骤。')
    assert procedural_question('如何开始和停止采样？')


def test_temporal_ellipsis_retains_the_operation_anchor():
    r=DialogueResolver(['石头_G10S_Pro.pdf'])
    first=r.resolve('石头 G10S Pro 怎样连接 APP？',None,[],{},[])
    second=r.resolve('那只有5GHz网络能连接吗？',None,first['active_sources'],first['dialogue_context'],[])
    third=r.resolve('等了一个多小时还没连，现在该怎么办？',None,second['active_sources'],second['dialogue_context'],[])
    assert '连接 APP' in third['resolved_question']
    assert '超过1小时' in parse_intent(third['resolved_question']).query


def test_selection_parser_accepts_fullwidth_ids_and_rejects_unknown_ids():
    assert parse_selection('编号：［１，２，２］',2)==[1,2]
    assert parse_selection('[]',2)==[]
    with pytest.raises(EvidenceSelectionError):parse_selection('[3]',2)
    with pytest.raises(EvidenceSelectionError):parse_selection('1 and 2',2)


def test_malformed_selection_retries_but_empty_selection_does_not():
    class Local(TransformersLLM):
        def __init__(self,replies):
            self.replies=iter(replies);self.calls=0
        def _stream(self,*args,**kwargs):
            self.calls+=1
            yield next(self.replies)
    units=[{'id':1,'text':'Record a sample.'},{'id':2,'text':'Export a sample.'}]
    model=Local(['bad response','[2]'])
    ids,metrics=model.select('How do I export?',units)
    assert ids==[2] and metrics['selection_attempts']==2
    empty=Local(['[]'])
    assert empty.select('Unsupported task',units)[0]==[] and empty.calls==1


def test_invalid_selection_fallback_is_focused_and_precisely_labelled(tmp_path):
    cfg=Config(data_dir=tmp_path,index_dir=tmp_path/'index',min_score=.1)
    p=make_planner('存储\n采样时长为十二小时。\n连接电脑可导出文件。',
                   '连接设备\n1. 打开配对开关。\n2. 选择设备。','更换电池\n请使用专用电池。')
    class Invalid(BaseLLM):
        def generate(self,*args):raise AssertionError('select expected')
        def select(self,*args,**kwargs):raise EvidenceSelectionError('invalid numbering')
    agent=ProductDocAgent(Retriever(p.index,cfg),Invalid(),cfg)
    result=agent.answer('采样时长是多少',sources=['Device.pdf'])
    assert result['status']=='generated' and result['backend']=='evidence'
    assert '十二小时' in result['answer'] and '导出' not in result['answer']
    assert '证据编号' in result['warnings'][0] and '模型暂不可用' not in result['warnings'][0]
    assert len(result['sources'])==1


def test_requested_limit_list_keeps_all_focused_constraints(tmp_path):
    cfg=Config(data_dir=tmp_path,index_dir=tmp_path/'index',min_score=.1)
    p=make_planner('采样限制\n• 采样时不得打开外壳。\n• 采样时必须保持静止。\n• 采样时间不能超过两小时。\n• 采样仅支持指定格式。',
                   '连接设备\n1. 打开配对开关。\n2. 选择设备。','更换电池\n请使用专用电池。')
    class FirstOnly(BaseLLM):
        def generate(self,*args):raise AssertionError('select expected')
        def select(self,*args,**kwargs):return [1],{}
    agent=ProductDocAgent(Retriever(p.index,cfg),FirstOnly(),cfg)
    result=agent.answer('采样有哪些限制？',sources=['Device.pdf'])
    assert result['status']=='generated'
    assert all(t in result['answer'] for t in ['不得打开外壳','必须保持静止','不能超过两小时','仅支持指定格式'])
