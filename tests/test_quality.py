"""General failure classes; fixtures use invented manuals, never evaluation answers."""
from pathlib import Path
import threading
from src.intent import parse_intent
from src.evidence import EvidencePlanner,render_units
from src.indexer import BM25Index
from src.chunker import Chunk
from src.ocr import reading_order
from src.agent import ProductDocAgent
from src.config import Config
from src.llm import BaseLLM
from src.retriever import Retriever
from src.store import ConversationStore

def planner(*texts):
    index=BM25Index()
    for n,text in enumerate(texts,1):index.add(Chunk(str(n),text,'test.pdf',n,''))
    index.build();return EvidencePlanner(index)

def test_contrast_excludes_target_but_negative_question_is_preserved():
    intent=parse_intent('我要加载先前保存的配置，不是出厂默认值。')
    assert '出厂' not in intent.query and '加载' in intent.actions and '保存' not in intent.actions
    assert intent.conflicts('选择 Load Factory Defaults。')
    assert not intent.conflicts('选择 Load Custom Defaults。')
    assert not parse_intent('不能连接蓝牙吗？').excluded
    assert '充电' not in parse_intent('可以使用另一种充电器吗？').actions
    assert {'入水前','出水后'}<=set(parse_intent('下水前和出水后的要求').actions)
    other=parse_intent('不要清空存储卡，而是导出照片')
    assert other.excluded==('清空存储卡',) and '导出照片' in other.query

def test_unknown_identifier_cannot_be_rescued_by_generic_operation_words():
    p=planner('使用限制\n设备运行时注意安全。支持更换滤网。','清洁滤网\n用清水清洗后晾干。')
    chunks=p.index.chunks
    assert not p.support('设备能够运行 XenofluxXYZ 推理任务吗',chunks)['ok']
    assert p.support('滤网怎样清洁',chunks)['ok']

def test_bulleted_substeps_stay_in_one_procedure_and_header_is_not_answer():
    p=planner('暂停和退出任务\n方法\n●暂停：点击暂停。\n●恢复：点击继续。\n●退出：\n• 点击退出按钮。\n• 等待三分钟自动结束。\n其他功能\n说明。')
    chunks,units=p.plan('暂停和退出任务的完整步骤',['test.pdf'],[],True)
    answer,_=render_units(units,[1],complete=True,include_notes=True)
    assert '点击继续' in answer and '点击退出按钮' in answer and '三分钟' in answer
    assert all(u['text']!='暂停和退出任务 方法' for u in units)

def test_parent_prerequisite_survives_child_heading():
    p=planner('资料传输\n此功能仅支持系统版本 10 以上。\n连接设备\n1. 打开蓝牙。\n2. 选择目标设备。',
              '清洁外壳\n用干布清洁外壳。')
    chunks,_=p.plan('连接设备需要哪些前提',['test.pdf'],[],True)
    assert any('版本 10' in c.text for c in chunks)

def test_ocr_columns_are_not_interleaved_and_no_box_is_lost():
    def box(x,y,w,text):return ([[x,y],[x+w,y],[x+w,y+12],[x,y+12]],text,.99)
    records=[box(10,10,70,'左栏第一行'),box(130,10,70,'右栏第一行'),box(10,28,70,'左栏第二行'),box(130,28,70,'右栏第二行')]
    assert [b[4] for b in reading_order(records)]==['左栏第一行','左栏第二行','右栏第一行','右栏第二行']

def test_repeated_page_heading_keeps_continued_procedure_together():
    p=planner('装载纸张\n1. 打开盖子。\n2. 放入纸张。','装载纸张\n3. 合上盖子。\n4. 按确认按钮。')
    chunks,units=p.plan('装载纸张完整步骤',['test.pdf'],[],True)
    answer,_=render_units(units,[2],complete=True)
    assert {c.page_no for c in chunks}=={1,2}
    assert '打开盖子' in answer and '按确认按钮' in answer

def test_refusal_preserves_identified_product_without_inheriting_rejected_topic(tmp_path):
    store=ConversationStore(tmp_path/'sessions.db');sid=store.create()['id']
    store.append(sid,'assistant','旧回答',{'status':'generated','active_sources':['old.pdf'],'dialogue_context':{'topic':'旧主题'}})
    store.append(sid,'assistant','没有依据',{'status':'no_answer','active_sources':['new.pdf'],'product_changed':True,'dialogue_context':{'topic':'无依据任务'}})
    saved=store.get(sid)
    assert saved['active_sources']==['new.pdf'] and saved['dialogue_context']=={}

def test_shared_cancel_control_does_not_mix_unrelated_operations():
    p=planner('电池预约充电\n预约充电时可设置时间。如需取消充电预约，请关闭充电预约开关。',
              '预约更新\n1. 点击预约更新。\n2. 需要取消预约时点击取消预约。')
    chunks,_=p.plan('取消预约充电怎么操作',['test.pdf'],[],False)
    assert chunks and all('更新' not in c.text for c in chunks)

def test_selector_empty_and_cancel_do_not_become_evidence_success(tmp_path):
    cfg=Config(data_dir=tmp_path,index_dir=tmp_path/'index',min_score=.1)
    index=BM25Index()
    for i,text in enumerate(['清洁滤网\n用清水清洗滤网后晾干。','连接蓝牙\n点击配对按钮。','更换电池\n关闭电源。']):
        index.add(Chunk(str(i),text,'test.pdf',i+1,''))
    index.build()
    class Select(BaseLLM):
        def generate(self,*args):raise AssertionError('selection expected')
        def select(self,*args,**kwargs):return [],{}
    agent=ProductDocAgent(Retriever(index,cfg),Select(),cfg)
    assert agent.answer('清洁滤网',sources=['test.pdf'])['status']=='no_answer'
    class Cancel(Select):
        def select(self,q,units,cancel,**kwargs):cancel.set();raise ValueError('cancelled partial selection')
    agent.llm=Cancel();events=[]
    result=agent.answer('清洁滤网',sources=['test.pdf'],emit=events.append,cancel=threading.Event())
    assert result['status']=='cancelled' and not result['warnings']
    assert not any(e['event']=='replace' for e in events)
