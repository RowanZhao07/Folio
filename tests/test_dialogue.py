"""Behavioral regressions for multi-turn scope and complete, cited procedures."""
from src.dialogue import DialogueResolver
from src.evidence import EvidencePlanner,render_units
from src.chunker import Chunk
from src.indexer import BM25Index

CATALOG=['石头_G10S_Pro.pdf','华为_WATCH_GT4.pdf','大疆_Osmo_Pocket_3.pdf',
         '大疆_DJI_Mic2_中文用户手册.pdf','问界_M9_驾驶.pdf','问界_M9_座舱.pdf']

def test_accessory_is_not_a_product_switch():
    r=DialogueResolver(CATALOG);scope=[CATALOG[2]]
    result=r.resolve('Pocket 3 已连接 DJI Mic2，为什么连不上 Mimo？',None,scope,{'topic':'激活'},[])
    assert result['active_sources']==scope and not result['product_changed']
    switched=r.resolve('换成 DJI Mic2，怎么连接手机？',None,scope,result['dialogue_context'],[])
    assert switched['active_sources']==[CATALOG[3]] and switched['product_changed']
    assert '激活' not in switched['query']

def test_followup_keeps_mode_but_new_topic_does_not_inherit_app():
    r=DialogueResolver(CATALOG)
    first=r.resolve('WATCH GT4 如何单次心率测量？',None,[],{},[])
    follow=r.resolve('这次测完的数据同步到手机吗？',None,first['active_sources'],first['dialogue_context'],[])
    assert '单次心率' in follow['query']
    result=r.resolve('WiFi连接失败要检查什么？',None,[CATALOG[0]],{'topic':'下载 APP'},[])
    assert '下载' not in result['query']

def test_unknown_model_and_chapter_grouping():
    r=DialogueResolver(CATALOG)
    assert r.resolve('石头 G99 怎么连接？',None,[],{},[])['status']=='clarification'
    result=r.resolve('M9 预约充电怎么操作？',None,[],{},[])
    assert result['status']=='prepared' and set(result['active_sources'])==set(CATALOG[-2:])


def test_accessory_depth_rating_is_not_an_unavailable_camera_model():
    resolver=DialogueResolver(['大疆_Osmo_Action_5_Pro.pdf'])
    result=resolver.resolve('Osmo Action 5 Pro 配上 Osmo Action 60 米防水壳有什么区别',None,[],{},[])
    assert result['status']=='prepared'
    assert resolver.resolve('Osmo Action 77 怎么连接',None,[],{},[])['status']=='clarification'

def test_explicit_scope_does_not_silently_answer_other_product():
    r=DialogueResolver(CATALOG)
    assert r.resolve('Mic2 怎么连接？',[CATALOG[0]],[],{},[])['status']=='clarification'

def test_section_continuation_keeps_last_step_and_excludes_similar_task():
    idx=BM25Index()
    for page,text in [(1,'目录\n双面单元卡纸\n2'),(2,'11.1. 双面单元卡纸\n1. 取出单元。\n2. 从底部取出卡纸。'),
                      (3,'3. 装回单元。\n4. 检查后关闭前盖恢复打印。\n11.2. 双面单元设置\n1. 调整纸张尺寸。')]:
        idx.add(Chunk(str(page),text,'manual.pdf',page,''))
    idx.build();planner=EvidencePlanner(idx)
    chunks,units=planner.plan('双面单元卡纸的完整顺序',['manual.pdf'],[],True)
    assert {c.page_no for c in chunks}=={2,3}
    assert all('调整纸张' not in c.text for c in chunks)
    answer,selected=render_units(units,[next(u['id'] for u in units if '取出单元' in u['text'])])
    assert answer.index('取出单元')<answer.index('装回单元')<answer.index('关闭前盖')
    assert '[2]' in answer

def test_adjacent_heart_modes_stay_separate():
    idx=BM25Index()
    idx.add(Chunk('1','单次心率测量\n1 关闭连续测量。\n2 进入心率。\n数据不同步。\n连续测量心率\n开启后连续记录。','manual.pdf',1,''));idx.build()
    chunks,_=EvidencePlanner(idx).plan('单次心率测量以后数据能同步吗',['manual.pdf'],[],True)
    assert '数据不同步' in chunks[0].text and '开启后连续记录' not in chunks[0].text
