"""Task/format separation, product introductions and honest partial answers."""
import pytest
from src.agent import ProductDocAgent
from src.chunker import Chunk
from src.config import Config
from src.dialogue import DialogueResolver
from src.evidence import EvidencePlanner
from src.indexer import BM25Index
from src.intent import task_question,requested_facets,overview_question
from src.llm import RuleBasedLLM
from src.retriever import Retriever


@pytest.mark.parametrize('suffix',[
    '请给出原文依据。','请分别回答并给出原文依据。','请提供手册出处和页码。',
    '请用表格回答。','请分别说明。',
    '请配对应安装图。',
])
def test_output_instructions_do_not_become_missing_product_concepts(suffix):
    question='连接手机后能否降噪？'
    assert task_question(question+suffix)=='连接手机后能否降噪'


def test_substantive_negation_quantities_and_named_objects_survive():
    question='请勿关闭5V供电，原文提到的控制器是否支持XenofluxXYZ？'
    task=task_question(question)
    assert '请勿关闭5V供电' in task and '原文提到的控制器' in task and 'XenofluxXYZ' in task
    assert not overview_question('介绍如何关闭自动填充')


def test_complete_product_alias_does_not_leave_the_brand_as_the_task():
    resolver=DialogueResolver(['华为_WATCH_GT4.pdf','华为_Pura70_Ultra.pdf'])
    result=resolver.resolve('简单介绍一下华为 WATCH GT4',None,[],{},[])
    assert result['active_sources']==['华为_WATCH_GT4.pdf']
    assert overview_question(result['query'])
    result=resolver.resolve('WATCH GT4 怎样连接华为运动健康',None,[],{},[])
    assert '华为运动健康' in result['query']


@pytest.mark.parametrize('expression',['是什么','是什么产品','是干什么的','主要有什么功能'])
def test_product_identity_questions_use_overview_without_swallowing_feature_questions(expression):
    resolver=DialogueResolver(['奔图_P3300系列_中文用户指南.pdf'])
    resolved=resolver.resolve('奔图 P3300'+expression,None,[],{},[])
    assert overview_question(resolved['resolved_question'])
    assert not overview_question('独立录音是什么')
    assert not overview_question('说明如何打开一个功能')


@pytest.mark.parametrize('name',[
    'HUAWEI WATCH GT 4','huawei watch gt4','HUAWEI_WATCH_GT_4','华为 WATCH GT 4',
    'HUAWEI Pura 70 Ultra',
])
def test_english_and_chinese_product_names_enter_the_same_overview_path(name):
    resolver=DialogueResolver(['华为_WATCH_GT4.pdf','华为_Pura70_Ultra.pdf'])
    expected='华为_Pura70_Ultra.pdf' if 'Pura' in name else '华为_WATCH_GT4.pdf'
    result=resolver.resolve('简单介绍一下'+name,None,[],{},[])
    assert result['active_sources']==[expected]
    assert overview_question(result['resolved_question'])


def test_english_brand_alias_keeps_app_names_and_specific_operations():
    resolver=DialogueResolver(['华为_WATCH_GT4.pdf','华为_Pura70_Ultra.pdf'])
    result=resolver.resolve('HUAWEI WATCH GT 4 怎样连接 HUAWEI Health',None,[],{},[])
    assert result['active_sources']==['华为_WATCH_GT4.pdf']
    assert 'HUAWEI Health' in result['query']
    assert not overview_question(result['query'])
    result=resolver.resolve('介绍一下 HUAWEI WATCH GT 4 如何测量心率',None,[],{},[])
    assert not overview_question(result['query'])


def test_product_overview_after_a_procedure_does_not_inherit_its_topic(tmp_path):
    index=BM25Index()
    for n,text in enumerate([
        '产品概述\n设备采用彩色屏幕，支持全屏触摸以及上滑、下滑操作。',
        '运动功能\n设备支持跑步、骑行和健身等多种运动模式，可记录运动数据。',
        '蓝牙连接\n1. 长按按键开机。\n2. 选择蓝牙设备配对。',
    ],1):index.add(Chunk(str(n),text,'华为_WATCH_GT4.pdf',n,''))
    index.build()
    cfg=Config(data_dir=tmp_path,index_dir=tmp_path/'index',llm_backend='rule',min_score=.1,min_coverage=0)
    app=ProductDocAgent(Retriever(index,cfg),RuleBasedLLM(),cfg)
    result=app.answer('简单介绍一下HUAWEI WATCH GT 4',active_sources=['华为_WATCH_GT4.pdf'],
        dialogue_context={'topic':'如何蓝牙连接'},history=[{'role':'user','content':'如何蓝牙连接'}])
    assert result['status']=='generated'
    assert '彩色屏幕' in result['answer'] and '运动模式' in result['answer']
    assert '配对' not in result['answer'] and '长按按键' not in result['answer']


def test_parallel_operations_are_not_lost_inside_one_comma_clause():
    q='怎样查看已保存的账号密码、关闭自动填充，并开启密码保险箱的同步？请分别回答。'
    assert requested_facets(q)==['怎样查看已保存的账号密码','关闭自动填充','开启密码保险箱的同步']
    assert len(requested_facets('先检查电池、电源和插头，再重新启动设备'))==1
    assert len(requested_facets('它支持有线连接吗？还是必须蓝牙？'))==1
    assert len(requested_facets('怎样禁止指定设备访问网站？不要修改上网时间规则，请说明完整流程。'))==1
    assert len(requested_facets('错误42左右两侧如何处理？只针对错误42回答。'))==1


def agent(tmp_path,*passages):
    index=BM25Index()
    for n,text in enumerate(passages,1):index.add(Chunk(str(n),text,'Device.pdf',n,''))
    index.build()
    cfg=Config(data_dir=tmp_path,index_dir=tmp_path/'index',llm_backend='rule',min_score=.1,min_coverage=0)
    return ProductDocAgent(Retriever(index,cfg),RuleBasedLLM(),cfg)


def test_two_independent_repairs_both_have_evidence_and_named_sections(tmp_path):
    app=agent(tmp_path,'键盘无法正常工作\n1. 检查键盘连接。\n2. 重新启动设备。',
              '键盘背光无法正常工作\n1. 按组合键调整键盘背光。\n2. 更新键盘驱动程序。')
    result=app.answer('键盘无法正常工作怎么办？键盘背光无法正常工作怎么办？',sources=['Device.pdf'])
    assert result['status']=='generated' and result['task_coverage']['complete']
    assert '检查键盘连接' in result['answer'] and '调整键盘背光' in result['answer']
    assert {s['page_no'] for s in result['sources']}=={1,2}
    assert '适用章节' in result['answer']


def test_missing_subtask_is_reported_without_fabricating_or_hiding_other_answer(tmp_path):
    app=agent(tmp_path,'连接电脑\n1. 使用数据线连接电脑。\n2. 选择文件传输。')
    result=app.answer('怎样连接电脑？怎样启用XenofluxXYZ？',sources=['Device.pdf'])
    assert result['status']=='generated' and not result['task_coverage']['complete']
    assert '使用数据线连接电脑' in result['answer']
    assert '以下子问题未作答' in result['answer']
    assert result['warnings'] and not result['task_coverage']['facets'][1]['covered']


def test_product_overview_uses_descriptions_instead_of_one_howto(tmp_path):
    app=agent(tmp_path,
        '产品概述\n本产品采用双通道无线收音设计，支持同时录制两个音源的声音。',
        '操作方式\n设备支持彩色触摸屏和旋钮，可用于选择应用和调整显示内容。',
        '无线连接\n设备具备无线通信功能，可用于连接手机和传输录音文件。',
        '升级步骤\n1. 连接电脑。\n2. 按升级按钮。')
    result=app.answer('简单介绍一下这款产品',sources=['Device.pdf'])
    assert result['status']=='generated'
    assert '双通道' in result['answer'] and '彩色触摸屏' in result['answer']
    assert '按升级按钮' not in result['answer']
    assert len(result['sources'])>=2


def test_overview_includes_literal_cover_identity_even_without_a_supports_sentence():
    index=BM25Index()
    index.add(Chunk('cover','Example Z200\n黑白激光打印机\n用户指南','Device.pdf',1,''));index.build()
    chunks,units=EvidencePlanner(index).overview(['Device.pdf'])
    assert units and units[0]['identity'] and '黑白激光打印机' in units[0]['text']
    assert chunks[0].page_no==1 and '用户指南' not in units[0]['text']
    index=BM25Index();index.add(Chunk('cover','G10S Pro 自清洁扫拖机器人 使用说明书','Device.pdf',1,''));index.build()
    _,units=EvidencePlanner(index).overview(['Device.pdf'])
    assert units and units[0]['identity'] and '扫拖机器人' in units[0]['text']
    index=BM25Index();index.add(Chunk('toc','目 录\n亮点功能\n1\n使用屏幕\n2','Device.pdf',1,''));index.build()
    _,units=EvidencePlanner(index).overview(['Device.pdf'])
    assert not any(u.get('identity') for u in units)


def test_requesting_a_quote_does_not_change_the_supported_fact(tmp_path):
    app=agent(tmp_path,'蓝牙连接\n蓝牙连接手机时，内录和降噪功能不可用。')
    plain=app.answer('蓝牙连接手机时，内录和降噪功能是否可用？',sources=['Device.pdf'])
    quoted=app.answer('蓝牙连接手机时，内录和降噪功能是否可用？请给出原文依据。',sources=['Device.pdf'])
    assert plain['status']==quoted['status']=='generated'
    assert '不可用' in quoted['answer'] and quoted['sources']


def test_a_labelled_single_fact_does_not_expand_neighbouring_operations():
    index=BM25Index();index.add(Chunk('one','提示\n• 开始录音：短震。\n• 停止录音：双震。','Device.pdf',1,''));index.build()
    _,units=EvidencePlanner(index).plan('停止录音会怎样震动',['Device.pdf'],[])
    assert len(units)==1 and '双震' in units[0]['text'] and '短震' not in units[0]['text']


def test_duration_note_is_not_mixed_with_flattened_table_numbers():
    index=BM25Index()
    index.add(Chunk('one','配比表\n各15g 各25g 40g 温馨提示：豆类食材提前浸泡18min可使食材松软。','Device.pdf',1,''))
    index.build()
    _,units=EvidencePlanner(index).plan('豆类食材建议提前浸泡多久',['Device.pdf'],[])
    assert len(units)==1 and units[0]['text']=='豆类食材提前浸泡18min可使食材松软。'
    assert '25g' not in units[0]['text']


@pytest.mark.parametrize('question',['清洁键盘的完整步骤','清洁键盘应该怎样排查处理？'])
def test_complete_steps_keep_their_external_and_internal_device_conditions(tmp_path,question):
    app=agent(tmp_path,'清洁键盘\n1. 清洁键盘。\n• 对于外接键盘：\na. 拔下连接线。\n• 对于集成键盘：\na. 关闭计算机。')
    result=app.answer(question,sources=['Device.pdf'],response_mode='evidence')
    assert '对于外接键盘' in result['answer'] and '对于集成键盘' in result['answer']


def test_identical_text_on_two_pages_keeps_its_valid_explicit_source():
    chunks=[Chunk('a','先打开控制面板。','Device.pdf',3,''),Chunk('b','先打开控制面板。','Device.pdf',9,'')]
    assert ProductDocAgent._cite_excerpt('先打开控制面板。 [2]',chunks)=='先打开控制面板。 [2]'
