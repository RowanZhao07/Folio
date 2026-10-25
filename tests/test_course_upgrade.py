"""Regressions for document completeness, conditional facts and follow-up scope."""
import hashlib
import json
from pathlib import Path
import pytest

from src.chunker import Chunk,bound_embedding_tokens
from src.dialogue import DialogueResolver
from src.evidence import EvidencePlanner
from src.indexer import BM25Index
from src.intent import question_parts,procedural_question
from src.loader import Document,PageText,load_pdf
from src.pipeline import reviewed_text_corrections


def planner(*texts):
    index=BM25Index()
    for n,text in enumerate(texts):index.add(Chunk(str(n),text,'Device.pdf',n+1,''))
    index.build()
    return EvidencePlanner(index)


def test_encoder_budget_preserves_tail_and_source_identity():
    class Encoder:
        def encode(self,text,add_special_tokens=True):return [0]*(len(text.encode('utf-8'))+2)
    original='第一段说明。\n第二段包含参数12.5V，以及完整的尾部条件。'*7
    chunks=bound_embedding_tokens([Chunk('id',original,'Device.pdf',7,'供电条件')],Encoder(),65)
    assert ''.join(c.text for c in chunks)==original
    assert all(c.token_len<=65 and c.source=='Device.pdf' and c.page_no==7 and c.section=='供电条件' for c in chunks)


def test_single_section_library_still_retrieves_a_real_match():
    index=BM25Index();index.add(Chunk('one','充电前请关闭控制器。','Device.pdf',1,'充电'));index.build()
    hits=index.search('控制器充电')
    assert hits and hits[0][0].chunk_id=='one' and hits[0][1]>0


def test_page_copyright_does_not_turn_the_next_heading_into_wrapped_prose():
    p=planner('连接蓝牙设备\n1. 打开蓝牙。\n2. 完成配对。',
              '设备用户手册\n© 2026 Example Corporation 版权所有\n发射器独立录音\n开启后，短按录音键开始，再次短按停止。')
    assert any(s.title=='发射器独立录音' and s.fragments[0][0]==2 for s in p.sections)


def test_numeric_question_does_not_replace_the_answer_with_an_exact_label():
    p=planner('电池功能\n放置3天后电量为96%，放置9天后电量为60%。',
              '电量\n0%-50%\n51%-100%')
    chunks,_=p.plan('3天和9天分别会放到多少电量？',['Device.pdf'],[])
    assert any('96%' in c.text and '60%' in c.text for c in chunks)


def test_search_synonym_keeps_a_conditional_prohibition_available():
    p=planner('发射器独立录音\n短按开始独立录音。',
              '发射器连接蓝牙设备\n蓝牙连接手机状态下，内录和降噪功能不可用。')
    _,units=p.plan('发射器连接蓝牙设备；追问：这种连接方式下还能内录和降噪吗？',['Device.pdf'],[])
    assert any('功能不可用' in u['text'] for u in units)


def test_product_descriptor_is_stripped_after_a_switch_prefix():
    r=DialogueResolver(['华为_Pura70_Ultra_HarmonyOS5_中文用户指南.pdf'])
    result=r.resolve('改问华为 Pura70 Ultra，怎样切换繁体输入？',None,[],{},[])
    assert 'Ultra' not in result['query'] and 'Pura70' not in result['query']


def test_format_limit_subquestion_does_not_erase_start_stop_instruction():
    p=planner('独立录音\n短按录音键开始录音，再次短按停止录音。\n24-bit格式可录14小时，每31分钟分割文件。\n32-bit格式可录11小时，每23分钟分割文件。')
    _,units=p.plan('独立录音怎么开始和停止？24-bit格式能录多久？',['Device.pdf'],[])
    assert any('再次短按停止' in u['text'] and u.get('required') for u in units)
    assert any('14小时' in u['text'] for u in units)


def test_short_reviewed_figure_requires_the_whole_instruction_line():
    from src.figures import _match_step
    step='找到「设置」，点进去。'
    assert _match_step(step,'1. 找到「设置」，点进去。 [1]',reviewed=True) is not None
    assert _match_step(step,'1. 找到「设置」，点进去。 [1]') is None
    assert _match_step(step,'1. 找到「设置」，点进去之后关闭另一功能。 [1]',reviewed=True) is None


def test_periodic_table_keeps_only_the_requested_component_row():
    p=planner('日常维护\n软胶主刷\n每2周清理\n每6-12个月\n边刷\n每1个月清理\n每3-6个月\n滤网\n每2周清理\n每6-12个月')
    _,units=p.plan('软胶主刷多久清理和更换？',['Device.pdf'],[])
    assert any('每2周' in u['text'] and '6-12个月' in u['text'] for u in units)
    assert all('边刷' not in u['text'] and '滤网' not in u['text'] for u in units)


def test_identical_source_passages_are_not_offered_twice_to_the_model():
    p=planner('繁体输入\n进入常用功能，点亮繁体输入即可。\n进入常用功能，点亮繁体输入即可。')
    _,units=p.plan('如何开启繁体输入？',['Device.pdf'],[])
    texts=[u['text'] for u in units]
    assert len(texts)==len(set(texts))


def test_recommended_and_maximum_duration_are_separate_subquestions():
    assert len(question_parts('保温可持续多久，建议保温时间多久为佳？'))==2
    p=planner('保温\n1、功能结束后会进入保温。\n2、温度在65摄氏度以上。\n3、可实现24小时保温。\n4、建议保温时间在5小时内为佳。')
    _,units=p.plan('保温可持续多久，建议保温时间多久为佳？',['Device.pdf'],[])
    assert any('24小时' in u['text'] for u in units) and any('5小时' in u['text'] for u in units)


def test_storage_speed_grade_uses_the_manuals_technical_term():
    from src.intent import parse_intent
    assert 'Speed Grade' in parse_intent('存储卡需要什么速度等级？').query
    p=planner('存储\n请使用UHS-I Speed Grade 3或以上规格的microSD卡。',
              '导出\n影像传输速度最高为30 MB/s。')
    chunks,_=p.plan('microSD卡推荐什么速度等级？',['Device.pdf'],[])
    assert chunks and 'Speed Grade' in chunks[0].text






def test_graphic_button_label_does_not_split_controller_instructions():
    p=planner('控制器充电\nUSB\nSTART\n1. 连接充电器。\n2. 充电前确保处于关闭状态。\n3. 灯全部常亮表示充满。')
    chunks,units=p.plan('控制器充电前应处于什么状态？充满是什么灯？',['Device.pdf'],[],True)
    assert any('关闭状态' in u['text'] for u in units)
    assert any('全部常亮' in u['text'] for u in units)


def test_explicit_protection_condition_beats_generic_operation():
    p=planner('采集保护\n开启后，不能通过采集按键停止采样。',
              '普通采样\n按一次采集按键开始，再次按下停止采样。')
    chunks,units=p.plan('开启采集保护后还能按键停止采样吗？',['Device.pdf'],[])
    assert units and all('再次按下' not in u['text'] for u in units)
    assert any('不能通过' in u['text'] for u in units)


def test_named_modes_are_all_available_for_comparison():
    p=planner('稳定模式\n此模式保持画面水平。\n锁定模式\n此模式锁定俯仰。\n自由模式\n此模式允许画面转动。')
    _,units=p.plan('稳定模式、锁定模式和自由模式有什么区别？',['Device.pdf'],[],True)
    assert all(any(word in u['text'] for u in units) for word in ['保持画面水平','锁定俯仰','允许画面转动'])


def test_app_brand_is_not_stripped_with_product_manufacturer():
    r=DialogueResolver(['石头_G10S_Pro.pdf'])
    z=r.resolve('石头G10S Pro怎样连接石头APP？',None,[],{},[])
    assert '石头APP' in z['resolved_question']


def test_followup_uses_new_setting_and_grounded_topic():
    r=DialogueResolver(['大疆_Osmo_Pocket_3.pdf'])
    context={'topic':'180°全景模式拍几张','evidence_topic':'全景'}
    z=r.resolve('换成3×3模式呢？',None,['大疆_Osmo_Pocket_3.pdf'],context,[])
    assert '全景' in z['resolved_question'] and '3×3' in z['resolved_question']
    assert '180' not in z['resolved_question']


def test_compound_question_preserves_second_limit():
    p=planner('静音打印\n开启后以低速度打印。\n1. 打开系统设置。\n2. 选择静音打印。')
    _,units=p.plan('怎样开启静音打印？速度会变吗？',['Device.pdf'],[],True)
    assert any('低速度' in u['text'] and u.get('required') for u in units)
    assert any('打开系统设置' in u['text'] for u in units)
    assert len(question_parts('如何设置？最多多少个？'))==2


def test_forgetting_password_is_not_a_full_initial_setup_request():
    assert not procedural_question('密码忘记了，应该怎么处理？')
    p=planner('修改密码\n1. 输入旧密码。\n2. 输入新密码。',
              '登录\n若忘记密码，请点击忘记密码恢复设置。')
    _,units=p.plan('密码忘记了，登录页面怎么处理？',['Device.pdf'],[])
    assert any('忘记密码' in u['text'] for u in units)


def test_reviewed_transcription_is_bound_to_original_source(tmp_path):
    source=tmp_path/'Device.pdf';source.write_bytes(b'original source')
    doc=Document('Device.pdf',source,[PageText(1,'电源5VI3A')])
    config=tmp_path/'corrections.json'
    config.write_text(json.dumps({'documents':{'Device.pdf':{'sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'pages':{'1':[{'original':'5VI3A','replacement':'5V/3A'}]}}}}),encoding='utf-8')
    assert len(reviewed_text_corrections(doc,config))==1
    assert doc.pages[0].text=='电源5V/3A'
    source.write_bytes(b'revised source')
    with pytest.raises(ValueError):reviewed_text_corrections(doc,config)


def test_mixed_native_and_textless_facing_page_is_marked_for_ocr(tmp_path):
    import pymupdf
    path=tmp_path/'mixed.pdf'
    with pymupdf.open() as pdf:
        page=pdf.new_page(width=840,height=595)
        page.insert_text((30,80),'Native instructions and conditions. '*5,fontsize=9)
        page.insert_text((30,120),'Operation details. '*7,fontsize=9)
        pdf.save(path)
    doc=load_pdf(path)
    assert doc.pages[0].text and doc.pages[0].ocr_regions
    assert any(rect[0]>=400 for rect in doc.pages[0].ocr_regions)




def test_header_without_source_claims_is_not_a_grounded_answer():
    from src.agent import ProductDocAgent
    assert ProductDocAgent._cite_excerpt('**操作步骤**',[]) is None


def test_index_revision_check_detects_same_size_same_timestamp_change(tmp_path):
    import os
    from src.config import Config
    from src.maintenance import verify_index_sources,IndexRevisionError
    data=tmp_path/'manuals';data.mkdir();index=tmp_path/'idx';index.mkdir()
    source=data/'Device.pdf';source.write_bytes(b'version0');stat=source.stat()
    manifest={'files':[{'name':source.name,'size':stat.st_size,'mtime_ns':stat.st_mtime_ns,
        'sha256':hashlib.sha256(source.read_bytes()).hexdigest()}]}
    (index/'manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
    cfg=Config(data_dir=data,index_dir=index);verify_index_sources(cfg)
    source.write_bytes(b'version1');os.utime(source,ns=(stat.st_atime_ns,stat.st_mtime_ns))
    with pytest.raises(IndexRevisionError):verify_index_sources(cfg)


def test_requested_off_state_is_chosen_from_a_documented_toggle(tmp_path):
    from src.agent import ProductDocAgent
    from src.config import Config
    from src.retriever import Retriever
    from src.llm import BaseLLM
    p=planner('节能模式\n1. 进入节能设置。\n2. 开启/关闭节能模式。')
    class Local(BaseLLM):
        def generate(self,*args):return '2. 开启/关闭节能模式。 [1]'
    cfg=Config(data_dir=tmp_path,index_dir=tmp_path/'idx',min_score=.1,min_coverage=0)
    result=ProductDocAgent(Retriever(p.index,cfg),Local(),cfg).answer('现在不需要节能了，怎样关闭节能模式？',sources=['Device.pdf'])
    assert '关闭节能模式' in result['answer'] and '开启/关闭' not in result['answer']
    assert result['selection']['controlled_operation']
