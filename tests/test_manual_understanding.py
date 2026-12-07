"""Regression probes for document navigation, scenario questions and PDF wraps."""
import json

import pytest

from src.chunker import Chunk
from src.dialogue import DialogueResolver
from src.evidence import EvidencePlanner, render_units
from src.grounding import parse_draft, render_claims
from src.indexer import BM25Index
from src.intent import overview_question
from src.manual_overview import chapter_passage, indexed_overviews
from src.tokenizer import join_pdf_lines, preview_text


@pytest.mark.parametrize('question', [
    '向我介绍一下大疆Osmo Pocket 3', 'Pocket 3 能干啥？', '给我讲讲 DJI Pocket 3',
    '大疆 Pocket 3 有哪些功能？', '能不能给我简单介绍一下 Osmo Pocket 3？',
])
def test_spoken_product_question(question):
    source = '大疆_Osmo_Pocket_3.pdf'
    result = DialogueResolver([source]).resolve(question, None, [], {}, [])
    assert result['active_sources'] == [source]
    assert overview_question(result['resolved_question'])


def test_follow_up_can_ask_for_an_overview_or_a_specific_feature():
    source = '大疆_Osmo_Pocket_3.pdf'
    resolver = DialogueResolver([source])
    result = resolver.resolve('给我介绍一下它', None, [source], {'topic':'充电'}, [])
    assert overview_question(result['resolved_question'])
    assert not overview_question('向我介绍一下它的智能跟随')
    assert not overview_question('介绍一下怎么关闭它')
    assert resolver.resolve('Pocket 7 能干啥', None, [], {}, [])['status'] == 'clarification'


def test_real_intro_survives_numbered_diagram_and_preserves_boundaries():
    source = '示例_Z9.pdf'
    idx = BM25Index()
    idx.add(Chunk('copyright', '本公司所有商标均受保护。', source, 2, '声明'))
    idx.add(Chunk('intro', '产品概述\nZ9 手持相机可以在多种场景下实现稳定\n画面拍摄。\n'
                  '旋转屏幕就能预览拍摄画\n面，并切换横竖拍模式。\n认识 Z9\n' +
                  '\n'.join(str(n) for n in range(20)), source, 5, ''))
    idx.build()
    chunks, units = EvidencePlanner(idx).overview([source])
    assert [c.page_no for c in chunks] == [5]
    assert '稳定画面' in chunks[0].text and '拍摄画面' in chunks[0].text
    assert len(units) == 2 and all(u['citation'] == 1 for u in units)


def test_editorial_locators_are_not_answers_and_fail_closed_on_revision(tmp_path):
    source = 'X.pdf'
    path = tmp_path / 'overview_sections.json'
    path.write_text(json.dumps({source:[dict(page=7, topic='屏幕', start='旋转', end='取景。')]}), 'utf8')
    assert not indexed_overviews(tmp_path/'manuals', {(source, 7):'该页已修改'})
    pages = {(source, 7):'前言\n旋转屏幕可以横向取\n景。\n其他'}
    assert indexed_overviews(tmp_path/'manuals', pages)[source][0].text == '旋转屏幕可以横向取景。'


def test_standalone_pdf_step_numbers_do_not_end_the_chapter():
    page = '3.2\n设置访客网络\n1.\n打开浏览器并登录管理页面。\n2.\n选择访客网络。'
    assert '选择访客网络' in chapter_passage(('demo', 35, '设置访客网络'), {('demo', 35):page})


def test_pdf_spaces_survive_only_where_meaningful():
    assert join_pdf_lines('Osmo Pocket\n3 的安装间距为 15 mm，拍摄画\n面稳定。') == 'Osmo Pocket 3 的安装间距为 15 mm，拍摄画面稳定。'
    text = '1. 请先将设备的屏幕旋转到方便查看拍摄画\n面的位置。\n2. 点击确认。'
    units = EvidencePlanner._units(text)
    assert len(units) == 2 and '拍摄画面' in units[0]
    assert '画面的位置。\n2.' in preview_text(text)
    assert preview_text('模式\t分辨率') == '模式\t分辨率'
    assert preview_text('模式  分辨率\n慢动作  240 fps') == '模式  分辨率\n慢动作  240 fps'
    evidence = [dict(id=1, text='打开屏 幕。', citation=1, section='屏幕', procedure=False)]
    assert render_units(evidence, [1])[0] == '打开屏幕。 [1]'
    claims, errors = parse_draft('打开屏 幕。[1]', evidence)
    assert not errors and render_claims(claims, evidence)[0] == '打开屏幕。 [1]'


def test_overview_cannot_broaden_a_condition_or_invent_a_count():
    units = [dict(id=1, text='大光比环境下可拍摄。仅支持一台设备。', citation=1)]
    assert 'broadened_scope' in parse_draft('各种光比环境下可拍摄。[1]', units)[1]
    assert 'changed_quantity_or_unit' in parse_draft('可连接两台设备。[1]', units)[1]
