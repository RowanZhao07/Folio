"""Common expressions and complete procedural evidence, independent of products."""
from src.chunker import Chunk
from src.evidence import EvidencePlanner
from src.indexer import BM25Index
from src.intent import parse_intent,procedural_question,requested_facets


def planner(*texts):
    idx=BM25Index()
    for n,text in enumerate(texts,1):idx.add(Chunk(str(n),text,'Device.pdf',n,''))
    idx.build();return EvidencePlanner(idx)


def test_wireless_and_recording_synonyms_are_matched_on_both_sides():
    p=planner('连接限制\n无线网络连接仅支持2.4GHz，不支持5GHz。',
              '音频限制\n蓝牙连接手机时，内录和降噪不可用。')
    assert p.support('只有5GHz无线网能连接吗',p.index.chunks[:1])['ok']
    audio=planner('音频限制\n蓝牙连接手机时，内录和降噪不可用。')
    assert audio.support('蓝牙连接手机后能否独立录音',audio.index.chunks)['ok']


def test_shortened_verbs_do_not_become_unsupported_technical_concepts():
    p=planner('单次测量\n先关闭连续测量开关。')
    assert p.support('单次测量先关哪个开关',p.index.chunks)['ok']
    assert '第一次' in parse_intent('新机怎么激活').query
    assert '连接' in parse_intent('电池接线顺序').query
    assert len(requested_facets('刚买来第一次用，激活要怎么做，升级固件前至少要多少电量'))==2


def test_heading_only_hit_does_not_hide_the_actual_entry_instruction():
    p=planner('UEFI BIOS 问题','进入UEFI BIOS菜单\n打开计算机，出现徽标时按F1进入UEFI BIOS。')
    chunks,units=p.plan('怎么进入UEFI BIOS',['Device.pdf'],[])
    assert units and any('F1' in u['text'] for u in units)
    assert all(c.text!=c.section for c in chunks)


def test_post_repair_failure_selects_escalation_not_another_removal_step():
    p=planner('清理单元\n1. 如果纸张没有出来，从底部取出纸张。\n'
              '• 如果仍然没有开始打印，请检查纸张是否全部清除。\n'
              '• 如果不能自行取出纸张，请联系授权维修中心。')
    _,units=p.plan('全部清理后仍不打印，或者自己取不出纸张怎么办',['Device.pdf'],[])
    assert len(units)==2
    assert any('全部清除' in u['text'] for u in units)
    assert any('维修中心' in u['text'] for u in units)
    assert not any('底部' in u['text'] for u in units)


def test_escalation_does_not_select_an_unrelated_unsatisfactory_print_quality_note():
    p=planner('清除卡纸\n• 如果不能自行取出卡纸，请联系授权维修中心。',
              '纸盒容量\n• 某些纸张仍不能产生满意的打印效果，请更换纸张。')
    chunks,units=p.plan('如果自己拿不出卡纸，该怎么处理',['Device.pdf'],[])
    assert any('维修中心' in u['text'] for u in units)
    assert not any('更换纸张' in u['text'] for u in units)
    # The real compound wording must scope both independent subquestions.
    _,units=p.plan('自己拿不出卡纸，又该怎么处理',['Device.pdf'],[])
    assert units and all('更换纸张' not in u['text'] for u in units)
    p=planner('清除卡纸\n• 如果不能自行取出卡纸，请联系授权维修中心。',
              '纸盒容量\n错误用纸会导致卡纸。\n3. 仍不能产生满意的打印效果，请更换纸张。')
    _,units=p.plan('如果自己拿不出卡纸，又该怎么处理',['Device.pdf'],[],True)
    assert units and any('维修中心' in u['text'] for u in units)
    assert not any('更换纸张' in u['text'] for u in units)


def test_explicit_troubleshooting_check_request_is_a_procedure():
    assert procedural_question('如果连接失败，应先检查哪些地方？')
    assert not procedural_question('连接失败会显示什么状态？')


def test_one_click_setting_keeps_navigation_and_all_numbered_steps():
    p=planner('开启简易模式\n1. 打开设置。\n2. 找到辅助功能。\n3. 选择简易模式。\n4. 进入模式使图标和音量变大。')
    _,units=p.plan('想让大字体、大图标和大音量一起变大，有什么一键设置',['Device.pdf'],[])
    assert all(any(u['text'].startswith(str(n)+'.') for u in units) for n in range(1,5))


def test_ocr_continuation_stops_at_the_next_explicit_function_banner():
    p=planner('预约煮饭\n1. 放入食材。\n2. 设置预约时间。\n'
              '功能说明（具体功能以面板为准） 热水烹饪\n1. 加入热水。\n2. 按热水键。')
    chunks,units=p.plan('预约煮饭的完整步骤',['Device.pdf'],[])
    assert any('预约时间' in u['text'] for u in units)
    assert not any('加入热水' in u['text'] for u in units)


def test_wrapped_measurement_is_not_mistaken_for_a_step_and_dropped():
    units=EvidencePlanner._units('设备外壳的最大宽度为\n45 毫米。\n安装步骤\n1. 关闭电源。\n2. 放入设备。')
    assert any('最大宽度为 45 毫米。' in u for u in units)
    assert any(u.startswith('1.') for u in units) and any(u.startswith('2.') for u in units)
    steps=EvidencePlanner._units('1 WLAN开关需要开启。\n2 Android用户点击保存。')
    assert len(steps)==2 and steps[1].startswith('2 Android')


def test_parallel_parameter_question_keeps_both_values_after_product_name_removal():
    p=planner('使用注意\n裸机防水深度为20米。推荐配合60米防水壳使用，防水深度最大为\n60米。')
    _,units=p.plan('裸机和配上60米防水壳时，防水深度上限分别是多少',['Device.pdf'],[],True)
    assert any('20米' in u['text'] for u in units)
    assert any('60米' in u['text'] for u in units)
    assert all(u['required'] for u in units)
