"""Regressions for structural failures discovered in new manual conversations."""
from src.chunker import Chunk
from src.evidence import EvidencePlanner,page_furniture,display_passage
from src.indexer import BM25Index
from src.intent import procedural_question
from src.dialogue import DialogueResolver


def planner(*passages):
    index=BM25Index()
    for n,text in enumerate(passages):index.add(Chunk(str(n),text,'Device.pdf',n+1,''))
    index.build()
    return EvidencePlanner(index)


def excerpts(p,q):
    _,units=p.plan(q,['Device.pdf'],[])
    return '\n'.join(u['text'] for u in units)


def test_menu_label_keeps_its_continued_conditional_answer():
    p=planner('屏幕亮度\n点击调节亮度。\n开录后熄屏\n点击设置时长。相机开始录制视频时，到达设置的时长后，屏幕熄灭，\n此时不影响录制进行。\n自动关机\n点击设置时长。超过该时间后相机关机。',
              '录像同时内录\n发射器在相机录像同时独立录音。')
    text=excerpts(p,'开录后熄屏把屏幕关掉时，会不会同时停止录像？')
    assert '不影响录制' in text and '发射器' not in text


def test_exit_condition_alternatives_keep_relation_and_both_asked_causes():
    p=planner('使用定速巡航\n1. 按自定义键进入定速巡航。\n• 以下情况飞行器无法进入、或将退出定速巡航：\na. 飞行器接近限高时；\nb. 飞行器遇到障碍物刹停时；\nc. 切换飞行挡位时。')
    text=excerpts(p,'定速巡航中切换飞行挡位，或者遇到障碍物刹停，会继续巡航吗？')
    assert '将退出定速巡航' in text and '切换飞行挡位' in text and '障碍物刹停' in text
    assert '接近限高' not in text and '按自定义键' not in text


def test_compound_recording_question_recovers_parallel_action_heading():
    p=planner('使用组合键录屏\n同时长按电源键和音量上键开始录屏，再次长按结束。\n'
              '使用快捷开关录屏\n在控制中心点一下快捷开关。\n'
              '边录屏，边解说\n录屏时，打开顶部浮窗，然后点击麦克风图标开启麦克风。\n'
              '显示录屏时的触摸轨迹\n录屏时，可在菜单中启用轨迹。')
    text=excerpts(p,'怎样用按键开始和结束录屏？录屏时怎样加入解说？')
    assert all(term in text for term in ('电源键','音量上键','再次长按','浮窗','开启麦克风'))
    assert '控制中心' not in text and '启用轨迹' not in text


def test_factual_layer_thickness_does_not_request_slicing_steps():
    p=planner('软件切片\n1. 导入文件。\n2. 确定喷嘴直径。',
              '2.1 设备参数\n成型技术    FDM\n成型尺寸    220mm\n喷头直径    0.4mm标配\n切片层厚    0.1-0.35mm\n打印精度    ±0.1mm')
    text=excerpts(p,'切片层厚允许的范围和标配喷嘴直径各是多少？')
    assert '0.4mm' in text and '0.1-0.35mm' in text and '导入文件' not in text


def test_gesture_table_preserves_operation_to_direction_mapping():
    p=planner('手势\n显示桌面。\n用三根或四根手指向下轻扫。\n切换应用程序。\n用三根或四根手指向左或向右轻扫。',
              '三指和四指触摸手势\n要执行的操作\n手势\n显示桌面。\n用三根手指向下轻扫。\n切换桌面。\n用四根手指向左或向右轻扫。')
    text=excerpts(p,'触摸屏要切换桌面，四根手指向哪个方向滑？')
    assert '切换桌面。 用四根手指向左或向右轻扫。' in text
    assert '向下' not in text


def test_minutes_in_source_and_query_match_and_only_keep_condition():
    p=planner('自动驻车\n可自动保持车辆静止。\n• 车辆静止超过10min后，自动驻车退出，且同时启用电子驻车制动。\n• 起步时踩油门。')
    text=excerpts(p,'自动驻车保持静止超过10分钟后，自动驻车和电子驻车制动分别如何变化？')
    assert '10min后' in text and '启用电子驻车制动' in text and '踩油门' not in text
    assert not procedural_question('完整的加工周期是多少小时？')


def test_zero_energy_is_not_lower_energy_and_unknown_concept_stays_unsupported():
    p=planner('休眠时间设置\n休眠模式能降低能耗。',
              '安全须知\n1. 请勿拆机。\n2. 待机时自动进入休眠模式；只有无外接电源才能实现零能耗。')
    chunks,units=p.plan('进入休眠后就是零能耗吗，零能耗条件是什么？',['Device.pdf'],[])
    assert any('无外接电源' in u['text'] for u in units)
    assert not p.support('零能耗时可用量子纠缠传送吗？',chunks)['ok']


def test_removed_object_pronoun_and_generic_inquiry_are_not_new_concepts():
    p=planner('双面打印单元卡纸\n1. 从后面取出双面打印单元。\n2. 从单元取出卡纸。\n3. 如果纸张未随双面打印单元一起出来，请打开纸盒从底部取出卡纸。')
    q='双面打印单元拿出来后纸没有跟着出来，该从哪里取卡纸？请配示意图。'
    chunks,units=p.plan(q,['Device.pdf'],[])
    assert p.support(q,chunks)['ok']
    assert len(units)==1 and '打开纸盒' in units[0]['text']
    d=DialogueResolver(['问界_M9_辅助驾驶与泊车_官方手册章节摘录.pdf'])
    result=d.resolve('换问同车的ESC，超过80km/h还关闭吗？',selected=None,context={},history=[],active=['问界_M9_辅助驾驶与泊车_官方手册章节摘录.pdf'])
    assert '换问' not in result['resolved_question']


def test_long_previous_question_cannot_outvote_named_followup_operation():
    p=planner('安全须知\n1. 待机时自动进入休眠模式；只有无外接电源才能实现零能耗。',
              '2.1 休眠时间设置\n打印机处于休眠状态时，按任意键或者发送打印作业，可以唤醒打印机。')
    q='进入休眠以后就能实现零能耗吗，手册给的零能耗条件是什么；追问：那要从休眠唤醒，是必须重启电源，还是可以按键或发送打印任务？'
    text=excerpts(p,q)
    assert '可以唤醒打印机' in text and '零能耗' not in text


def test_footer_cleanup_requires_page_number_adjacency_and_repetition():
    pages={('A.pdf',n):f'可执行操作。\n本章概览\n{n}' for n in range(1,4)}
    pages[('A.pdf',4)]='本章概览\n这里是正文中的标题。'
    metadata=page_furniture(pages)
    assert display_passage('可执行操作。\n本章概览',metadata[('A.pdf',1)])=='可执行操作。'
    assert display_passage(pages[('A.pdf',4)],metadata[('A.pdf',4)])==pages[('A.pdf',4)]


def test_standalone_note_keeps_conditions_and_parent_citation():
    unit={'id':1,'text':'3. 加入调味材料。 温馨提示：酸奶加工周期为8h，请耐心等待。','procedure':True,'citation':2}
    fact=EvidencePlanner.standalone_note('酸奶加工周期是多久？',[unit])[0]
    assert fact['text']=='酸奶加工周期为8h，请耐心等待。' and fact['citation']==2
    assert EvidencePlanner.standalone_note('酸奶的完整制作流程是什么？',[unit])==[unit]
    for text in ('3. 必须先完成消毒。 注：酸奶加工周期为8h。','3. 加入调味材料。 注：此时酸奶加工周期为8h。'):
        dependent={**unit,'text':text}
        assert EvidencePlanner.standalone_note('酸奶加工周期是多久？',[dependent])==[dependent]


def test_fragmented_copyright_watermark_does_not_become_answer_text():
    text='当电池闪烁时，请关闭设备并取出电池充电，避免设备掉电损\nobo\nExample\nobotics\nExample\n@ 2025\n示例科技版权所有'
    furniture=page_furniture({('A.pdf',1):text})[('A.pdf',1)]
    assert display_passage(text,furniture)=='当电池闪烁时，请关闭设备并取出电池充电'
    assert 'Example' in text  # original citation payload remains unchanged
    parameters='可使用如下接口：\nUSB-C\nHDMI\nLAN\n示例科技版权所有'
    assert display_passage(parameters,page_furniture({('A.pdf',2):parameters})[('A.pdf',2)])==parameters


def test_independent_fact_keeps_connection_condition_but_not_pure_benefit():
    units=[dict(id=1,text='开启同步开关后，接收器通过3.5mm线连接相机。',procedure=False),
           dict(id=2,text='相机关机时，接收器会自动关机。',procedure=False),
           dict(id=3,text='此功能可提供更好的相机收音体验，同时减少电量消耗。',procedure=False)]
    result=EvidencePlanner.trim_ancillary_units('那把相机关掉，它会继续开着吗，还是一起关机？',units)
    assert [u['text'] for u in result]==[u['text'] for u in units[:2]]
    assert EvidencePlanner.trim_ancillary_units('此功能有什么好处？',units)==units
    assert EvidencePlanner.trim_ancillary_units('这个功能会减少电量消耗吗？',units)==units


def test_setting_effect_omits_navigation_but_retains_actual_operation_and_scope():
    units=[dict(id=1,text='1. 打开浏览器，输入密码进入路由器管理页面。',procedure=True),
           dict(id=2,text='2. 点击路由设置 > 指示灯开关。',procedure=True),
           dict(id=3,text='3. 与本路由互联的所有子路由指示灯同步开启。如需关闭指示灯，向左滑动按钮，所有子路由指示灯同步关闭。',procedure=True)]
    q='关闭指示灯时，已互联的子路由指示灯会同步关闭，还是只关主路由？'
    result=EvidencePlanner.trim_ancillary_units(q,units)
    assert len(result)==1 and result[0]['text']==units[2]['text']
    assert EvidencePlanner.trim_ancillary_units('是否必须先登录才能关闭指示灯？',units)==units
    protected=[{**units[0],'text':'1. 必须先登录管理页面才能更改状态。'}]+units[1:]
    assert any('必须先登录' in u['text'] for u in EvidencePlanner.trim_ancillary_units(q,protected))


def test_promotional_question_does_not_displace_permission_and_value():
    units=[dict(id=1,text='一不小心就会跳转到其他页面？',procedure=False),
           dict(id=2,text='选择设备动作与方向权限，点击不允许。',procedure=False),
           dict(id=3,text='设置完成后，应用启动后无法通过摇一摇进行跳转。',procedure=False)]
    result=EvidencePlanner.trim_ancillary_units('摇一摇广告会跳转，应该限制哪项权限，设成什么？',units)
    assert [u['text'] for u in result]==[u['text'] for u in units[1:]]
    # A question with no surviving standalone answer is retained.
    assert EvidencePlanner.trim_ancillary_units('权限怎么设置？',units[:1])==units[:1]
