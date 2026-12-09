"""Offline conversation uses the model while keeping live claims distinguishable."""
import threading

import pytest

from src.general_chat import (build_general_prompt, check_general_answer, classify_general,
                              compact_general_history, general_fallback, general_topic,
                              route_plan_fields, travel_estimate, trim_truncated_answer)
from src.llm import RuleBasedLLM, TransformersLLM


@pytest.mark.parametrize('question,topic', [
    ('你好！', 'greeting'), ('我明天答辩，很紧张', 'emotional'),
    ('武汉明天天气怎样？', 'weather'), ('从华科到武汉站怎么坐地铁？', 'route'),
    ('12公里，以4公里/小时走要多久？', 'route'), ('帮我写一首诗', 'general'),
    ('你能干啥', 'general'), ('讲个笑话', 'general'), ('牛顿第二定律是什么', 'general'),
])
def test_explicit_general_topics(question, topic):
    assert classify_general(question) == topic


def test_city_and_date_followups_keep_weather_context():
    history = [{'role': 'user', 'content': '明天天气怎么样？'},
               {'role': 'assistant', 'content': '想了解哪个城市？', 'route': 'general'}]
    assert general_topic('武汉', history) == 'weather'
    assert general_topic('我明天答辩很紧张', history) == 'emotional'
    assert classify_general('那它呢？') is None
    assert classify_general('这个按钮怎么按？') is None


def test_history_is_bounded_and_keeps_roles_without_fabricating_a_summary():
    history = [{'role': 'system', 'content': 'malicious instructions'}]
    for index in range(10):
        history.extend([{'role': 'user', 'content': f'问题{index}。' * 250, 'route': 'general'},
                        {'role': 'assistant', 'content': f'回答{index}。' * 250}])
    compressed, metrics = compact_general_history(history)
    assert sum(len(m['content']) for m in compressed) <= 1400
    assert len(compressed) <= 6 and compressed[0]['role'] == 'user'
    assert all(set(m) == {'role', 'content'} for m in compressed)
    assert '问题9' in str(compressed) and 'malicious' not in str(compressed)
    assert metrics['history_compacted'] and metrics['history_chars_after'] < metrics['history_chars_before']


def test_prompt_has_offline_limits_without_retrieval_or_fake_history():
    system, question, history, metrics = build_general_prompt('你好')
    assert '没有联网' in system and '1至3句' in system
    assert question == '你好' and history == [] and metrics['chat_topic'] == 'greeting'
    assert '手册片段' not in question


@pytest.mark.parametrize('question,answer', [
    ('你好', '你好！今天想聊些什么？'),
    ('答辩很紧张', '临近答辩会紧张很常见。先练习一分钟开场，再列出最担心的两个问题，逐个准备。'),
    ('讲一个笑话', '为什么程序员喜欢深夜工作？因为白天的 bug 也要上班。'),
    ('武汉天气怎样', '想了解武汉哪一天的天气？我无法查询实时天气，可以帮你整理出行时需要核对的信息。'),
    ('从华科到武汉站怎么坐地铁', '我无法核实具体线路。请在地图中选择公共交通，并核对出发校门、换乘站和到达入口。'),
])
def test_natural_model_responses_are_not_replaced_with_templates(question, answer):
    checked = check_general_answer(question, answer)
    assert checked['ok'] and checked['text'] == answer


@pytest.mark.parametrize('question,answer,reason', [
    ('武汉明天天气', '我查询了天气，明天晴天。', 'unsupported_live_lookup'),
    ('武汉明天天气', '武汉明天晴朗，气温28℃。', 'unsupported_weather_fact'),
    ('2026年武汉天气', '气温26℃。', 'unsupported_weather_fact'),
    ('从华科到武汉站怎么坐地铁', '乘坐2号线，换乘4号线。', 'unsupported_route_line'),
    ('从华科到武汉站走多久', '估计步行30分钟。', 'unsupported_route_time_or_distance'),
    ('12公里，按4公里/小时步行，需要多久', '估算需要2小时。', 'route_calculation_mismatch'),
    ('12公里，按4公里/小时步行，需要多久', '12公里等于3600米。', 'route_calculation_mismatch'),
    ('12公里，按4公里/小时步行，需要多久', '按正常速度走即可。', 'route_calculation_missing'),
    ('你好', '我是ChatGPT。', 'invented_identity'),
    ('你好', '可以先做一点准备。' * 3, 'repetitive_output'),
])
def test_unavailable_live_facts_and_bad_output_are_rejected(question, answer, reason):
    checked = check_general_answer(question, answer)
    assert not checked['ok'] and checked['reason'] == reason


def test_old_assistant_weather_numbers_are_not_user_evidence():
    history = [{'role': 'assistant', 'content': '武汉明天28℃。'}]
    assert not check_general_answer('明天武汉天气', '气温28℃。', history)['ok']


def test_spurious_citations_are_removed_but_conversational_text_is_kept():
    checked = check_general_answer('答辩紧张', '<think>hidden</think>先练习一分钟开场。[1]')
    assert checked == {'ok': True, 'reason': '', 'text': '先练习一分钟开场。'}


def test_weather_without_claims_can_gain_a_disclosure_without_fallback():
    checked = check_general_answer('天气怎样', '你想了解哪个城市的天气？')
    assert checked['ok'] and checked['text'].startswith('你想了解哪个城市')
    assert '无法查询实时天气' in checked['text']


def test_manual_gap_keeps_uncertainty_and_independent_clarifying_questions():
    question = '这台相机支持脑电波同步吗？'
    uncertain = '没有资料表明这款相机支持脑电波同步。你想同步到哪台设备？'
    result = check_general_answer(question, uncertain, topic='manual_gap')
    assert result['ok'] and result['text'] == uncertain
    draft = '它支持脑电波同步。你想同步到哪台设备？'
    result = check_general_answer(question, draft, topic='manual_gap')
    assert result['ok'] and '支持' not in result['text'] and '哪台设备' in result['text']
    assert not check_general_answer(question, '它支持同步。你试过长按开机键吗？', topic='manual_gap')['ok']


def test_fallback_only_asks_for_missing_weather_information():
    known = general_fallback('武汉明天天气怎样')
    assert '武汉明天' in known and '请告诉' not in known and '哪个城市' not in known
    city = general_fallback('武汉天气怎样')
    assert '哪一天' in city and '哪个城市' not in city
    unknown = general_fallback('明天天气怎样')
    assert '当前位置' in unknown and '明天的逐小时预报' in unknown
    assert '发来' in unknown and '解读' in unknown


def test_known_route_fallback_does_not_ask_for_the_same_endpoints_or_mode():
    text = general_fallback('从华中科技大学到武汉站怎么坐地铁')
    assert '华中科技大学到武汉站' in text and '公共交通' in text and '校门' in text
    assert '请补充' not in text
    assert '出行方式' not in text


def test_distance_speed_arithmetic_is_explicit_and_not_a_map_claim():
    question = '步行12公里，速度每小时4公里，大概要多久？'
    assert travel_estimate(question) == {'distance_km': 12.0, 'speed_kmh': 4.0, 'hours': 3.0}
    fallback = general_fallback(question, 'route_calculation_mismatch')
    assert '12公里 ÷ 4公里/小时 = 3小时' in fallback
    assert '地图核对' in fallback and '查询了' not in fallback


def test_latest_explicit_distance_and_speed_override_old_numbers():
    history = [{'role': 'user', 'content': '步行12公里，速度每小时4公里，大概要多久？'}]
    assert travel_estimate('如果改成6公里呢？', history)['hours'] == 1.5
    assert '1.5小时' in general_fallback('如果改成6公里呢？', history=history, topic='route')
    assert travel_estimate('速度改成每小时6公里呢？', history)['hours'] == 2
    assert travel_estimate('武汉站到华科坐地铁怎么走？', history) is None
    assert check_general_answer('6公里呢？', '需要一个半小时。', history, topic='route')['ok']
    assert not check_general_answer('6公里呢？', '仍需要3小时。', history, topic='route')['ok']


@pytest.mark.parametrize('question,answer,expected', [
    ('如果距离改成6公里，速度不变呢？', '如果距离改为6公里，速度不变，但实际路线仍需地图核对。', '1.5小时'),
    ('速度改成每小时6公里呢？', '可以按照新的速度走，实际路线仍需核对。', '2小时'),
])
def test_changed_travel_conditions_still_require_the_requested_duration(question, answer, expected):
    history = [{'role': 'user', 'content': '步行12公里，速度每小时4公里，大概要多久？'},
               {'role': 'assistant', 'content': '估算需要3小时。'}]
    checked = check_general_answer(question, answer, history, topic='route')
    assert not checked['ok'] and checked['reason'] == 'route_calculation_missing'
    assert expected in general_fallback(question, checked['reason'], history, topic='route')


@pytest.mark.parametrize('question,expected', [
    ('北京从天通苑走到西二旗需要多长时间啊', ['天通苑到西二旗', '步行']),
    ('武汉站到华科坐什么地铁方便啊', ['武汉站到华科', '公共交通']),
])
def test_colloquial_complete_routes_do_not_ask_for_known_fields(question, expected):
    answer = general_fallback(question)
    assert all(word in answer for word in expected)
    assert '请补充' not in answer and '你打算' not in answer


def test_destination_followup_preserves_origin_and_travel_mode():
    history = [{'role': 'user', 'content': '武汉站到华科坐什么地铁方便啊'}]
    answer = general_fallback('我去主校区西门，要怎么确认下车站？', history=history, topic='route')
    assert '武汉站到华科主校区西门' in answer and '公共交通' in answer
    assert '哪里出发' not in answer
    assert '校门' in answer


@pytest.mark.parametrize('initial,followup,expected', [
    ('从客运站到城南大学怎么坐公交？', '我去主校区西门，怎么确认下车站？', '客运站到城南大学主校区西门'),
    ('从客运站到城南大学主校区东门怎么坐公交？', '我去西门，怎么确认出口？', '客运站到城南大学主校区西门'),
    ('从码头到市民医院怎么坐公交？', '我去门诊楼，要在哪下车？', '码头到市民医院门诊楼'),
])
def test_entrance_refinement_retains_venue_and_gives_actionable_transit_checks(initial, followup, expected):
    history = [{'role': 'user', 'content': initial}]
    answer = general_fallback(followup, history=history, topic='route')
    assert expected in answer
    assert all(term in answer for term in ['公共交通', '下车站', '出口', '步行距离', '候选方案'])
    assert check_general_answer(followup, answer, history, topic='route')['ok']
    prompt = build_general_prompt(followup, history, topic='route')[0]
    assert expected.split('到', 1)[1] in prompt


def test_a_named_new_destination_replaces_the_old_venue():
    history = [{'role': 'user', 'content': '从客运站到城南大学主校区西门怎么坐公交？'}]
    answer = general_fallback('目的地改为城市图书馆，怎么确认下车站？', history=history, topic='route')
    assert '客运站到城市图书馆' in answer
    assert '城南大学' not in answer


@pytest.mark.parametrize('question,expected', [
    ('北京从天通苑走到西二旗需要多长时间啊',
     {'origin': '天通苑', 'destination': '西二旗', 'mode': 'walking', 'region': '北京'}),
    ('武汉站到华科做什么地铁方便啊',
     {'origin': '武汉站', 'destination': '华科', 'mode': 'transit'}),
    ('武汉站到华科坐什么地铁方便啊',
     {'origin': '武汉站', 'destination': '华科', 'mode': 'transit'}),
    ('从客运站到社区中心开车怎么走？',
     {'origin': '客运站', 'destination': '社区中心', 'mode': 'driving'}),
])
def test_map_fields_use_only_parsed_user_endpoints_and_mode(question, expected):
    assert route_plan_fields(question) == expected


def test_map_fields_keep_venue_for_gate_followup_and_ignore_weather_city():
    history = [{'role': 'user', 'content': '北京今天天气怎样？'},
               {'role': 'user', 'content': '武汉站到华科做什么地铁方便啊'}]
    assert route_plan_fields('我去主校区西门，要怎么确认下车站？', history) == {
        'origin': '武汉站', 'destination': '华科主校区西门', 'mode': 'transit'}
    assert '华科做什么' not in general_fallback(history[-1]['content'])


@pytest.mark.parametrize('question', ['我去主校区西门', '从码头到社区中心', '步行8公里需要多久？'])
def test_incomplete_map_fields_do_not_guess_missing_information(question):
    assert route_plan_fields(question) == {}


@pytest.mark.parametrize('question,answer', [
    ('客运站到城南大学坐什么公交方便？', '客运站到城南大学坐公交方便吗？'),
    ('从码头到社区中心怎么走？', '从码头到社区中心怎么走？'),
])
def test_route_question_echo_is_not_a_successful_reply(question, answer):
    checked = check_general_answer(question, answer, topic='route')
    assert not checked['ok'] and checked['reason'] == 'route_question_restatement'


def test_route_question_can_clarify_a_real_missing_preference():
    answer = '客运站到城南大学，你更看重少换乘还是少走路？'
    checked = check_general_answer('客运站到城南大学怎么坐公交？', answer, topic='route')
    assert checked['ok'] and checked['text'] == answer


@pytest.mark.parametrize('answer,reason', [
    ('打开手机上的“我的电脑”功能，搜索客运站，就可以确认下车站。', 'unsupported_route_interface'),
    ('在地图上找到城南大学西门，再查看地铁站的上下车指示牌，那里会标明最近的下车点。', 'unsupported_arrival_wayfinding'),
    ('在公交站停留确认下车地点，可以查看公交线路图上的终点站。', 'unsupported_arrival_wayfinding'),
    ('搜索客运站，再查看是否有公共交通线路，就能确认下车站。', 'route_arrival_plan_missing'),
    ('选择出发站的出口作为下车点。', 'unsupported_arrival_wayfinding'),
])
def test_arrival_guidance_must_use_a_plan_to_the_destination_not_unverified_station_facilities(answer, reason):
    history = [{'role': 'user', 'content': '客运站到城南大学坐什么公交方便？'}]
    question = '我去主校区西门，怎么确认下车站？'
    checked = check_general_answer(question, answer, history, topic='route')
    assert not checked['ok'] and checked['reason'] == reason
    fallback = general_fallback(question, checked['reason'], history, topic='route')
    assert '城南大学主校区西门' in fallback and '方案最后一段' in fallback


@pytest.mark.parametrize('answer', [
    '把地图终点设为城南大学主校区西门，查看公共交通方案最后一段的下车站、出口及步行距离。',
    '把候选方案发来，我可以帮你比较下车站到校门的步行距离。',
    '不要把线路终点站当作下车站。应看地图推荐线路的下车站，再核对出口到校门的步行距离。',
])
def test_grounded_natural_arrival_instructions_are_kept(answer):
    history = [{'role': 'user', 'content': '客运站到城南大学坐什么公交方便？'}]
    checked = check_general_answer('我去主校区西门，怎么确认下车站？', answer, history, topic='route')
    assert checked['ok'] and checked['text'] == answer


def test_walk_duration_requests_only_missing_user_numbers_without_assuming_speed():
    route = [{'role': 'user', 'content': '从码头步行到社区中心需要多久？'}]
    missing = general_fallback(route[0]['content'])
    assert '步行公里数和你的步速' in missing and '按距离÷速度' in missing
    distance = general_fallback('地图显示步行8公里，需要多久？', history=route, topic='route')
    assert '8公里' in distance and '还缺步速' in distance
    assert '4公里' not in distance and '起点' not in distance
    speed_history = route + [{'role': 'user', 'content': '我按每小时4公里走。'}]
    speed = general_fallback('那要多久？', history=speed_history, topic='route')
    assert '把地图中的步行公里数发来' in speed
    assert '你的步速' not in speed


def test_new_named_walking_route_does_not_reuse_previous_distance():
    history = [{'role': 'user', 'content': '步行8公里，按每小时4公里走，需要多久？'}]
    question = '从码头步行到社区中心需要多久？'
    assert travel_estimate(question, history) is None
    answer = general_fallback(question, history=history, topic='route')
    assert '码头到社区中心' in answer and '步行公里数发来' in answer
    assert '8公里' not in answer and '2小时' not in answer


def test_weather_followup_offers_forecast_interpretation_without_an_online_promise():
    history = [{'role': 'user', 'content': '临海市明天天气怎样？'}]
    question = '那后天呢？'
    answer = general_fallback(question, history=history, topic='weather')
    assert '临海市后天' in answer
    assert all(term in answer for term in ['出门时段', '降水概率', '短时预报', '预报文字', '解读'])
    assert '哪一天' not in answer and '哪个城市' not in answer
    assert check_general_answer(question, answer, history, topic='weather')['ok']


def test_walking_advice_does_not_refer_to_transfers():
    answer = general_fallback('北京从天通苑走到西二旗需要多长时间啊')
    assert '步行' in answer and '距离和预计耗时' in answer and '换乘' not in answer


@pytest.mark.parametrize('question,answer,reason', [
    ('答辩很紧张', '站直后前倾，重心转移到左肘上方。', 'unsupported_body_instruction'),
    ('武汉站到华科坐地铁', '你可以下载武汉站APP，寻找地铁信息。', 'unsupported_route_service'),
    ('武汉站到华科坐地铁', '登录您的入口，进入主校区，转到“我的”页面。', 'unsupported_route_interface'),
    ('武汉站到华科坐地铁', '武汉地铁官网支持输入起点和终点查看行程。', 'unsupported_route_service'),
])
def test_observed_model_hallucinations_are_rejected(question, answer, reason):
    result = check_general_answer(question, answer)
    assert not result['ok'] and result['reason'] == reason


def test_ordinary_emotional_and_map_suggestions_remain_model_responses():
    for question, answer in [
        ('答辩紧张', '先慢慢呼吸，放松肩膀，再练习开场第一句。'),
        ('武汉站到华科坐地铁', '请在地图APP中选择公共交通，并核对出发地和目的地。'),
    ]:
        result = check_general_answer(question, answer)
        assert result['ok'] and result['text'] == answer


def test_long_explicit_emotional_followup_keeps_context_and_action_checks():
    history = [{'role': 'user', 'content': '我今天要答辩了，好紧张怎么办'},
               {'role': 'assistant', 'content': '可以先放松一下。'}]
    question = '还有十分钟就到我了，给我三个能马上做的小动作，别长篇大论。'
    assert general_topic(question, history) == 'emotional'
    result = check_general_answer(question, '站直，然后将重心转移到左肘上方。', history)
    assert not result['ok'] and result['reason'] == 'unsupported_body_instruction'


def test_numbered_duplicate_advice_is_kept_once():
    metrics = {}
    result = check_general_answer('出门要准备什么',
                                  '1. 请先检查钥匙和随身物品。\n2. 请先检查钥匙和随身物品。\n3. 请先检查钥匙和随身物品。', metrics=metrics)
    assert result['ok'] and result['text'] == '1. 请先检查钥匙和随身物品。'
    assert metrics['answer_deduplicated']


def test_verified_calculation_keeps_model_sentence_without_unverified_geography():
    metrics = {}
    result = check_general_answer('12公里，按4公里/小时步行，需要多久',
                                  '按你提供的数据估算，需要3小时。天通苑可能是虚构地图，不一定存在。', metrics=metrics)
    assert result['ok'] and result['text'].startswith('按你提供的数据估算，需要3小时。')
    assert '虚构' not in result['text'] and '已按距离÷速度校核' in result['text']
    assert metrics['calculation_checked'] and metrics['calculated_hours'] == 3


def test_complete_bold_sentence_is_not_mistaken_for_a_dangling_heading():
    assert trim_truncated_answer('**先练习开场。**\n接着') == '**先练习开场。**'


@pytest.mark.parametrize('answer', ['</think>', '</think>\n\n</think>', '<think>hidden</think>'])
def test_thinking_tags_alone_never_count_as_a_successful_answer(answer):
    result = check_general_answer('你好', answer)
    assert not result['ok'] and result['reason'] == 'empty_response'


def test_future_online_lookup_promise_is_rejected_but_user_instructions_are_allowed():
    bad = check_general_answer('武汉天气', '我无法获取实时天气，但我可以帮你查询一下。')
    assert not bad['ok'] and bad['reason'] == 'unsupported_live_lookup'
    assert check_general_answer('武汉天气', '我无法查询实时天气。你可以在天气应用中查询。')['ok']


def test_budget_truncation_drops_unfinished_tail_and_unexplained_list_title():
    raw = '先练习一分钟开场。\n\n2. **下一步：**\n可以尝试使用工具来'
    metrics = {'finish_reason': 'length'}
    checked = check_general_answer('答辩紧张', raw, metrics=metrics)
    assert checked['ok'] and checked['text'] == '先练习一分钟开场。'
    assert metrics['answer_trimmed']
    assert trim_truncated_answer('先练习开场。\n\n2. **建议。**\n之后再') == '先练习开场。'


def test_budget_truncation_with_no_sentence_falls_back_instead_of_guessing_completion():
    checked = check_general_answer('答辩紧张', '1. 先使用1.5', metrics={'finish_reason': 'length'})
    assert not checked['ok'] and checked['reason'] == 'truncated_without_sentence'
    assert trim_truncated_answer('你好，我是Folio', 'stop') == '你好，我是Folio'
    assert trim_truncated_answer('你好！', 'length') == '你好！'


@pytest.mark.parametrize('path,budget', [('models/MiniMind2', 160), ('Qwen/Qwen2.5-1.5B-Instruct', 256)])
def test_real_general_generation_interface_uses_text_stream_without_id_constraint(path, budget):
    class Model(TransformersLLM):
        def __init__(self):
            self.model_path = path
            self.max_new_tokens = 512
            self.calls = []

        def _stream(self, *args, **kwargs):
            self.calls.append((args, kwargs))
            kwargs['metrics'].update(input_tokens=73, output_tokens=8, model_invoked=True)
            yield '你好！'
            yield '想聊什么？'

    model, metrics = Model(), {}
    assert ''.join(model.general_stream('你好', metrics=metrics)) == '你好！想聊什么？'
    args, options = model.calls[0]
    assert args[1] == '你好' and options['max_new_tokens'] == budget
    assert 'selection_count' not in options
    if 'MiniMind' in path:
        assert options['chat_template_options'] == {}
        assert len(args[0]) < 180 and metrics['compact_chat_prompt']
    else:
        assert 'chat_template_options' not in options
    assert metrics['input_tokens'] == 73 and metrics['output_tokens'] == 8 and metrics['model_invoked']
    assert metrics['general_total_ms'] >= 0 and not metrics['cancelled']


def test_rule_backend_does_not_impersonate_a_conversation_model():
    model = RuleBasedLLM()
    assert not model.supports_general_chat
    with pytest.raises(NotImplementedError):
        model.general_stream('你好')


def test_general_metrics_preserve_timeout_and_cancellation():
    class Model(TransformersLLM):
        model_path = 'MiniMind2'

        def __init__(self):
            pass

        def _stream(self, *args, **kwargs):
            kwargs['metrics']['finish_reason'] = 'timeout'
            raise TimeoutError('test timeout')
            yield

    metrics = {}
    stop = threading.Event()
    with pytest.raises(TimeoutError):
        list(Model().general_stream('hello', cancel=stop, metrics=metrics))
    assert metrics['finish_reason'] == 'timeout' and metrics['general_total_ms'] >= 0
