"""Everyday chat must use the model without contaminating manual evidence."""
import threading
from src.agent import ProductDocAgent
from src.chunker import Chunk
from src.config import Config
from src.indexer import BM25Index
from src.llm import RuleBasedLLM
from src.retriever import Retriever


class Talker:
    supports_general_chat = True
    def __init__(self, answer='你好！今天想聊些什么？'):
        self.response = answer
        self.calls = []
    def general_stream(self, question, history=None, cancel=None, metrics=None, topic=None):
        self.calls.append((question, history, topic))
        metrics.update(input_tokens=36, output_tokens=12)
        yield self.response


def make_agent(tmp_path, llm=None):
    cfg = Config(data_dir=tmp_path, index_dir=tmp_path)
    index = BM25Index()
    index.add(Chunk('one', '音频设置\n使用外接麦克风时，降风噪功能不再生效。',
                    '大疆_Osmo_Action_5_Pro.pdf', 21, '音频设置'))
    index.build()
    return ProductDocAgent(Retriever(index, cfg), llm or Talker(), cfg)


def test_greeting_calls_model_and_never_retrieves_or_attaches_citations(tmp_path):
    agent = make_agent(tmp_path)
    agent.retriever.retrieve = lambda *a, **k: (_ for _ in ()).throw(AssertionError('Unexpected manual retrieval'))
    result = agent.answer('你好')
    assert result['status'] == 'generated' and result['route'] == 'general'
    assert result['backend'] == 'local_model' and result['metrics']['output_tokens'] == 12
    assert not result['sources'] and not result['chunks']
    assert agent.llm.calls and any(t.get('tool') == 'LocalModel.general_stream' for t in result['trace'])


def test_chat_preserves_manual_anchor_but_does_not_feed_manual_answers_to_chat(tmp_path):
    agent = make_agent(tmp_path)
    context = {'topic': '降风噪', 'evidence_topic': '音频设置', 'last_route': 'manual'}
    source = agent.catalog[0]
    history = [{'role': 'user', 'content': 'Action 5 Pro降风噪有用吗？', 'route': 'manual'},
               {'role': 'assistant', 'content': '原手册回答 [1]', 'route': 'manual'}]
    result = agent.answer('你好', history, active_sources=[source], dialogue_context=context)
    assert result['active_sources'] == [source]
    assert result['dialogue_context']['topic'] == '降风噪'
    assert result['dialogue_context']['last_route'] == 'general'
    assert agent.llm.calls[-1][1] == []
    prepared = dict(question='那它使用外接麦克风时呢？', response_mode='answer', sources_filter=None,
                    active_sources=[source], history=history + [dict(role='user',content='你好',route='general')],
                    dialogue_context=result['dialogue_context'], trace=[], started=0, emit=lambda e:None)
    resolved = agent._prepare(prepared)
    assert resolved['route'] == 'manual' and resolved['status'] == 'prepared'
    assert '你好' not in resolved['resolved_question'] and '降风噪' in resolved['resolved_question']


def test_manual_request_with_greeting_stays_manual(tmp_path):
    agent = make_agent(tmp_path)
    state = dict(question='你好，Osmo Action 5 Pro使用外接麦克风时降风噪生效吗？',
                 response_mode='answer', sources_filter=None, active_sources=[], history=[],
                 dialogue_context={}, trace=[], started=0, emit=lambda e:None)
    assert agent._prepare(state)['route'] == 'manual'


def test_manual_evidence_miss_uses_chat_without_borrowing_citations(tmp_path):
    agent = make_agent(tmp_path, Talker('这项功能我还不能确认。你看到的功能名称是什么？'))
    question = 'Osmo Action 5 Pro 支持脑电波同步吗？'
    context = {'topic': '降风噪', 'evidence_topic': '音频设置', 'last_route': 'manual'}
    result = agent.answer(question, active_sources=agent.catalog, dialogue_context=context)
    assert result['status'] == 'generated' and result['route'] == 'general'
    assert result['answer'] == agent.llm.response
    assert agent.llm.calls[-1] == (question, [], 'manual_gap')
    assert not result['sources'] and not result['followups']
    assert result['active_sources'] == agent.catalog
    assert result['dialogue_context'] == {**context, 'last_route': 'general'}
    assert result['general_topic'] == 'manual_gap'
    selected = agent.answer('支持脑电波同步吗？', sources=agent.catalog)
    assert selected['general_topic'] == 'manual_gap' and not selected['sources']
    agent.llm.response = '支持脑电波同步，长按开机键即可。'
    result = agent.answer(question)
    assert result['backend'] == 'general_fallback' and '长按' not in result['answer']
    assert agent.answer(question, response_mode='evidence')['status'] == 'no_answer'


def test_creative_request_about_camera_stays_conversational(tmp_path):
    agent = make_agent(tmp_path, Talker('镜头收进晚霞，快门留住黄昏。'))
    result = agent.answer('帮忙写一首关于相机的诗', sources=agent.catalog)
    assert result['route'] == 'general' and not result['attempts']
    assert agent.llm.calls[-1][2] == 'general'


def test_general_history_is_passed_for_followup(tmp_path):
    agent = make_agent(tmp_path, Talker('可以先把开场白读一遍，然后慢慢呼气。'))
    history = [dict(role='user',content='我今天答辩紧张',route='general'),
               dict(role='assistant',content='先停下来做几次慢呼吸。',route='general')]
    agent.answer('再简短一点呢', history, dialogue_context={'last_route': 'general'})
    assert len(agent.llm.calls[-1][1]) == 2


def test_false_realtime_claim_is_replaced_and_honestly_labeled(tmp_path):
    agent = make_agent(tmp_path, Talker('我刚查询了实时天气，北京今天晴，最高28度。'))
    result = agent.answer('北京今天天气怎样')
    assert result['backend'] == 'general_fallback' and not result['sources']
    assert '28' not in result['answer'] and result['warnings']


def test_transit_typo_keeps_route_and_venue_for_map_button(tmp_path):
    agent=make_agent(tmp_path)
    question='武汉站到华科做什么地铁方便啊'
    result=agent.answer(question)
    assert result['route_plan']['mode']=='transit'
    assert (result['route_plan']['origin'], result['route_plan']['destination'])==('武汉站','华科')
    history=[dict(role='user',content=question,route='general'),
             dict(role='assistant',content=result['answer'],route='general')]
    followup=agent.answer('我去主校区西门，要怎么确认下车站？',history,dialogue_context=result['dialogue_context'])
    assert followup['route_plan']['destination']=='华科主校区西门'
    assert 'route_plan' not in agent.answer('你好',history,dialogue_context=followup['dialogue_context'])


def test_evidence_only_and_rule_backend_never_call_chat_model(tmp_path):
    agent = make_agent(tmp_path)
    result = agent.answer('你好', response_mode='evidence')
    assert not agent.llm.calls and result['route'] == 'manual'
    result = make_agent(tmp_path, RuleBasedLLM()).answer('你好')
    assert result['backend'] != 'local_model' and result['route'] == 'manual'


def test_cancelled_chat_does_not_publish_partial_text(tmp_path):
    stop = threading.Event()
    class Cancelling(Talker):
        def general_stream(self, question, **kwargs):
            stop.set()
            yield '不完整回答'
    result = make_agent(tmp_path, Cancelling()).answer('你好', cancel=stop)
    assert result['status'] == 'cancelled' and '不完整' not in result['answer']
