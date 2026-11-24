"""Literal conditional facts must survive compression and selector abstention."""
from src.agent import ProductDocAgent
from src.chunker import Chunk
from src.config import Config
from src.evidence import EvidencePlanner
from src.indexer import BM25Index
from src.intent import parse_intent
from src.llm import RuleBasedLLM
from src.retriever import Retriever
from src.tokenizer import restore_term_boundaries,tokenize


def unit(text):
    return dict(id=1,text=text,citation=1,section='audio',title='音频参数',procedure=False)


def test_conditional_fact_is_a_complete_sentence_not_a_whole_mixed_bullet():
    source='• 音频设置：可设置声道、降风噪、麦克风参数。开启降风噪后只处理内置麦克风的声音。注意，当使用外接麦克风时，降风噪功能不再生效。 4.3'
    out=EvidencePlanner.direct_fact_units('使用外接麦克风时降风噪是否还会生效？',[unit(source)])
    assert out[0]['text']=='注意，当使用外接麦克风时，降风噪功能不再生效。'
    assert out[0]['direct_answer'] and '4.3' not in out[0]['text']
    for question in ['外接麦克风时 降风噪 是不是仍然有效？','外接麦克风时 降风噪 是否还会起作用？']:
        out=EvidencePlanner.direct_fact_units(question,[unit(source)])
        assert out[0]['text']=='注意，当使用外接麦克风时，降风噪功能不再生效。'


def test_other_product_fact_preserves_following_exception():
    source='• 省电设置支持多档调节。待机模式下可以使用网络唤醒。但断开电源后，网络唤醒不可用。'
    out=EvidencePlanner.direct_fact_units('待机模式下可以使用网络唤醒吗？',[unit(source)])
    assert out[0]['direct_answer']
    assert '断开电源后' in out[0]['text'] and '多档' not in out[0]['text']


def test_unmatched_condition_never_becomes_a_direct_answer():
    original=unit('• 使用内置麦克风时，降风噪功能可以生效。')
    out=EvidencePlanner.direct_fact_units('使用外接麦克风时降风噪是否生效？',[original])
    assert out==[original] and not out[0].get('direct_answer')
    out=EvidencePlanner.direct_fact_units('降风噪支持火星通信吗？',[original])
    assert not out[0].get('direct_answer')


def test_negative_condition_cannot_match_its_positive_counterpart():
    original=unit('使用外接麦克风时，降风噪功能不再生效。')
    for question in ['不使用外接麦克风时降风噪是否生效？','未连接外接麦克风时降风噪是否生效？']:
        assert not EvidencePlanner.direct_fact_units(question,[original])[0].get('direct_answer')
    original=unit('未连接外接麦克风时，降风噪功能可以生效。')
    assert not EvidencePlanner.direct_fact_units('连接外接麦克风时降风噪是否生效？',[original])[0].get('direct_answer')


def test_negated_questions_are_not_explicit_exclusions():
    for question in ['外接麦克风时降风噪是不是不生效？','外接麦克风时降风噪不是不生效吗？']:
        assert not parse_intent(question).excluded
        assert '不生效' in parse_intent(question).query
    assert parse_intent('不是问安装，我想拆卸').excluded


def test_corpus_vocabulary_repairs_boundaries_without_changing_content():
    question='外接麦克风时降风噪是不是仍然生效'
    repaired=restore_term_boundaries(question,{'降风噪':1,'外接麦':1,'克风时':1})
    assert '降风噪' in tokenize(repaired)
    assert '麦克风' in repaired and '外接麦 ' not in repaired
    assert repaired.replace(' ','')==question
    other='遇到超导量子锁时不要开启'
    repaired=restore_term_boundaries(other,{'超导量子锁':1})
    assert ' 超导量子锁 ' in repaired and repaired.replace(' ','')==other
    assert restore_term_boundaries(other,{})==other


class EmptySelector:
    def select(self,question,units,cancel,on_selection=None):
        return [],{'input_tokens':73,'output_tokens':2}


def make_agent(tmp_path,text,llm=None):
    index=BM25Index();index.add(Chunk('one',text,'Device.pdf',7,'音频参数'));index.build()
    cfg=Config(data_dir=tmp_path,index_dir=tmp_path/'index',min_score=.1,min_coverage=0)
    return ProductDocAgent(Retriever(index,cfg),llm or RuleBasedLLM(),cfg)


def test_empty_model_selection_exposes_direct_source_and_records_fallback(tmp_path):
    agent=make_agent(tmp_path,'音频参数\n• 可设置声道和麦克风。使用外接麦克风时，降风噪功能不再生效。',EmptySelector())
    result=agent.answer('使用外接麦克风时降风噪是否还会生效？',sources=['Device.pdf'])
    assert result['status']=='generated' and result['backend']=='evidence'
    assert '外接麦克风时，降风噪功能不再生效' in result['answer']
    assert result['warnings'] and result['sources'][0]['page_no']==7
    assert result['selection']['model_selected']==[] and result['selection']['direct_fallback']
    assert any(t.get('tool')=='EvidencePlanner.direct_fact_units' for t in result['trace'])


def test_empty_model_selection_for_unconfirmed_fact_still_abstains(tmp_path):
    agent=make_agent(tmp_path,'音频参数\n• 使用内置麦克风时，降风噪功能可以生效。',EmptySelector())
    result=agent.answer('使用外接麦克风时降风噪是否生效？',sources=['Device.pdf'])
    assert result['status']=='no_answer' and result['sources']==[]


def test_trace_reports_actual_queries_files_and_compressed_context(tmp_path):
    agent=make_agent(tmp_path,'音频参数\n• 可设置声道和麦克风。使用外接麦克风时，降风噪功能不再生效。')
    events=[]
    result=agent.answer('使用外接麦克风时降风噪是否生效？',sources=['Device.pdf'],emit=events.append,response_mode='evidence')
    retrieval=next(t for t in result['trace'] if t.get('tool')=='Retriever.retrieve' and t.get('status')=='completed')
    assert '外接麦克风' in retrieval['query']
    assert retrieval['files']==[{'source':'Device.pdf','page_no':7}]
    assert result['metrics']['evidence_chars']<result['metrics']['source_chars']
    assert result['metrics']['evidence_tokens_estimate']>0
    assert len([e for e in events if e['event']=='stage'])==len(result['trace'])


def test_normal_setup_does_not_run_the_conditional_failure_sequence(tmp_path):
    text='初始化\n1. 打开控制器。\n2. 扫码初始化。\n当初始化失败时，请按以下步骤操作：\n1. 检查网络开关。\n2. 重置连接密码。'
    agent=make_agent(tmp_path,text)
    normal=agent.answer('如何初始化？',sources=['Device.pdf'],response_mode='evidence')
    assert '扫码初始化' in normal['answer'] and '重置连接密码' not in normal['answer']
    failure=agent.answer('初始化失败如何处理？',sources=['Device.pdf'],response_mode='evidence')
    assert '初始化失败时' in failure['answer'] and '重置连接密码' in failure['answer']
    assert '扫码初始化' not in failure['answer']
    # "无法" is intentionally not treated as a generic procedural request,
    # yet the repair sequence must remain complete in evidence-only mode.
    agent2=make_agent(tmp_path,text.replace('当初始化失败时','当无法初始化时'))
    failed=agent2.answer('无法初始化怎么办？',sources=['Device.pdf'],response_mode='evidence')
    assert '重置连接密码' in failed['answer'] and '扫码初始化' not in failed['answer']


def test_unknown_concept_cannot_be_hidden_by_a_generic_or_known_feature_hit(tmp_path):
    class ShouldNotGenerate:
        def select(self,*args,**kwargs):raise AssertionError('unsupported concepts must stop before generation')
        def rewrite_query(self,*args,**kwargs):raise AssertionError('do not paraphrase away a missing concept')
    agent=make_agent(tmp_path,'慢动作\n慢动作可以记录精彩瞬间。\n音频\n麦克风支持独立录音。',ShouldNotGenerate())
    for question in ['可以通过量子纠缠瞬间传送吗？','麦克风支持火星通信吗？','麦克风怎么使用火星通信咋弄？']:
        result=agent.answer(question,sources=['Device.pdf'])
        assert result['status']=='no_answer' and result['sources']==[]
        assert result['evidence_support']['missing_concepts']
        assert not any(t.get('tool')=='LocalModel.select' for t in result['trace'])


def test_concept_support_is_product_scoped_and_accepts_new_documented_concepts():
    index=BM25Index()
    index.add(Chunk('camera','慢动作可以记录精彩瞬间。','Camera.pdf',1,''))
    index.add(Chunk('other','量子纠缠支持瞬间传送。','Experiment.pdf',1,''))
    index.build();planner=EvidencePlanner(index)
    question='可以通过量子纠缠瞬间传送吗？'
    assert not planner.support(question,[index.chunks[0]])['ok']
    assert planner.support(question,[index.chunks[1]])['ok']


def test_yes_no_predicate_matching_does_not_rewrite_validity_parameters():
    text='密钥校验码有效位数为16位。'
    out=EvidencePlanner.direct_fact_units('密钥校验码有效位数是否为16位？',[unit(text)])
    assert out[0]['text']==text


def test_inquiry_attributes_are_not_unknown_technical_concepts():
    index=BM25Index()
    index.add(Chunk('settings','连接充电器前请关闭电源。\n安静模式保持静音，增强模式提高音量。\n勿扰默认22:00到08:00。','Device.pdf',1,''))
    index.build();planner=EvidencePlanner(index)
    for question in ['连接充电器前有哪些条件？','安静模式和增强模式有什么区别？','勿扰的时段是什么？']:
        support=planner.support(question,index.chunks)
        assert support['ok'] and not support['missing_concepts']
    assert not planner.support('连接充电器需要量子纠缠条件吗？',index.chunks)['ok']


def test_card_category_requires_the_specific_identifier_in_both_query_and_evidence():
    index=BM25Index();index.add(Chunk('storage','选择microSD卡后，点击格式化。','Device.pdf',1,''));index.build()
    planner=EvidencePlanner(index)
    assert planner.support('microSD卡存储在哪里格式化存储卡？',index.chunks)['ok']
    # Do not infer a different card format, or let the grounded identifier
    # disguise another unrelated requested concept.
    assert not planner.support('CFexpress存储卡在哪里格式化？',index.chunks)['ok']
    assert not planner.support('microSD存储卡支持火星通信吗？',index.chunks)['ok']
