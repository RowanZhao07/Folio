"""Deterministic regressions for the harness, retrieval, persistence and HTTP boundary."""
import json
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.agent import ProductDocAgent
from src.chunker import Chunk, split_document
from src.config import Config
from src.indexer import BM25Index
from src.llm import BaseLLM, RuleBasedLLM, focused_text
from src.loader import Document, PageText
from src.retriever import Retriever
from src.server import create_app
from src.store import ConversationStore
from src.tokenizer import tokenize


@pytest.fixture
def setup_agent(tmp_path):
    cfg = Config(data_dir=tmp_path/'manuals',index_dir=tmp_path/'index',llm_backend='rule',min_score=.1)
    cfg.data_dir.mkdir()
    index=BM25Index()
    data=[('石头_G10S_Pro.pdf','打开石头 APP，点击扫码连接按钮。打开机器人上盖，扫描机身二维码。仅支持 2.4GHz 网络。'),
          ('石头_G10S_Pro.pdf','连接失败时重置 WiFi，然后重新扫码配对。'),
          ('华为_WATCH_GT4.pdf','打开手表应用列表，选择心率，测量心率。'),
          ('其他.pdf','电源充电 电池电量'),('其他.pdf','更换尘袋 清洗滤网'),('其他.pdf','运输包装保修说明')]
    for i,(source,text) in enumerate(data):
        index.add(Chunk(str(i),text,source,1,''))
    index.build()
    import pymupdf
    for name in set(s for s,_ in data):
        doc=pymupdf.open();doc.new_page();doc.save(cfg.data_dir/name);doc.close()
    agent=ProductDocAgent(Retriever(index,cfg),RuleBasedLLM(),cfg)
    return cfg,agent


def test_postings_matches_exhaustive_bm25(setup_agent):
    _,a=setup_agent;i=a.retriever.index;q='扫码连接网络'
    expected=sorted([(c.chunk_id,i.score(tokenize(q),n)) for n,c in enumerate(i.chunks)],key=lambda p:-p[1])
    actual=[(c.chunk_id,s) for c,s in i.search(q,20)]
    assert actual==[(cid,s) for cid,s in expected if s>0]


def test_filter_before_topk(setup_agent):
    _,a=setup_agent
    assert all(c.source=='华为_WATCH_GT4.pdf' for c,_ in a.retriever.index.search('扫码心率',1,sources=['华为_WATCH_GT4.pdf']))
    assert a.retriever.index.search('扫码',1,sources=[])==[]


def test_dense_only_called_once_and_query_cached(setup_agent):
    cfg,a=setup_agent;cfg.enable_dense=True
    class Dense:
        count=0
        def search(self,q,top_k,sources=None):
            self.count+=1
            return [(a.retriever.index.chunks[0],.8)]
    dense=Dense();r=Retriever(a.retriever.index,cfg,dense)
    first=r.retrieve('扫码');second=r.retrieve('扫码')
    assert dense.count==1 and first['mode']=='hybrid'
    assert second['cache_hit'] and not first['cache_hit']


def test_dense_failure_preserves_sparse_results(setup_agent):
    cfg,a=setup_agent;cfg.enable_dense=True
    class Dense:
        def search(self,*args,**kwargs):raise RuntimeError('offline')
    r=Retriever(a.retriever.index,cfg,Dense()).retrieve('扫码')
    assert r['mode']=='sparse' and r['chunks'] and r['warning']


def test_numbered_steps_are_not_dropped():
    text='连接石头APP\n1. 下载 APP。\n2. 打开 APP。\n3. 打开上盖扫码。\n4. 添加机器人。'
    chunks=split_document(Document('test.pdf',Path('test.pdf'),[PageText(1,text)]),Config())
    joined='\n'.join(c.text for c in chunks)
    for line in text.splitlines():assert line in joined


def test_named_subsection_excludes_other_app_but_keeps_final_step():
    chunk=Chunk('1','连接石头APP：\n1. 下载应用。\n2. 扫码。\n3. 打开上盖。\n4. 添加机器人。\n连接米家APP：\n点击右上角加号。','石头.pdf',1,'')
    text,focused=focused_text('怎样连接石头 APP？',chunk)
    assert focused and '4. 添加机器人' in text and '米家' not in text


def test_no_page_crossing_or_long_line_truncation():
    cfg=Config(chunk_size=100,chunk_overlap=20,max_chunk_size=140)
    pages=[PageText(1,'甲'*350+'第一尾'),PageText(2,'乙'*350+'第二尾')]
    chunks=split_document(Document('test.pdf',Path('test.pdf'),pages),cfg)
    assert all(len(c.text)<=cfg.max_chunk_size for c in chunks)
    assert '第一尾' in ''.join(c.text for c in chunks if c.page_no==1)
    assert '第二尾' in ''.join(c.text for c in chunks if c.page_no==2)
    assert all('乙' not in c.text for c in chunks if c.page_no==1)
    assert all('甲' not in c.text for c in chunks if c.page_no==2)


def test_product_scope_and_followup(setup_agent):
    _,a=setup_agent;r=a.answer('石头如何扫码连接？')
    assert r['status']=='generated'
    second=a.answer('那连接失败了怎么办？',history=[{'role':'user','content':r['question']},{'role':'assistant','content':r['answer']}],active_sources=r['active_sources'])
    assert second['status']=='generated'
    assert all(s['source']=='石头_G10S_Pro.pdf' for s in second['sources'])


def test_explicit_new_product_overrides_history(setup_agent):
    _,a=setup_agent
    r=a.answer('华为 WATCH GT4 如何测量心率？',active_sources=['石头_G10S_Pro.pdf'])
    assert r['active_sources']==['华为_WATCH_GT4.pdf']


def test_selected_product_mismatch_needs_clarification(setup_agent):
    _,a=setup_agent;r=a.answer('华为 WATCH GT4 如何测量心率？',sources=['石头_G10S_Pro.pdf'])
    assert r['status']=='clarification' and not r['sources']


def test_generic_operation_asks_for_product(setup_agent):
    _,a=setup_agent
    assert a.answer('怎么连接手机？')['status']=='clarification'


def test_hyphenated_product_does_not_swamp_task_terms(setup_agent):
    _,a=setup_agent
    source='TP-LINK_WiFi6_无线路由器.pdf'
    a.aliases[source]={'tplink','路由器'}
    seen=[]
    original=a.retriever.retrieve
    def capture(query,sources=None):
        seen.append(query)
        return original(query,sources=sources)
    a.retriever.retrieve=capture
    a.answer('TP-LINK 路由器第一次如何设置管理员密码？')
    assert 'TP-LINK' not in seen[0] and '管理员密码' in seen[0]


def test_missing_evidence_never_generates(setup_agent):
    _,a=setup_agent
    class Never(BaseLLM):
        def generate(self,*args):raise AssertionError('must not run')
    a.llm=Never();r=a.answer('量子纠缠红烧肉')
    assert r['status']=='no_answer' and not r['sources'] and r['attempts']<=2


def test_failure_is_labelled_evidence_fallback(setup_agent):
    _,a=setup_agent
    class Broken(BaseLLM):
        def generate(self,*args):raise RuntimeError('load failure')
    a.llm=Broken();events=[];r=a.answer('石头扫码连接',emit=events.append)
    assert r['backend']=='evidence' and r['warnings']
    assert any(e['event']=='replace' for e in events)


def test_invalid_citation_removed(setup_agent):
    _,a=setup_agent
    class Invalid(BaseLLM):
        def generate(self,*args):return '点击扫码连接 [99] [1]'
    a.llm=Invalid();r=a.answer('石头扫码连接')
    assert '[99]' not in r['answer'] and '[1]' in r['answer'] and r['warnings']


def test_unsupported_model_instruction_falls_back_to_original(setup_agent):
    _,a=setup_agent
    class Invented(BaseLLM):
        def generate(self,*args):return '打开虚构控制台，输入管理员密码并点击一键连接。[1]'
    a.llm=Invented();r=a.answer('石头扫码连接')
    assert r['backend']=='evidence' and '虚构控制台' not in r['answer']
    assert any('一致性检查' in warning for warning in r['warnings'])


def test_exact_cited_excerpt_passes_grounding_check(setup_agent):
    _,a=setup_agent
    assert a._grounded_excerpt('打开石头 APP，点击扫码连接按钮。[1]',a.retriever.index.chunks[:1])
    assert not a._grounded_excerpt('打开石头 APP，点击扫码连接按钮。[2]',a.retriever.index.chunks[:1])


def test_cancellation_stops_before_inference(setup_agent):
    _,a=setup_agent;stop=threading.Event();stop.set();r=a.answer('石头扫码连接',cancel=stop)
    assert r['status']=='cancelled' and r['backend']=='none'


def test_trace_precedes_answer_and_evidence_matches(setup_agent):
    _,a=setup_agent;events=[];r=a.answer('石头扫码连接',emit=events.append)
    types=[e['event'] for e in events]
    assert types.index('sources')<types.index('token')
    assert r['sources'][0]['text']==r['chunks'][0].text
    assert r['trace'][-1]['stage']=='verify'


def test_sqlite_persists_and_deletes_session(tmp_path):
    path=tmp_path/'db.sqlite3';s=ConversationStore(path);sid=s.create()['id'];s.append(sid,'user','如何连接？')
    reopened=ConversationStore(path);assert reopened.get(sid)['messages'][0]['content']=='如何连接？'
    assert reopened.get(sid)['title']=='如何连接？'
    assert reopened.delete(sid) and reopened.get(sid) is None
    with reopened.connect() as db:assert db.execute('select count(*) from messages').fetchone()[0]==0


@pytest.fixture
def client(setup_agent,tmp_path):
    cfg,a=setup_agent
    with TestClient(create_app(cfg,a,tmp_path/'api.sqlite3',warmup=False)) as c:
        yield c


def test_stream_api_and_reload(client):
    sid=client.post('/api/sessions').json()['id']
    response=client.post(f'/api/sessions/{sid}/chat',json={'question':'石头如何扫码连接？'})
    assert response.status_code==200
    events=[json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')]
    assert events[0]['event']=='start' and events[-1]['event']=='done'
    assert events[-1]['result']['backend']=='evidence'
    assert 'chunks' not in events[-1]['result']
    messages=client.get(f'/api/sessions/{sid}').json()['messages']
    assert len(messages)==2 and messages[-1]['result']['sources'][0]['manual_id']


def test_frontend_upgrade_uses_fresh_asset_urls(setup_agent, tmp_path, monkeypatch):
    import re
    import src.server as server
    static = tmp_path / 'web'
    static.mkdir()
    (static / 'index.html').write_text('<script src="/static/app.js"></script><link href="/static/style.css">')
    (static / 'app.js').write_text('old interface')
    (static / 'style.css').write_text('body{}')
    monkeypatch.setattr(server, 'REPO_ROOT', tmp_path)
    cfg, agent = setup_agent
    with TestClient(create_app(cfg, agent, tmp_path / 'assets.sqlite3', warmup=False)) as browser:
        before = browser.get('/')
        old_url = re.search(r'src="([^"]+)"', before.text)[1]
        assert before.headers['cache-control'] == 'no-store'
        assert browser.get(old_url).text == 'old interface'
        (static / 'app.js').write_text('new figure interface')
        after = browser.get('/')
        new_url = re.search(r'src="([^"]+)"', after.text)[1]
        assert new_url != old_url
        asset = browser.get(new_url)
        assert asset.text == 'new figure interface'
        assert asset.headers['cache-control'] == 'no-cache'


@pytest.mark.parametrize('question',['','   ','x'*2001])
def test_question_validation(client,question):
    sid=client.post('/api/sessions').json()['id']
    assert client.post(f'/api/sessions/{sid}/chat',json={'question':question}).status_code==422
    assert client.get(f'/api/sessions/{sid}').json()['messages']==[]


def test_source_paths_and_page_bounds(client):
    m=client.get('/api/manuals').json()[0]
    assert client.get(f"/api/manuals/{m['id']}/pages/1").headers['content-type']=='image/png'
    assert client.get(f"/api/manuals/{m['id']}/pages/0").status_code==404
    assert client.get(f"/api/manuals/{m['id']}/pages/99").status_code==404
    assert client.get('/api/manuals/not-a-file/pdf').status_code==404


def test_origin_and_host_boundary(client):
    assert client.post('/api/sessions',headers={'origin':'https://other.example'}).status_code==403
    assert client.get('/api/health',headers={'host':'evil.example'}).status_code==403
    assert client.post('/api/sessions',headers={'origin':'http://testserver'}).status_code==201


def test_session_delete_and_invalid_id(client):
    assert client.get('/api/sessions/missing').status_code==404
    sid=client.post('/api/sessions').json()['id']
    assert client.patch(f'/api/sessions/{sid}',json={'title':'连接问题'}).status_code==200
    assert client.delete(f'/api/sessions/{sid}').status_code==200
    assert client.get(f'/api/sessions/{sid}').status_code==404

def test_historical_pdf_wrap_repair_does_not_edit_user_or_stored_messages(client):
    sid = client.post('/api/sessions').json()['id']
    store = client.app.state.runtime.store
    content = '拍摄画 面，Osmo Pocket 3，15 mm。'
    store.append(sid, 'user', content)
    store.append(sid, 'assistant', content, {'answer':content, 'backend':'evidence',
                  'sources':[{'text':content, 'citation':1}]})
    messages = client.get('/api/sessions/' + sid).json()['messages']
    assert messages[0]['content'] == content
    expected = '拍摄画面，Osmo Pocket 3，15 mm。'
    assert messages[1]['content'] == messages[1]['result']['answer'] == expected
    assert messages[1]['result']['sources'][0]['text'] == expected
    assert store.get(sid)['messages'][1]['content'] == content
