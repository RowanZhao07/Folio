"""Exercise the public runtime contract, including an actual abrupt subprocess exit."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

import pytest
from fastapi.testclient import TestClient

from src.server import create_app
from src.runs import RunConflict, RunStore
from test_folio import setup_agent
from test_model_concurrency import concurrent_runtime


def events(response):
    response.raise_for_status()
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')]


def test_same_request_replay_and_retry(concurrent_runtime):
    client,agent,rt,_,pool=concurrent_runtime
    sid=client.post('/api/sessions').json()['id']
    url=f'/api/sessions/{sid}/runs'
    payload={'question':'hold','request_id':'stable'}
    responses=list(pool.map(lambda _:client.post(url,json=payload),range(2)))
    assert all(r.status_code==202 for r in responses)
    rid,duplicate=[r.json()['id'] for r in responses]
    assert rid==duplicate and agent.entered.wait(3)
    assert client.get(f'/api/sessions/{sid}').json()['active_run']==rid
    assert client.post(url,json={**payload,'question':'other'}).status_code==409
    agent.release.set()
    stream=events(client.get(f'/api/runs/{rid}/events'))
    last_id=stream[-2]['seq']
    assert events(client.get(f'/api/runs/{rid}/events',headers={'Last-Event-ID':str(last_id)}))==stream[-1:]
    assert client.get(f'/api/runs/{rid}/events?after='+str(stream[-1]['seq'])).text==''
    assert len(agent.events)==2
    assert len(client.get(f'/api/sessions/{sid}').json()['messages'])==2
    failed=client.post(url,json={'question':'fail'}).json()['id']
    assert events(client.get(f'/api/runs/{failed}/events'))[-1]['event']=='error'
    assert client.post(f'/api/runs/{failed}/retry').status_code==202
    assert events(client.get(f'/api/runs/{failed}/events'))[-1]['attempt']==2
    assert len(client.get(f'/api/sessions/{sid}').json()['messages'])==4
    next_id=client.post(url,json={'question':'later'}).json()['id']
    events(client.get(f'/api/runs/{next_id}/events'))
    assert client.post(f'/api/runs/{failed}/retry').status_code==409


def test_revision_change_and_bounded_recovery(tmp_path):
    store=RunStore(tmp_path/'queue.db')
    sid=store.create()['id']
    rid,_=store.submit(sid,'key',{'question':'test','model_id':'default'},'v1')
    assert store.claim()==rid
    store.checkpoint(store.get_run(rid),'verify',{'example':True})
    store.recover('v2')
    assert store.get_run(rid)['node']=='scope'
    assert store.get_run(rid)['checkpoint'] is None
    for _ in range(5):
        if store.claim() is None:
            break
        store.recover('v2')
    assert store.get_run(rid)['state']=='failed'
    assert store.get(sid)['messages'][-1]['result']['failure']['type']=='recovery_limit'
    assert store.retry(rid,'v2')==sid


def test_retry_respects_capacity_and_waits_its_turn(tmp_path):
    store=RunStore(tmp_path/'capacity.db')
    payload={'question':'what','model_id':'default'}
    rid,_=store.submit(store.create()['id'],'initial',payload,'v')
    store.finish(store.get_run(rid),{'status':'error','answer':'failed','sources':[]})
    queue=[store.submit(store.create()['id'],str(i),payload,'v')[0] for i in range(32)]
    with pytest.raises(RunConflict,match='已满'):
        store.retry(rid,'v')
    first=store.claim()
    assert first==queue[0]
    store.finish(store.get_run(first),{'status':'error','answer':'failed','sources':[]})
    store.retry(rid,'v')
    assert store.claim()==queue[1]


def test_permissions_memory_and_mcp_after_restart(setup_agent,tmp_path,monkeypatch):
    cfg,agent=setup_agent
    db=tmp_path/'local.db'
    monkeypatch.setenv('FOLIO_MCP_TOKEN','test-only')
    def rpc(c,method,params=None):
        return c.post('/mcp',headers={'Authorization':'Bearer test-only'},
                      json={'jsonrpc':'2.0','id':7,'method':method,'params':params or {}}).json()
    with TestClient(create_app(cfg,agent,db,warmup=False)) as c:
        assert c.post('/mcp',json={}).status_code==401
        assert c.get('/api/memory',headers={'Authorization':'Bearer test-only'}).status_code==403
        assert c.post('/mcp',headers={'Origin':'https://example.org'}).status_code==403
        assert rpc(c,'initialize')['result']['capabilities']['tools']
        assert {v['name'] for v in rpc(c,'tools/list')['result']['tools']}=={'manuals.list','manuals.search'}
        rows=rpc(c,'tools/call',{'name':'manuals.search','arguments':{'query':'扫码连接','limit':1}})
        assert '扫码' in rows['result']['content'][0]['text']
        assert 'error' in rpc(c,'tools/call',{'name':'memory.forget'})
        assert 'error' in rpc(c,'tools/call',{'name':'manuals.search','arguments':{'query':'扫码','limit':99}})
        sid=c.post('/api/sessions').json()['id']
        rid=c.post(f'/api/sessions/{sid}/runs',json={'question':'石头 G10S Pro 怎样连接石头 APP？','mode':'evidence'}).json()['id']
        result=events(c.get(f'/api/runs/{rid}/events'))[-1]['result']
        assert '扫码' in result['answer']
        tools=[e for e in c.get('/api/runs/'+rid).json()['events'] if e['event']=='tool']
        assert tools and {v['principal'] for v in tools}=={'evidence'}
        url=f'/api/runs/{rid}/memory/1'
        mid=c.post(url).json()['id']
        assert c.post(url).json()['id']==mid
        assert c.post(f'/api/runs/{rid}/memory/999').status_code==404
        aid=c.post(f'/api/memory/{mid}/removal').json()['id']
        assert c.put('/api/preferences/model',json={'model_id':'default'}).status_code==200
    with TestClient(create_app(cfg,agent,db,warmup=False)) as c:
        assert c.get('/api/approvals').json()[0]['id']==aid
        assert c.get('/api/preferences').json()['model_id']=='default'
        assert c.post(f'/api/approvals/{aid}',json={'approve':False}).json()['status']=='rejected'
        saved=c.get('/api/memory').json()[0]
        assert saved['page']==result['sources'][0]['page_no'] and saved['excerpt']==result['sources'][0]['text']
        expired=c.post(f'/api/memory/{mid}/removal').json()['id']
        with c.app.state.runtime.store.connect() as connection:
            connection.execute('UPDATE approvals SET expires=0 WHERE id=?',(expired,))
        assert c.get('/api/approvals').json()==[]
        assert c.post(f'/api/approvals/{expired}',json={'approve':True}).status_code==409
        assert c.get('/api/memory').json()[0]['id']==mid
        bid=c.post(f'/api/memory/{mid}/removal').json()['id']
        for _ in range(2):
            assert c.post(f'/api/approvals/{bid}',json={'approve':True}).json()['status']=='approved'
        assert not c.get('/api/memory').json()
        audit=c.get('/api/audit').json()
        assert sum(e['outcome']=='approved' for e in audit)==1
        assert sum(e['outcome']=='expired' for e in audit)==1
        assert any(e['principal']=='mcp' and e['outcome']=='denied' for e in audit)


def test_two_servers_cannot_claim_the_same_workspace(setup_agent,tmp_path):
    cfg,agent=setup_agent
    database=tmp_path/'one-worker.sqlite'
    with TestClient(create_app(cfg,agent,database,warmup=False)) as owner:
        with pytest.raises(RuntimeError,match='已有 Folio'):
            with TestClient(create_app(cfg,agent,database,warmup=False)):
                pytest.fail('The second worker acquired the same workspace')
        assert owner.get('/api/health').json()['status']=='ready'
    with TestClient(create_app(cfg,agent,database,warmup=False)) as successor:
        assert successor.get('/api/health').json()['status']=='ready'


def serve_fixture(path,port,pause):
    # An isolated rule backend and a real graph. Kill only this test process.
    import uvicorn
    from src.agent import ProductDocAgent
    from src.chunker import Chunk
    from src.config import Config
    from src.indexer import BM25Index
    from src.llm import RuleBasedLLM
    from src.retriever import Retriever
    cfg=Config(data_dir=path,index_dir=path,llm_backend='rule',min_score=.1)
    index=BM25Index()
    index.add(Chunk('one','打开石头 APP，点击扫码连接按钮。打开机器人上盖，扫描机身二维码。','石头_G10S_Pro.pdf',1,'连接石头APP'))
    index.build()
    class InterruptedAgent(ProductDocAgent):
        def _generate(self,state):
            with (path/'calls').open('a',encoding='utf8') as f:
                f.write('generate\n')
            return super()._generate(state)
        def _verify(self,state):
            if pause:
                (path/'at-verify').touch()
                time.sleep(60)
            return super()._verify(state)
    agent=InterruptedAgent(Retriever(index,cfg),RuleBasedLLM(),cfg)
    uvicorn.run(create_app(cfg,agent,path/'db.sqlite',warmup=False),host='127.0.0.1',port=port,log_level='warning')


def test_disconnect_process_kill_and_resume(tmp_path):
    import pymupdf
    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.save(tmp_path/'石头_G10S_Pro.pdf')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port=sock.getsockname()[1]
    root=Path(__file__).resolve().parents[1]
    base=f'http://127.0.0.1:{port}'
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def request(endpoint,body=None):
        data=None if body is None else json.dumps(body).encode()
        return opener.open(urllib.request.Request(base+endpoint,data,headers={'Content-Type':'application/json'}),timeout=15)
    def wait_until(check):
        until=time.monotonic()+35
        while time.monotonic()<until:
            try:
                if check():
                    return
            except (urllib.error.URLError,ConnectionError):
                pass
            time.sleep(.05)
        pytest.fail('Timed out waiting for fixture')
    def start(pause):
        arg=[sys.executable,'-X','utf8',str(Path(__file__).resolve()),str(tmp_path),str(port),str(int(pause))]
        return subprocess.Popen(arg,cwd=root,env={**os.environ,'PYTHONPATH':str(root)},stdin=subprocess.DEVNULL)
    proc=start(True)
    try:
        wait_until(lambda:json.load(request('/api/health'))['status']=='ready')
        sid=json.load(request('/api/sessions',{}))['id']
        rid=json.load(request(f'/api/sessions/{sid}/runs',{'question':'石头 G10S Pro 怎样连接石头 APP？','mode':'evidence'}))['id']
        with request(f'/api/runs/{rid}/events') as stream:
            assert stream.readline().startswith(b'id:')
        wait_until(lambda:(tmp_path/'at-verify').exists())
        assert json.load(request(f'/api/runs/{rid}'))['node']=='verify'
        proc.kill()
        proc.wait(timeout=10)
        proc=start(False)
        wait_until(lambda:json.load(request('/api/health'))['status']=='ready')
        with request(f'/api/runs/{rid}/events') as stream:
            log=[json.loads(line[6:]) for line in stream if line.startswith(b'data: ')]
        result=log[-1]['result']
        assert result['status']=='generated' and '扫码' in result['answer']
        assert result['sources'][0]['page_no']==1 and result['sources'][0]['manual_id']
        assert log[-1]['attempt']==2 and any(e.get('stage')=='recovery' for e in log)
        assert (tmp_path/'calls').read_text().splitlines()==['generate']
        assert len(json.load(request(f'/api/sessions/{sid}'))['messages'])==2
    finally:
        proc.kill()
        proc.wait(timeout=10)


if __name__=='__main__':
    serve_fixture(Path(sys.argv[1]),int(sys.argv[2]),bool(int(sys.argv[3])))

