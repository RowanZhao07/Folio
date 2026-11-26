"""API reading uses actual pages, preserves citation numbers and keeps secrets server-side."""
import asyncio
import json
import os

import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient

from src.api_reader import ApiConnection, ReaderError, TRIAL_SOURCE, request_completion
from src.server import create_app
from test_folio import setup_agent


def test_api_pages_settings_and_local_isolation(setup_agent, tmp_path, monkeypatch):
    cfg, agent = setup_agent
    path = cfg.data_dir / '石头_G10S_Pro.pdf'
    with pymupdf.open(path) as pdf:
        pdf.new_page().insert_text((36, 72), 'Only the PDF page contains this sentence.')
        pdf.saveIncr()
    app = create_app(cfg, agent, tmp_path/'api.db', warmup=False)
    calls = []
    response_text = ['第二页的内容。[1]']

    async def provider(base, key, body, cancel):
        assert base == 'http://127.0.0.1:12345/v1'
        assert key == 'test-only-key'
        calls.append(body)
        return {'choices':[{'message':{'content':response_text[0]}}], 'usage':{'completion_tokens':7}}

    monkeypatch.setattr(ApiConnection, '_request', staticmethod(provider))
    settings_url = '/api/settings/connection'
    settings = dict(enabled=True, base_url='http://127.0.0.1:12345/v1/chat/completions', model='reader', images=True)
    with TestClient(app) as client:
        assert not client.get(settings_url).json()['enabled']
        def save(**updates):
            response = client.put(settings_url, json={**settings, **updates})
            response.raise_for_status()
            assert 'test-only-key' not in response.text
            return response.json()
        saved = save(key='test-only-key')
        assert saved['has_key'] and client.get('/api/preferences').json()['model_id'] == 'api'
        assert 'test-only-key' not in client.get(settings_url).text
        assert 'test-only-key' not in client.get('/api/preferences').text
        if os.name == 'nt':
            reopened = ApiConnection(app.state.runtime.store)
            assert reopened.credentials(saved['revision'])[-1] == 'test-only-key'
        mid = next(m['id'] for m in client.get('/api/manuals').json() if m['name'] == path.name)
        def ask(question, mode='answer'):
            sid = client.post('/api/sessions').json()['id']
            payload = dict(question=question, source_id=mid, mode=mode)
            res = client.post(f'/api/sessions/{sid}/chat', json=payload)
            res.raise_for_status()
            return json.loads([line[6:] for line in res.text.splitlines() if line.startswith('data: ')][-1])['result']

        first = ask('阅读第2页，说明这一页的内容。')
        assert first['backend'] == 'api' and first['model_label'] == 'reader'
        assert first['metrics']['output_tokens'] == 7
        assert [(s['manual_id'],s['page_no']) for s in first['sources']] == [(mid,2)]
        parts = calls[-1]['messages'][-1]['content']
        assert 'Only the PDF page' in parts[1]['text'] and 'Only the PDF page' in first['sources'][0]['text']
        assert parts[2]['image_url']['url'].startswith('data:image/jpeg;base64,')
        assert client.get(f'/api/manuals/{mid}/pages/2').status_code == 200
        save(images=False)
        response_text[0] = '引用错误。[13]'
        bad = ask('阅读第2页。')
        assert bad['status'] == 'error' and not bad['sources']
        assert isinstance(calls[-1]['messages'][-1]['content'], str)
        ask('如何扫码连接？', 'evidence')
        assert len(calls) == 2
        assert ask('阅读第99页。')['status'] == 'error' and len(calls) == 2
        assert ask('阅读第1页到第8页。')['status'] == 'clarification' and len(calls) == 2
        response_text[0] = '两页的内容。[1][2]'
        both = ask('对比第1至2页。')
        assert [s['page_no'] for s in both['sources']] == [1,2]
        # Changing destination never forwards the old token.
        changed = save(base_url='https://example.org/v1', enabled=False)
        assert not changed['has_key']
        assert 'api' not in [m['id'] for m in client.get('/api/models').json()['models']]
        assert client.get('/api/preferences').json()['model_id'] == 'default'


def test_evidence_only_server_keeps_saved_api_off(setup_agent, tmp_path):
    cfg, agent = setup_agent
    db = tmp_path/'settings.db'
    settings = dict(enabled=True, base_url='https://example.org/v1', model='reader', images=False)
    with TestClient(create_app(cfg, agent, db, warmup=False)) as client:
        client.put('/api/settings/connection', json=settings).raise_for_status()
    with TestClient(create_app(cfg, agent, db, warmup=False, allow_api=False)) as client:
        assert not client.get('/api/settings/connection').json()['enabled']
        assert client.get('/api/settings/connection').json()['model'] == 'reader'
        assert client.put('/api/settings/connection', json=settings).status_code == 422
        catalog = client.get('/api/models').json()
        assert catalog['selected_id'] == 'default' and not catalog['api_allowed']
        assert 'api' not in [m['id'] for m in catalog['models']]
        sid = client.post('/api/sessions').json()['id']
        assert client.post(f'/api/sessions/{sid}/chat', json={'question':'如何扫码连接？','model_id':'api'}).status_code == 422


def test_trial_uses_draft_and_bound_environment_key(setup_agent, tmp_path, monkeypatch):
    cfg, agent = setup_agent
    with pymupdf.open() as pdf:
        for _ in range(21):
            pdf.new_page()
        pdf[20].insert_text((36, 72), 'Microphone note on the sample page.')
        pdf.save(cfg.data_dir / TRIAL_SOURCE)
    base = 'https://example.org/v1'
    monkeypatch.setenv('OPENAI_BASE_URL', base)
    monkeypatch.setenv('OPENAI_API_KEY', 'test-environment-token')
    keys = []
    async def provider(url, key, body, cancel):
        assert 'Microphone note' in body['messages'][-1]['content']
        keys.append(key)
        return {'choices':[{'message':{'content':'试读回答。[1]'}}], 'model':'served-model'}
    monkeypatch.setattr(ApiConnection, '_request', staticmethod(provider))
    with TestClient(create_app(cfg, agent, tmp_path/'draft.db', warmup=False)) as client:
        route = '/api/settings/connection'
        settings = client.get(route)
        assert 'test-environment-token' not in settings.text
        assert settings.json()['trial']['page'] == 21 and settings.json()['environment']['base_url'] == base
        body = dict(base_url=base, model='requested', images=False, enabled=False, use_environment_key=True)
        assert client.post(route+'/trial',json={**body,'base_url':'https://other.example/v1'}).status_code == 422
        trial = client.post(route+'/trial',json=body)
        assert trial.json()['model'] == 'served-model' and keys == ['test-environment-token']
        assert client.get(route).json() == settings.json()
        client.put(route, json=body).raise_for_status()
        client.post(route+'/trial', json={**body,'use_environment_key':False}).raise_for_status()
        client.post(route+'/trial', json={**body,'base_url':'https://other.example/v1','use_environment_key':False}).raise_for_status()
        assert keys[-2:] == ['test-environment-token', '']


def test_streamed_completion_and_json_only_fallback():
    async def check():
        deltas = [{'choices':[{'delta':{'reasoning_content':'hidden'}}]},
                  {'model':'served','choices':[{'delta':{'content':'答复'}}]},
                  {'choices':[{'delta':{'content':'[1]'},'finish_reason':'stop'}]},
                  {'choices':[], 'usage':{'completion_tokens':3}}]
        sse = ''.join('data: '+json.dumps(d)+'\n\n' for d in deltas)
        for reject, truncate in [(False,False), (True,False), (False,True)]:
            seen = []
            def handler(req):
                payload = json.loads(req.content)
                seen.append(payload.get('stream'))
                if reject:
                    if payload.get('stream'):
                        return httpx.Response(422,json={'error':'stream is not supported'})
                    return httpx.Response(200,json={'choices':[{'message':{'content':'答复[1]'}}]})
                events = sse.splitlines()[2] if truncate else sse+'data: [DONE]\n\n'
                return httpx.Response(200,text=events,headers={'Content-Type':'text/event-stream'})
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                task = request_completion(client,'https://example.org', {'model':'requested'}, {})
                if truncate:
                    with pytest.raises(ReaderError, match='未完整'):
                        await task
                else:
                    result = await task
                    assert result['choices'][0]['message']['content'] == '答复[1]'
                    if not reject:
                        assert result['model'] == 'served' and result['usage']['completion_tokens'] == 3
            assert seen == ([True,None] if reject else [True])
    asyncio.run(check())
