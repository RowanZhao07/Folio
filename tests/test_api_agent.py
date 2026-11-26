import asyncio
import json

import httpx
from fastapi.testclient import TestClient

from src.api_reader import ApiConnection, ToolsUnavailable, read_completion_events
from src.server import create_app
from test_folio import setup_agent


def test_model_drives_tools_then_follows_up_in_chat(setup_agent, tmp_path, monkeypatch):
    cfg, agent = setup_agent
    manual = '石头_G10S_Pro.pdf'
    settings = dict(enabled=True, base_url='https://example.org/v1', model='remote', images=True)
    calls = []

    def tool_call(name, args):
        return {'tool_calls':[{'type':'function','id':'call'+str(len(calls)),
                               'function':{'name':name,'arguments':json.dumps(args)}}]}

    async def provider(base, key, body, cancel):
        messages = body['messages']
        calls.append(1)
        assert set(t['function']['name'] for t in body['tools']) == {'search_manuals','read_pages'}
        receipts = [m for m in messages if m['role']=='tool']
        if not receipts and '接着' in messages[-1]['content']:
            assert any(m['role']=='assistant' and '请扫码' in m['content'] for m in messages)
            message = {'content':'日常回答：很高兴帮到你。'}
        elif len(receipts)==0:
            message = tool_call('read_pages', {'manual':'其他.pdf','pages':[1]})
        elif len(receipts)==1:
            assert 'error' in json.loads(receipts[0]['content'])
            message = tool_call('search_manuals', {'query':'扫码连接', 'manual':manual})
        elif len(receipts)==2:
            assert json.loads(receipts[1]['content'])[0]['manual'] == manual
            message = tool_call('read_pages', {'manual':manual,'pages':[1]})
        else:
            assert len(receipts) == 3 and '扫码' in receipts[-1]['content']
            assert any(p['type']=='image_url' for p in messages[-1]['content'])
            message = {'content':'请扫码连接。[1]'}
        return {'choices':[{'message':message}], 'model':'served', 'usage':{'completion_tokens':2}}

    monkeypatch.setattr(ApiConnection, '_request', staticmethod(provider))
    with TestClient(create_app(cfg, agent, tmp_path/'loop.db', warmup=False)) as client:
        client.put('/api/settings/connection', json=settings).raise_for_status()
        mid = next(m['id'] for m in client.get('/api/manuals').json() if m['name']==manual)
        sid = client.post('/api/sessions').json()['id']
        def ask(question):
            r = client.post(f'/api/sessions/{sid}/chat', json={'question':question,'source_id':mid})
            r.raise_for_status()
            return json.loads([v[6:] for v in r.text.splitlines() if v.startswith('data: ')][-1])['result']
        result = ask('怎样连接？')
        assert result['backend'] == 'api' and result['status'] == 'generated'
        assert result['metrics']['api_requests']==4 and result['metrics']['output_tokens']==8
        assert [(s['source'],s['page_no']) for s in result['sources']] == [(manual,1)]
        assert [t['query'] for t in result['trace'] if t.get('query')] == ['扫码连接']
        assert ask('接着聊吧，谢谢。')['route'] == 'general'
        # Saving a new connection must not forward the preceding conversation.
        client.put('/api/settings/connection',json={**settings,'base_url':'https://other.example/v1'}).raise_for_status()
        async def legacy(base, key, body, cancel):
            assert '请扫码连接。' not in str(body['messages'])
            if body.get('tools'):
                raise ToolsUnavailable('接口不支持工具调用，本机检索')
            assert '二维码' in str(body['messages'][-1]['content'])
            return {'choices':[{'message':{'content':'扫码配对。[1]'}}]}
        monkeypatch.setattr(ApiConnection,'_request',staticmethod(legacy))
        legacy_result=ask('请问如何扫码连接？')
        assert legacy_result['status']=='generated' and legacy_result['warnings']


def test_sse_reassembles_interleaved_tool_arguments():
    args = ['{"query":"扫码"}','{"manual":"A.pdf","pages":[2]}']
    events = [{'choices':[{'delta':{'tool_calls':[
        {'index':i,'id':f'c{i}','function':{'name':name,'arguments':args[i][:3]}}
        for i,name in enumerate(('search_manuals','read_pages'))]}}]},
        {'choices':[{'delta':{'tool_calls':[{'index':i,'function':{'arguments':args[i][3:]}} for i in (1,0)]},
                     'finish_reason':'tool_calls'}]}]
    data = ''.join('data: '+json.dumps(e)+'\n\n' for e in events)+'data: [DONE]\n\n'
    result=asyncio.run(read_completion_events(httpx.Response(200,text=data)))
    calls=result['choices'][0]['message']['tool_calls']
    assert [c['id'] for c in calls] == ['c0','c1']
    assert [c['function']['arguments'] for c in calls] == args
