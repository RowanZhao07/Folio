"""Model routing must be real, persistent, offline, and isolated between requests."""
import json
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from src.config import Config
from src.model_catalog import ModelSpec, local_model_ready, model_catalog
from src.server import create_app


class FakeModel:
    state = 'ready'
    device = 'cpu'

    def __init__(self, name):
        self.name = name
        self.unloaded = False

    def unload(self):
        self.unloaded = True


class RoutedAgent:
    def __init__(self):
        self.llm = FakeModel('first')
        self.retriever = SimpleNamespace(index=SimpleNamespace(chunks=[]), dense=None, dense_error='')
        self.figure_index = SimpleNamespace(by_page={}, error='')
        self._langgraph_app = True
        self.using_langgraph = True
        self.calls = []

    def answer(self, question, history, **kwargs):
        self.calls.append(self.llm.name)
        result = {'answer': self.llm.name, 'status': 'generated', 'backend': 'local_model',
                  'trace': [], 'sources': [], 'active_sources': [], 'dialogue_context': {}}
        if kwargs['response_mode'] == 'evidence':
            result.update(answer='original', backend='evidence')
        return result


@pytest.fixture
def routed(tmp_path, monkeypatch):
    import src.server as server
    cfg = Config(data_dir=tmp_path, index_dir=tmp_path)
    agent = RoutedAgent()
    monkeypatch.setattr(server, 'local_model_ready', lambda path: path != 'missing')
    monkeypatch.setattr(server, 'build_llm', lambda cfg: FakeModel(cfg.llm_model_path))
    app = create_app(cfg, agent, tmp_path / 'chat.sqlite3', warmup=False)
    app.state.runtime.models = {
        'default': ModelSpec('default', 'First model', 'first'),
        'second': ModelSpec('second', 'Second model', 'second'),
        'missing': ModelSpec('missing', 'Missing model', 'missing'),
    }
    with TestClient(app) as client:
        yield client, agent, app.state.runtime


def answer(client, sid, **body):
    response = client.post(f'/api/sessions/{sid}/chat', json={'question': 'test', **body})
    assert response.status_code == 200
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')]
    return events[-1]['result']


def test_models_route_and_survive_reload(routed):
    client, agent, runtime = routed
    old = agent.llm
    assert [m['available'] for m in client.get('/api/models').json()['models']] == [True, True, False]
    sid = client.post('/api/sessions').json()['id']
    second = answer(client, sid, model_id='second')
    assert second['answer'] == 'second' and second['model_id'] == 'second' and second['model_used']
    assert old.unloaded
    first = answer(client, sid, model_id='default')
    assert first['answer'] == 'first' and agent.calls == ['second', 'first']
    messages = client.get(f'/api/sessions/{sid}').json()['messages']
    assert messages[1]['result']['model_label'] == 'Second model'
    assert messages[1]['result']['trace'][0]['tool'] == 'LocalModelRuntime'
    assert runtime.active_model_id == 'default'


def test_browser_launch_acknowledges_only_the_requested_page(routed):
    client, _, _ = routed
    assert not client.get('/api/health?launch=123').json()['page_opened']
    assert client.get('/?launch=123').status_code == 200
    assert client.get('/api/health?launch=123').json()['page_opened']
    assert not client.get('/api/health?launch=456').json()['page_opened']
    assert 'page_opened' not in client.get('/api/health').json()


def test_ready_waits_for_the_first_dense_embedding(tmp_path):
    entered, finish = threading.Event(), threading.Event()
    def embed(texts, is_query):
        entered.set()
        assert finish.wait(10)

    agent = RoutedAgent()
    agent.retriever.dense = SimpleNamespace(embed=embed)
    app = create_app(Config(data_dir=tmp_path, index_dir=tmp_path), agent, tmp_path / 'chat.sqlite3')
    with TestClient(app) as client:
        try:
            assert entered.wait(10)
            health = client.get('/api/health').json()
            assert health['model_state'] == 'ready'
            assert health['status'] != 'ready' and health['retrieval'] != 'hybrid'
        finally:
            finish.set()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            health = client.get('/api/health').json()
            if health['status'] == 'ready':
                break
            time.sleep(.01)
        assert health['status'] == 'ready' and health['retrieval'] == 'hybrid'


@pytest.mark.parametrize('model_id', ['missing', '../../arbitrary', 'https://remote/model'])
def test_unavailable_or_unlisted_model_rejected_before_saving(routed, model_id):
    client, agent, _ = routed
    sid = client.post('/api/sessions').json()['id']
    response = client.post(f'/api/sessions/{sid}/chat', json={'question': 'test', 'model_id': model_id})
    assert response.status_code == 422
    assert client.get(f'/api/sessions/{sid}').json()['messages'] == []
    assert agent.calls == []


def test_evidence_mode_does_not_switch_or_claim_model_use(routed):
    client, agent, runtime = routed
    old = agent.llm
    sid = client.post('/api/sessions').json()['id']
    result = answer(client, sid, model_id='second', mode='evidence')
    assert result['backend'] == 'evidence' and not result['model_used']
    assert runtime.active_model_id == 'default' and not old.unloaded


def test_incomplete_shards_not_available(tmp_path):
    (tmp_path / 'config.json').write_text('{}')
    (tmp_path / 'tokenizer.json').write_text('{}')
    (tmp_path / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {'a': 'a.safetensors', 'b': 'b.safetensors'}}))
    (tmp_path / 'a.safetensors').write_bytes(b'1')
    assert not local_model_ready(str(tmp_path))
    (tmp_path / 'b.safetensors').write_bytes(b'2')
    assert local_model_ready(str(tmp_path))


def test_evidence_only_launch_cannot_load_a_generation_model():
    models = model_catalog(Config(llm_backend='rule'))
    assert set(models) == {'default'} and models['default'].backend == 'rule'
