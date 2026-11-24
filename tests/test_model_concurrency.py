"""Concurrent HTTP requests must not switch or cancel another request's model."""
from concurrent.futures import ThreadPoolExecutor
import json
import threading
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from src.config import Config
from src.model_catalog import ModelSpec
from src.server import create_app


class ResidentModel:
    state = 'ready'
    device = 'cpu'

    def __init__(self, name, events):
        self.name = name
        self.events = events
        self.unloaded = False

    def unload(self):
        self.events.append(('unload', self.name))
        self.unloaded = True


class GatedAgent:
    using_langgraph = True
    _langgraph_app = True

    def __init__(self):
        self.events = []
        self.llm = ResidentModel('first', self.events)
        self.retriever = SimpleNamespace(index=SimpleNamespace(chunks=[]), dense=None, dense_error='')
        self.figure_index = SimpleNamespace(by_page={}, error='')
        self.entered = threading.Event()
        self.release = threading.Event()

    def answer(self, question, history, **kwargs):
        resident = self.llm
        self.events.append(('start', question, resident.name))
        trace = {'stage': 'retrieve', 'label': '检索测试手册', 'elapsed_ms': 1}
        kwargs['emit']({'event': 'stage', **trace})
        if question == 'hold':
            self.entered.set()
            for _ in range(500):
                if self.release.wait(.01) or kwargs['cancel'].is_set():
                    break
            else:
                raise AssertionError('test did not release the first request')
        assert resident is self.llm and not resident.unloaded, 'model changed while a request was using it'
        self.events.append(('finish', question, resident.name))
        if question == 'fail':
            raise RuntimeError('simulated inference failure')
        cancelled = kwargs['cancel'].is_set()
        return {'status': 'cancelled' if cancelled else 'generated', 'answer': resident.name,
                'backend': 'none' if cancelled else 'local_model', 'trace': [trace], 'sources': [],
                'active_sources': [], 'dialogue_context': {}}


@pytest.fixture
def concurrent_runtime(tmp_path, monkeypatch):
    import src.server as server
    agent = GatedAgent()
    monkeypatch.setattr(server, 'local_model_ready', lambda path: True)

    def build(cfg):
        agent.events.append(('build', cfg.llm_model_path))
        return ResidentModel(cfg.llm_model_path, agent.events)

    monkeypatch.setattr(server, 'build_llm', build)
    app = create_app(Config(data_dir=tmp_path, index_dir=tmp_path), agent,
                     tmp_path / 'concurrent.sqlite3', warmup=False)
    runtime = app.state.runtime
    runtime.models = {'default': ModelSpec('default', 'First', 'first'),
                      'second': ModelSpec('second', 'Second', 'second')}
    waiting = threading.Event()
    decorate = runtime.decorate_trace

    def observe(item):
        if item.get('status') == 'waiting':
            waiting.set()
        return decorate(item)

    monkeypatch.setattr(runtime, 'decorate_trace', observe)
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=2) as pool:
        try:
            yield client, agent, runtime, waiting, pool
        finally:
            agent.release.set()


def post(client, sid, question, model='default'):
    response = client.post(f'/api/sessions/{sid}/chat',
                           json={'question': question, 'model_id': model})
    assert response.status_code == 200
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')]


def sessions(client):
    return [client.post('/api/sessions').json()['id'] for _ in range(2)]


def test_cancelled_waiter_does_not_call_agent_switch_model_or_cancel_owner(concurrent_runtime):
    client, agent, runtime, waiting, pool = concurrent_runtime
    first, second = sessions(client)
    owner = pool.submit(post, client, first, 'hold')
    assert agent.entered.wait(3)
    waiter = pool.submit(post, client, second, 'other', 'second')
    assert waiting.wait(3)
    assert client.post(f'/api/sessions/{second}/cancel').json()['cancelled']
    stopped = waiter.result(timeout=3)[-1]['result']
    assert stopped['status'] == 'cancelled' and not stopped['model_used']
    assert runtime.active_model_id == 'default'
    assert not runtime.active[first].is_set()
    assert agent.events == [('start', 'hold', 'first')]
    agent.release.set()
    answer = owner.result(timeout=3)[-1]['result']
    assert answer['answer'] == 'first' and answer['status'] == 'generated'
    assert not runtime.active and not runtime.answer_lock.locked()


def test_waiter_switches_only_after_owner_finishes_and_unloads_before_build(concurrent_runtime):
    client, agent, runtime, waiting, pool = concurrent_runtime
    first, second = sessions(client)
    owner = pool.submit(post, client, first, 'hold')
    assert agent.entered.wait(3)
    waiter = pool.submit(post, client, second, 'other', 'second')
    assert waiting.wait(3)
    assert agent.events == [('start', 'hold', 'first')]
    agent.release.set()
    a = owner.result(timeout=3)[-1]['result']
    b = waiter.result(timeout=3)[-1]['result']
    assert (a['answer'], a['model_id']) == ('first', 'default')
    assert (b['answer'], b['model_id']) == ('second', 'second')
    assert agent.events == [('start', 'hold', 'first'), ('finish', 'hold', 'first'),
                            ('unload', 'first'), ('build', 'second'),
                            ('start', 'other', 'second'), ('finish', 'other', 'second')]
    assert not runtime.active and not runtime.answer_lock.locked()


def test_cancelling_owner_releases_queued_request_without_cancelling_it(concurrent_runtime):
    client, agent, runtime, waiting, pool = concurrent_runtime
    first, second = sessions(client)
    owner = pool.submit(post, client, first, 'hold')
    assert agent.entered.wait(3)
    waiter = pool.submit(post, client, second, 'other', 'second')
    assert waiting.wait(3)
    assert client.post(f'/api/sessions/{first}/cancel').json()['cancelled']
    assert owner.result(timeout=3)[-1]['result']['status'] == 'cancelled'
    assert waiter.result(timeout=3)[-1]['result']['status'] == 'generated'
    assert runtime.active_model_id == 'second'


def test_failed_answer_releases_model_lock_and_persists_error(concurrent_runtime):
    client, agent, runtime, waiting, pool = concurrent_runtime
    first, second = sessions(client)
    failed = post(client, first, 'fail')
    assert failed[-1]['event'] == 'error'
    stored = client.get(f'/api/sessions/{first}').json()['messages'][-1]['result']
    assert stored['status'] == 'error' and not stored['model_used']
    assert not runtime.active and not runtime.answer_lock.locked()
    recovered = post(client, second, 'other', 'second')[-1]['result']
    assert recovered['status'] == 'generated' and recovered['answer'] == 'second'


def test_second_request_in_same_session_is_rejected_without_extra_message(concurrent_runtime):
    client, agent, runtime, waiting, pool = concurrent_runtime
    first, _ = sessions(client)
    owner = pool.submit(post, client, first, 'hold')
    assert agent.entered.wait(3)
    duplicate = client.post(f'/api/sessions/{first}/chat', json={'question': 'duplicate', 'model_id': 'second'})
    assert duplicate.status_code == 409
    assert len(client.get(f'/api/sessions/{first}').json()['messages']) == 1
    agent.release.set()
    assert owner.result(timeout=3)[-1]['result']['status'] == 'generated'


def test_queued_live_trace_and_persisted_trace_share_the_request_clock(concurrent_runtime):
    client, agent, runtime, waiting, pool = concurrent_runtime
    first, second = sessions(client)
    owner = pool.submit(post, client, first, 'hold')
    assert agent.entered.wait(3)
    waiter = pool.submit(post, client, second, 'other', 'second')
    assert waiting.wait(3)
    threading.Event().wait(.06)  # Give the queued request a measurable waiting period.
    agent.release.set()
    owner.result(timeout=3)
    events = waiter.result(timeout=3)
    live = next(e for e in events if e.get('stage') == 'retrieve')
    stored = next(e for e in events[-1]['result']['trace'] if e['stage'] == 'retrieve')
    assert live['elapsed_ms'] >= 50
    assert live['elapsed_ms'] == stored['elapsed_ms']
