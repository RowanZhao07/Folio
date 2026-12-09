"""One transition table for the LangGraph runner, its fallback and durable resumption."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict

from .chunker import Chunk


NODES = {'scope':'_prepare','retrieve':'_retrieve','assess':'_assess','generate':'_generate',
         'verify':'_verify','general':'_general'}
LABELS = {'scope':'识别问题与产品','retrieve':'检索手册','assess':'核对证据','generate':'组织回答',
          'verify':'核验原文引用','general':'日常交流','publish':'保存答复'}
_current = ContextVar('folio_checkpoint', default=None)


def next_node(node, status):
    if status in ('cancelled','error'):
        return 'publish'
    if node == 'scope':
        return {'prepared':'retrieve','general_ready':'general','api_ready':'generate'}.get(status,'publish')
    if node == 'retrieve':
        return 'assess'
    if node == 'assess':
        return {'retry':'retrieve','ready':'generate','general_ready':'general'}.get(status,'publish')
    return 'verify' if node == 'generate' else 'publish'


def snapshot(state):
    data = {k:v for k,v in state.items() if k not in ('emit','cancel','started','history','resume_node','api_chat')}
    data['chunks'] = [asdict(c) for c in data['chunks']]
    data['retrieved'] = {**data['retrieved'],'chunks':[asdict(c) for c in data['retrieved'].get('chunks',[])]}
    return data


@contextmanager
def checkpointing(job, save):
    token = _current.set((job,save))
    try:
        yield
    finally:
        _current.reset(token)


def restore(state):
    context = _current.get()
    if context and context[0].get('checkpoint'):
        job = context[0]
        state.update(job['checkpoint'])
        state['chunks'] = [Chunk(**c) for c in state['chunks']]
        state['retrieved'] = {**state['retrieved'],'chunks':[Chunk(**c) for c in state['retrieved']['chunks']]}
        state['resume_node'] = job['node']
    return state


def invoke_node(agent,node,state):
    if state['cancel'].is_set():
        return {'status':'cancelled'}
    updates = getattr(agent,NODES[node])(state)
    merged = {**state,**updates}
    context = _current.get()
    if context and not state['cancel'].is_set() and merged['status'] not in ('cancelled','error'):
        context[1](next_node(node,merged['status']),snapshot(merged))
    return updates

