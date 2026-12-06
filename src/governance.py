"""Local principals, registered actions and the capability check used at dispatch."""
from contextlib import contextmanager
from contextvars import ContextVar
import time

from . import __version__ as VERSION

ACTIONS = {
    'manuals.list': ('列出手册','manual.read'),
    'manuals.search': ('检索手册原文','manual.read'),
    'manuals.read_pages': ('读取 PDF 原页','manual.read'),
    'manuals.figures': ('关联手册配图','manual.read'),
    'model.select': ('选择原文证据','model.infer'),
    'model.generate': ('本地生成','model.infer'),
    'model.verify': ('核对回答与手册事实','model.infer'),
    'api.read_pages': ('通过 API 阅读手册页','api.infer'),
    'api.chat': ('API 对话与工具调用','api.infer'),
    'model.rewrite': ('改写检索词','model.infer'),
    'memory.save': ('收藏引用','memory.write'),
    'memory.request_forget': ('申请移除收藏','memory.write'),
    'memory.forget': ('永久移除收藏','memory.approve'),
    'preferences.set': ('保存默认模型','preferences.write'),
    'session.delete': ('删除对话','session.manage')
}
GRANTS = {'agent':{'manual.read','model.infer'},'evidence':{'manual.read'},'mcp':{'manual.read'},
          'api_reader':{'manual.read','api.infer'},
          'operator':{'manual.read','session.manage','memory.write','memory.approve','preferences.write'}}
_context = ContextVar('folio_principal',default=('agent',None))


@contextmanager
def principal(role, audit=None):
    token=_context.set((role,audit))
    try:
        yield
    finally:
        _context.reset(token)


def authorize(role, action):
    if action not in ACTIONS or ACTIONS[action][1] not in GRANTS.get(role,set()):
        raise PermissionError('当前身份没有此操作权限')


@contextmanager
def tool_call(action):
    role,audit=_context.get()
    started=time.perf_counter()
    status='completed'
    try:
        authorize(role,action)
        yield
    except PermissionError:
        status='denied'
        raise
    except Exception:
        status='failed'
        raise
    finally:
        if audit:
            audit({'event':'tool','tool':action,'scope':ACTIONS.get(action,('',None))[1],'principal':role,
                   'status':status,'duration_ms':round((time.perf_counter()-started)*1000,1)})


def call(action, fn, *args, **kwargs):
    with tool_call(action):
        return fn(*args,**kwargs)


def stream(action, fn, *args, **kwargs):
    with tool_call(action):
        yield from fn(*args,**kwargs)

