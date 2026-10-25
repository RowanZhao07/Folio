"""Local HTTP application, streamed chat and lazy source-page rendering."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import queue
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .agent import ProductDocAgent
from .config import REPO_ROOT, Config, load_config
from .indexer import BM25Index
from .llm import build_llm
from .loader import render_page_cached
from .pipeline import auto_enable_dense, build_retriever
from .store import ConversationStore
from .maintenance import verify_index_sources,IndexRevisionError

logger = logging.getLogger(__name__)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    source_id: str | None = None
    mode: Literal['answer', 'evidence'] = 'answer'


class RenameRequest(BaseModel):
    title: str = Field(min_length=1, max_length=80)


class Runtime:
    def __init__(self, cfg, agent=None, store_path=None):
        self.cfg = cfg
        self.code_revision = hashlib.sha256(b''.join(str(p.relative_to(REPO_ROOT)).encode()+p.read_bytes()
            for p in sorted((REPO_ROOT/'src').glob('*.py')))).hexdigest()
        self.agent = agent
        self.store = ConversationStore(store_path or REPO_ROOT / 'runtime' / 'conversations.sqlite3')
        self.manuals = {}
        self.status = 'starting'
        self.error = ''
        self.active = {}
        self.lock = threading.Lock()
        self.started = time.perf_counter()
        self.startup_ms = None

    def initialize(self):
        try:
            if self.agent is None:
                verify_index_sources(self.cfg)
                index = BM25Index.load(self.cfg.index_dir / 'bm25_index.pkl')
                retriever = build_retriever(self.cfg, index)
                self.agent = ProductDocAgent(retriever, build_llm(self.cfg), self.cfg)
            import pymupdf
            counts = {}
            for ch in self.agent.retriever.index.chunks:
                counts[ch.source] = counts.get(ch.source, 0) + 1
            for path in sorted(self.cfg.data_dir.glob('*.pdf')):
                mid = hashlib.sha256(path.name.encode()).hexdigest()[:16]
                with pymupdf.open(path) as doc:
                    pages = len(doc)
                self.manuals[mid] = {'id': mid, 'name': path.name, 'title': path.stem.replace('_', ' '),
                                     'pages': pages, 'chunks': counts.get(path.name, 0), 'size': path.stat().st_size,
                                     'indexed': bool(counts.get(path.name))}
            from .tokenizer import tokenize
            tokenize('初始化检索')
            self.agent.using_langgraph
            self.status = 'warming'
            if self.agent.retriever.dense is not None:
                try:
                    self.agent.retriever.dense.embed(['连接产品'], is_query=True)
                except Exception as exc:
                    self.agent.retriever.dense_error = type(exc).__name__
            if hasattr(self.agent.llm, '_load'):
                try:
                    self.agent.llm._load()
                except Exception:
                    pass  # llm.state reports the failure, evidence retrieval remains available.
            self.status = 'ready'
            self.startup_ms = round((time.perf_counter()-self.started)*1000)
        except Exception as exc:
            logger.exception('启动失败')
            self.error = str(exc) if isinstance(exc,IndexRevisionError) else type(exc).__name__
            self.status = 'error'

    def health(self):
        llm = self.agent.llm if self.agent else None
        return {'product': 'Folio', 'version': '0.6.0', 'code_sha256':self.code_revision,'status': self.status, 'error': self.error,
                'manual_count': len(self.manuals), 'indexed_count': sum(m['indexed'] for m in self.manuals.values()),
                'chunk_count': sum(m['chunks'] for m in self.manuals.values()),
                'model': self.cfg.llm_model_path if self.cfg.llm_backend == 'transformers' else '手册原文模式',
                'model_state': getattr(llm, 'state', 'evidence' if llm else 'cold'),
                'device': getattr(llm, 'device', 'cpu'),
                'retrieval': 'hybrid' if self.agent and self.agent.retriever.dense and not self.agent.retriever.dense_error else 'sparse',
                'retrieval_warning': self.agent.retriever.dense_error if self.agent else '',
                'orchestrator': 'LangGraph' if self.agent and self.agent._langgraph_app else 'Python',
                'active_requests': len(self.active), 'startup_ms': self.startup_ms,
                'figure_count':sum(len(v) for v in self.agent.figure_index.by_page.values()) if self.agent else 0,
                'index_version':self.cfg.index_dir.name,
                'figure_catalog_state':(self.agent.figure_index.error or 'ready') if self.agent else 'starting'}

    def decorate(self, result):
        result = {k:v for k,v in result.items() if k != 'chunks'}
        by_name = {m['name']:mid for mid,m in self.manuals.items()}
        result['sources'] = [{**s, 'manual_id': by_name.get(s['source']),
                              'figures':[{**f,'manual_id':by_name.get(s['source']),
                                          'url':f"/api/manuals/{by_name.get(s['source'])}/figures/{f['id']}"}
                                         for f in s.get('figures',[])]} for s in result.get('sources', [])]
        return result


def create_app(cfg: Config | None = None, agent=None, store_path=None, warmup=True):
    cfg = cfg or auto_enable_dense(load_config())
    runtime = Runtime(cfg, agent, store_path)

    @asynccontextmanager
    async def lifespan(app):
        thread = threading.Thread(target=runtime.initialize, daemon=True)
        thread.start()
        if not warmup:
            await asyncio.to_thread(thread.join)
        yield
        with runtime.lock:
            for event in runtime.active.values():
                event.set()

    app = FastAPI(title='Folio', version='0.6.0', lifespan=lifespan)
    app.state.runtime = runtime

    @app.middleware('http')
    async def local_boundary(request, call_next):
        # Local single-user application: reject cross-origin writes and DNS-rebinding hosts.
        host = request.url.hostname or ''
        if host not in {'127.0.0.1', 'localhost', '::1', 'testserver'}:
            from fastapi.responses import JSONResponse
            return JSONResponse({'detail':'此服务仅供本机使用'}, status_code=403)
        origin = request.headers.get('origin')
        if request.method not in {'GET','HEAD','OPTIONS'} and origin and origin != str(request.base_url).rstrip('/'):
            from fastapi.responses import JSONResponse
            return JSONResponse({'detail':'不允许跨站请求'}, status_code=403)
        response = await call_next(request)
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['Referrer-Policy'] = 'same-origin'
        if request.url.path in {'/static/app.js', '/static/style.css'}:
            response.headers['Cache-Control'] = 'no-cache'
        return response

    @app.get('/api/health')
    def health():
        return runtime.health()

    @app.get('/api/manuals')
    def manuals():
        return list(runtime.manuals.values())

    def manual(mid):
        if mid not in runtime.manuals:
            raise HTTPException(404, '手册不存在')
        return runtime.manuals[mid]

    @app.get('/api/manuals/{mid}/pdf')
    def pdf(mid: str):
        m = manual(mid)
        return FileResponse(cfg.data_dir / m['name'], media_type='application/pdf')

    @app.get('/api/manuals/{mid}/pages/{page_no}')
    def page(mid: str, page_no: int):
        m = manual(mid)
        if page_no < 1 or page_no > m['pages']:
            raise HTTPException(404, '页码超出范围')
        path = render_page_cached(m['name'], page_no, cfg.data_dir, cfg.index_dir)
        if path is None:
            raise HTTPException(404, '无法读取该页')
        return FileResponse(path, media_type='image/png', headers={'Cache-Control':'private, max-age=3600'})

    @app.get('/api/manuals/{mid}/figures/{figure_id}')
    def figure(mid: str, figure_id: str):
        m = manual(mid)
        if runtime.agent is None:
            raise HTTPException(503, '知识库正在启动')
        path = runtime.agent.figure_index.render(figure_id, m['name'])
        if path is None:
            raise HTTPException(404, '配图不存在或手册已更新，请重新建立配图目录')
        return FileResponse(path, media_type='image/png', headers={'Cache-Control':'private, max-age=3600'})

    @app.get('/api/sessions')
    def sessions():
        return runtime.store.list()

    @app.post('/api/sessions', status_code=201)
    def create_session():
        return runtime.store.create()

    def session(sid):
        result = runtime.store.get(sid)
        if result is None:
            raise HTTPException(404, '对话不存在')
        return result

    @app.get('/api/sessions/{sid}')
    def get_session(sid: str):
        return session(sid)

    @app.patch('/api/sessions/{sid}')
    def rename(sid: str, body: RenameRequest):
        session(sid)
        title = body.title.strip()
        if not title:
            raise HTTPException(422, '名称不能为空')
        runtime.store.rename(sid, title)
        return {'ok':True}

    @app.delete('/api/sessions/{sid}')
    def delete(sid: str):
        with runtime.lock:
            if sid in runtime.active:
                raise HTTPException(409, '请先停止正在进行的回答')
            if not runtime.store.delete(sid):
                raise HTTPException(404, '对话不存在')
        return {'ok':True}

    @app.post('/api/sessions/{sid}/cancel')
    def cancel(sid: str):
        session(sid)
        with runtime.lock:
            event = runtime.active.get(sid)
            if event:
                event.set()
        return {'cancelled': event is not None}

    @app.post('/api/sessions/{sid}/chat')
    async def chat(sid: str, body: ChatRequest, request: Request):
        current = session(sid)
        if runtime.status not in {'warming','ready'}:
            raise HTTPException(503, '知识库正在启动，请稍后重试')
        question = body.question.strip()
        if not question:
            raise HTTPException(422, '问题不能为空')
        selected = [manual(body.source_id)['name']] if body.source_id else None
        stop = threading.Event()
        with runtime.lock:
            if sid in runtime.active:
                raise HTTPException(409, '当前对话已有回答正在生成')
            runtime.active[sid] = stop
        events = queue.Queue()
        runtime.store.append(sid, 'user', question)

        def emit(event):
            if event['event'] == 'sources':
                event = {**event, 'sources':runtime.decorate(event)['sources']}
            events.put(event)

        def run():
            try:
                history = [{'role':m['role'], 'content':m['content']} for m in current['messages']
                           if m['role']=='user' or (m.get('result') or {}).get('status')=='generated']
                result = runtime.agent.answer(question, history, sources=selected,
                    active_sources=current['active_sources'], dialogue_context=current.get('dialogue_context',{}), emit=emit, cancel=stop, response_mode=body.mode)
                result = runtime.decorate(result)
                mid = runtime.store.append(sid, 'assistant', result['answer'], result)
                events.put({'event':'done', 'message_id':mid, 'result':result})
            except Exception:
                logger.exception('回答失败')
                result = {'status':'error','answer':'本次回答失败，请重试。','sources':[],'warnings':[],'backend':'none','trace':[]}
                runtime.store.append(sid, 'assistant', result['answer'], result)
                events.put({'event':'error', 'message':result['answer']})
            finally:
                with runtime.lock:
                    runtime.active.pop(sid, None)
                events.put(None)

        threading.Thread(target=run, daemon=True).start()

        async def stream():
            completed = False
            try:
                yield 'data: '+json.dumps({'event':'start','session_id':sid})+'\n\n'
                while True:
                    if await request.is_disconnected():
                        stop.set()
                        break
                    try:
                        event = events.get_nowait()
                    except queue.Empty:
                        await asyncio.sleep(.03)
                        continue
                    if event is None:
                        completed = True
                        break
                    yield 'data: '+json.dumps(event, ensure_ascii=False)+'\n\n'
            finally:
                if not completed:
                    stop.set()
        return StreamingResponse(stream(), media_type='text/event-stream',
                                 headers={'Cache-Control':'no-cache','X-Accel-Buffering':'no'})

    static = REPO_ROOT / 'web'
    if static.exists():
        app.mount('/static', StaticFiles(directory=static), name='static')

    @app.get('/')
    def home():
        html = (static / 'index.html').read_text(encoding='utf-8')
        for name in ('app.js', 'style.css'):
            revision = hashlib.sha256((static / name).read_bytes()).hexdigest()[:16]
            html = html.replace(f'/static/{name}"', f'/static/{name}?v={revision}"')
        return HTMLResponse(html, headers={'Cache-Control':'no-store'})

    return app
