"""Local HTTP application, streamed chat and lazy source-page rendering."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import uuid
from collections import deque
from dataclasses import asdict
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, SecretStr

from .agent import ProductDocAgent
from .tokenizer import clean_prose, preview_text
from .api_reader import ApiConnection, ReaderError, TRIAL_SOURCE, TRIAL_PAGE, environment_connection, resolve_key
from .config import REPO_ROOT, Config, load_config
from .indexer import BM25Index
from .llm import build_llm
from .loader import render_page_cached
from .pipeline import auto_enable_dense, build_retriever
from .runs import RunStore, RunConflict
from .run_worker import RunWorker
from . import workflow
from .workspace import Workspace
from .governance import ACTIONS, VERSION, authorize
from .mcp_gateway import register_mcp
from .maintenance import verify_index_sources,IndexRevisionError
from .model_catalog import model_catalog, local_model_ready

logger = logging.getLogger(__name__)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    source_id: str | None = None
    mode: Literal['answer', 'evidence'] = 'answer'
    model_id: str | None = Field(default=None, max_length=80)
    request_id: str | None = Field(default=None,min_length=1,max_length=100)


class ModelPreference(BaseModel):
    model_id: str = Field(min_length=1,max_length=80)


class ApiSettings(BaseModel):
    enabled: bool
    base_url: str = Field(max_length=1000)
    model: str = Field(max_length=160)
    images: bool = False
    key: SecretStr | None = None
    use_environment_key: bool = False


class Decision(BaseModel):
    approve: bool


class RenameRequest(BaseModel):
    title: str = Field(min_length=1, max_length=80)


class Runtime:
    def __init__(self, cfg, agent=None, store_path=None, *, allow_api=True):
        self.cfg = cfg
        self.code_revision = hashlib.sha256(b''.join(str(p.relative_to(REPO_ROOT)).encode()+p.read_bytes()
            for p in sorted((REPO_ROOT/'src').glob('*.py')))).hexdigest()
        self.agent = agent
        self.store = RunStore(store_path or REPO_ROOT / 'runtime' / 'conversations.sqlite3')
        self.workspace = Workspace(self.store)
        self.api_connection = ApiConnection(self.store, allowed=allow_api)
        self.manuals = {}
        self.status = 'starting'
        self.error = ''
        self.active = {}
        self.lock = threading.Lock()
        # Serialize model residency and requests; each conversation keeps its own state.
        self.answer_lock = threading.Lock()
        self.models = model_catalog(cfg)
        self.active_model_id = 'default'
        self._loading_llm = None
        self.warmup = {}
        assets = [cfg.index_dir / 'manifest.json', cfg.index_dir / 'figures' / 'catalog.json']
        index_revision = '|'.join(hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else 'empty'
                                  for p in assets)
        settings = json.dumps(asdict(cfg), default=str, sort_keys=True)
        self.workflow_revision = hashlib.sha256((self.code_revision+index_revision+settings).encode()).hexdigest()
        self.worker = RunWorker(self)
        self.started = time.perf_counter()
        self.startup_ms = None

    def initialize(self):
        try:
            with ThreadPoolExecutor(max_workers=3, thread_name_prefix='folio-warm') as pool:
                self._initialize_models(pool)
            self.startup_ms = round((time.perf_counter() - self.started) * 1000)
            self.status = 'ready'
        except Exception as exc:
            logger.exception('启动失败')
            self.error = str(exc) if isinstance(exc, IndexRevisionError) else type(exc).__name__
            self.status = 'error'

    def _initialize_models(self, pool):
        if self.agent is None:
            preferred = self.workspace.preferences().get('model_id', 'default')
            spec = self.models.get(preferred)
            if preferred != 'default' and spec and local_model_ready(spec.path):
                self.active_model_id = preferred
                llm = build_llm(replace(self.cfg, llm_model_path=spec.path, llm_backend=spec.backend))
            else:
                llm = build_llm(self.cfg)
        else:
            llm = self.agent.llm

        def timed(operation, *args):
            start = time.perf_counter()
            operation(*args)
            return round((time.perf_counter() - start) * 1000)

        began = time.perf_counter()
        self._loading_llm = llm
        warm_generation = getattr(llm, 'warmup', None) or getattr(llm, '_load', None)
        generation = pool.submit(timed, warm_generation) if warm_generation else None
        if self.agent is None:
            verify_index_sources(self.cfg)
            index = BM25Index.load(self.cfg.index_dir / 'bm25_index.pkl')
            retriever = build_retriever(self.cfg, index)
        else:
            retriever = self.agent.retriever
        dense = retriever.dense
        embedding = pool.submit(timed, dense.embed, ['连接产品'], True) if dense is not None else None
        if self.agent is None:
            self.agent = ProductDocAgent(retriever, llm, self.cfg)
        self._loading_llm = None
        router = getattr(self.agent, 'intent_router', None)
        classifier = pool.submit(timed, router._classifier) if router and dense is not None else None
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
        if generation:
            try:
                self.warmup['llm_ms'] = generation.result()
            except Exception:
                logger.exception('生成模型加载失败，保留原文检索')
        if embedding:
            try:
                self.warmup['dense_ms'] = embedding.result()
            except Exception as exc:
                retriever.dense_error = type(exc).__name__
                logger.exception('嵌入模型加载失败，保留关键词检索')
        if classifier:
            self.warmup['classifier_ms'] = classifier.result()
        self.warmup['total_ms'] = round((time.perf_counter() - began) * 1000)
        logger.info('本地模型预热结束：%s', self.warmup)

    def health(self):
        llm = self.agent.llm if self.agent else self._loading_llm
        return {'product': 'Folio', 'version': VERSION, 'code_sha256':self.code_revision,'status': self.status, 'error': self.error,
                'manual_count': len(self.manuals), 'indexed_count': sum(m['indexed'] for m in self.manuals.values()),
                'chunk_count': sum(m['chunks'] for m in self.manuals.values()),
                'model': self.models[self.active_model_id].label,
                'model_id': self.active_model_id,
                'model_state': getattr(llm, 'state', 'evidence' if llm else 'cold'),
                'device': getattr(llm, 'device', 'cpu'),
                'retrieval': 'hybrid' if self.status == 'ready' and self.agent and self.agent.retriever.dense and not self.agent.retriever.dense_error else 'sparse',
                'retrieval_warning': self.agent.retriever.dense_error if self.agent else '',
                'orchestrator': 'LangGraph' if self.agent and self.agent._langgraph_app else 'Python',
                'active_requests': len(self.active), 'startup_ms': self.startup_ms, 'warmup': self.warmup,
                'figure_count':sum(len(v) for v in self.agent.figure_index.by_page.values()) if self.agent else 0,
                'index_version':self.cfg.index_dir.name,
                'figure_catalog_state':(self.agent.figure_index.error or 'ready') if self.agent else 'starting'}

    def model_options(self):
        options = []
        for spec in self.models.values():
            # An injected/test backend or already loaded model is also usable.
            loaded = spec.id == self.active_model_id and self.agent is not None and getattr(self.agent.llm, 'state', 'ready') == 'ready'
            available = spec.backend == 'rule' or loaded or local_model_ready(spec.path)
            options.append({'id': spec.id, 'label': spec.label, 'parameters': spec.parameters,
                            'available': available, 'reason': '' if available else '本地权重尚未准备',
                            'backend': spec.backend})
        selected = self.workspace.preferences().get('model_id', 'default')
        return {'models': options, 'selected_id': selected if any(m['id'] == selected for m in options) else 'default',
                'active_id': self.active_model_id, 'api_allowed': False}

    def select_model(self, model_id):
        """Caller holds answer_lock; old weights are released before loading new ones."""
        if self.active_model_id == model_id:
            return
        previous = self.agent.llm
        if hasattr(previous, 'unload'):
            previous.unload()
        spec = self.models[model_id]
        model_cfg = replace(self.cfg, llm_model_path=spec.path, llm_backend=spec.backend)
        self.agent.llm = build_llm(model_cfg)
        if getattr(self.agent, 'intent_router', None) is not None:
            self.agent.intent_router.llm = self.agent.llm
        self.active_model_id = model_id

    def decorate(self, result):
        result = {k:v for k,v in result.items() if k != 'chunks'}
        by_name = {m['name']:mid for mid,m in self.manuals.items()}
        result['sources'] = [{**s, 'manual_id': by_name.get(s['source']),
                              'figures':[{**f,'manual_id':by_name.get(s['source']),
                                          'url':f"/api/manuals/{by_name.get(s['source'])}/figures/{f['id']}"}
                                         for f in s.get('figures',[])]} for s in result.get('sources', [])]
        result['trace'] = [self.decorate_trace(item) for item in result.get('trace', [])]
        return result

    def decorate_trace(self, item):
        by_name = {m['name']: mid for mid, m in self.manuals.items()}
        return {**item, 'files': [{**f, 'manual_id': by_name.get(f.get('source'))}
                                 for f in item.get('files', [])]}


def create_app(cfg: Config | None = None, agent=None, store_path=None, warmup=True, *, allow_api=True):
    cfg = cfg or auto_enable_dense(load_config())
    runtime = Runtime(cfg, agent, store_path, allow_api=allow_api)

    @asynccontextmanager
    async def lifespan(app):
        thread = threading.Thread(target=runtime.initialize, daemon=True)
        runtime.worker.start()
        thread.start()
        if not warmup:
            await asyncio.to_thread(thread.join)
        try:
            yield
        finally:
            await asyncio.to_thread(runtime.worker.close)

    app = FastAPI(title='Folio', version=VERSION, lifespan=lifespan)
    app.state.runtime = runtime
    launches = deque(maxlen=32)

    @app.middleware('http')
    async def local_boundary(request, call_next):
        # Local single-user application: reject cross-origin writes and DNS-rebinding hosts.
        host = request.url.hostname or ''
        if host not in {'127.0.0.1', 'localhost', '::1', 'testserver'}:
            from fastapi.responses import JSONResponse
            return JSONResponse({'detail':'此服务仅供本机使用'}, status_code=403)
        peer = request.client.host if request.client else ''
        if peer not in {'127.0.0.1','::1','testclient'} or (request.headers.get('authorization') and request.url.path!='/mcp'):
            from fastapi.responses import JSONResponse
            return JSONResponse({'detail':'当前调用方不能访问此接口'},status_code=403)
        origin = request.headers.get('origin')
        if (request.url.path=='/mcp' or request.method not in {'GET','HEAD','OPTIONS'}) and origin and origin != str(request.base_url).rstrip('/'):
            from fastapi.responses import JSONResponse
            return JSONResponse({'detail':'不允许跨站请求'}, status_code=403)
        response = await call_next(request)
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['Referrer-Policy'] = 'same-origin'
        if request.url.path.startswith('/static/') and request.url.path.endswith(('.js', '.css')):
            response.headers['Cache-Control'] = 'no-cache'
        return response

    register_mcp(app,runtime)

    @app.get('/api/health')
    def health(launch: str = ''):
        result = runtime.health()
        if launch:
            result['page_opened'] = launch in launches
        return result

    @app.get('/api/models')
    def models():
        return runtime.model_options()

    def trial_manual():
        return next((m for m in runtime.manuals.values() if m['name'] == TRIAL_SOURCE and m['pages'] >= TRIAL_PAGE), None)

    @app.get('/api/settings/connection')
    def api_settings():
        sample = trial_manual() if runtime.api_connection.allowed else None
        return {**runtime.api_connection.settings(), 'environment':environment_connection() if runtime.api_connection.allowed else None,
                'trial':{'manual_id':sample['id'], 'page':TRIAL_PAGE} if sample else None}

    @app.post('/api/settings/connection/trial')
    async def trial_api(body: ApiSettings, request: Request):
        authorize('api_reader', 'api.read_pages')
        if not runtime.api_connection.allowed:
            raise HTTPException(403, '当前服务以只查手册模式启动。')
        if not trial_manual():
            raise HTTPException(404, '试读手册尚未就绪。')
        cancel = threading.Event()
        try:
            key = resolve_key(body.base_url, body.key, body.use_environment_key)
            task = asyncio.create_task(asyncio.to_thread(runtime.api_connection.trial, cfg.data_dir,
                body.base_url, body.model, body.images, key, cancel))
            while not task.done():
                if await request.is_disconnected():
                    cancel.set()
                await asyncio.wait([task], timeout=.25)
            return task.result()
        except ReaderError as exc:
            raise HTTPException(422, str(exc)) from None
        except ValueError:
            raise HTTPException(422, '接口地址无效。') from None
        finally:
            cancel.set()

    @app.put('/api/settings/connection')
    def configure_api(body: ApiSettings):
        authorize('operator', 'preferences.set')
        try:
            return runtime.api_connection.save(body.enabled, body.base_url, body.model, body.images,
                                               resolve_key(body.base_url, body.key, body.use_environment_key))
        except ReaderError as exc:
            raise HTTPException(422, str(exc)) from None
        except ValueError:
            raise HTTPException(422, '接口地址无效。') from None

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
        # Reflow legacy extracts on read only. Stored transcripts and user
        # messages remain exact records of the original interaction.
        record = session(sid)
        for message in record['messages']:
            result = message.get('result') or {}
            if message['role'] != 'assistant' or not result.get('sources') or result.get('backend') == 'api':
                continue
            message['content'] = clean_prose(message['content'])
            if result.get('answer'):
                result['answer'] = clean_prose(result['answer'])
            for source in result['sources']:
                if source.get('text'):
                    source['text'] = preview_text(source['text'])
        return record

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
        authorize('operator','session.delete')
        with runtime.lock:
            if sid in runtime.active:
                raise HTTPException(409, '请先停止正在进行的回答')
            with runtime.store.connect() as db:
                if not db.execute('DELETE FROM sessions WHERE id=?',(sid,)).rowcount:
                    raise HTTPException(404, '对话不存在')
                runtime.workspace.audit(db,'operator','session.delete',sid,'deleted')
        return {'ok':True}

    @app.post('/api/sessions/{sid}/cancel')
    def cancel(sid: str):
        session(sid)
        return {'cancelled':runtime.worker.cancel(sid)}

    def submit(sid,body):
        session(sid)
        if runtime.status not in {'warming','ready'}:
            raise HTTPException(503, '知识库正在启动，请稍后重试')
        question = body.question.strip()
        if not question:
            raise HTTPException(422, '问题不能为空')
        selected = [manual(body.source_id)['name']] if body.source_id else None
        model_id = body.model_id or runtime.workspace.preferences().get('model_id','default')
        connection = runtime.api_connection.settings() if model_id == 'api' else None
        if connection and (body.mode == 'evidence' or (not body.model_id and not connection['enabled'])):
            model_id = 'default'
            connection = None
        if connection and not connection['enabled']:
            raise HTTPException(422, '请先启用 API 配置。')
        if not connection and model_id not in runtime.models:
            raise HTTPException(422, '未知模型，请从模型菜单选择')
        if not connection and body.mode != 'evidence' and not next(m['available'] for m in runtime.model_options()['models'] if m['id'] == model_id):
            raise HTTPException(422, '该模型的本地权重尚未准备，请选择已就绪的模型')
        payload={'question':question,'sources':selected,'mode':body.mode,'model_id':model_id}
        if connection:
            payload.update(api_revision=connection['revision'], model_label=connection['model'])
        try:
            return runtime.worker.submit(sid,body.request_id or uuid.uuid4().hex,payload)
        except RunConflict as exc:
            raise HTTPException(409,str(exc)) from exc
        except KeyError:
            raise HTTPException(404,'对话不存在') from None

    def find_run(rid):
        try:
            return runtime.store.get_run(rid)
        except KeyError:
            raise HTTPException(404,'任务不存在') from None

    def subscribe(rid, after, request):
        job=find_run(rid)
        async def stream():
            cursor=after
            while True:
                if await request.is_disconnected():
                    return
                events=await asyncio.to_thread(runtime.store.events,rid,cursor,job['attempt'])
                for event in events:
                    cursor=event['seq']
                    yield f'id: {cursor}\ndata: '+json.dumps(event,ensure_ascii=False)+'\n\n'
                    if event['event'] in ('done','error'):
                        return
                if not events:
                    fresh=await asyncio.to_thread(find_run,rid)
                    if fresh['attempt']!=job['attempt'] or fresh['state'] not in ('queued','running'):
                        if not await asyncio.to_thread(runtime.store.events,rid,cursor,job['attempt']):
                            return
                    await asyncio.sleep(.08)
        return StreamingResponse(stream(),media_type='text/event-stream',headers={'Cache-Control':'no-cache','X-Accel-Buffering':'no'})

    @app.post('/api/sessions/{sid}/chat')
    def chat(sid:str,body:ChatRequest,request:Request):
        return subscribe(submit(sid,body),0,request)

    @app.post('/api/sessions/{sid}/runs',status_code=202)
    def submit_run(sid:str,body:ChatRequest):
        return {'id':submit(sid,body)}

    @app.get('/api/runs')
    def runs():
        return runtime.store.recent()

    @app.get('/api/runs/{rid}')
    def run_detail(rid:str):
        job=find_run(rid)
        with runtime.store.connect() as db:
            message=db.execute('SELECT result FROM messages WHERE id=?',(job['assistant_id'],)).fetchone()
        result=json.loads(message['result']) if message else {}
        return {k:job[k] for k in ('id','sid','state','attempt','node','payload','revision','created','updated')} | {
            'question':job['payload']['question'],'model_id':job['payload']['model_id'],
            'model_label':result.get('model_label') or job['payload'].get('model_label'),
            'outcome':result.get('status'),'metrics':result.get('metrics',{}),
            'events':runtime.store.timeline(rid),
            'last_message':job['assistant_id'],'failure':result.get('failure'),
            'sources':[{k:s.get(k) for k in ('source','page_no','manual_id','citation')} for s in result.get('sources',[])]}

    @app.get('/api/runs/{rid}/events')
    def run_events(rid:str, request:Request, after:int=0):
        try:
            cursor=max(after,int(request.headers.get('last-event-id','0')),0)
        except ValueError:
            raise HTTPException(422,'事件位置必须为整数') from None
        return subscribe(rid,cursor,request)

    @app.post('/api/runs/{rid}/retry',status_code=202)
    def retry_run(rid:str):
        find_run(rid)
        try:
            runtime.worker.retry(rid)
        except RunConflict as exc:
            raise HTTPException(409,str(exc)) from exc
        return {'id':rid}

    @app.get('/api/platform')
    def platform():
        return {'agent':{'id':'folio','version':VERSION,'workflow':runtime.workflow_revision,
                        'nodes':workflow.LABELS,'max_retrieval_attempts':2},
                'models':runtime.model_options()['models'],'mcp_enabled':runtime.mcp_enabled,
                'tools':[{'id':name,'label':label,'scope':scope} for name,(label,scope) in ACTIONS.items()]}

    @app.get('/api/preferences')
    def preferences():
        return runtime.workspace.preferences()

    @app.put('/api/preferences/model')
    def set_model(body:ModelPreference):
        if not any(m['id']==body.model_id and m['available'] for m in runtime.model_options()['models']):
            raise HTTPException(422,'请选择可用模型')
        runtime.workspace.set_model(body.model_id)
        return preferences()

    @app.get('/api/memory')
    def memory():
        ids={m['name']:m['id'] for m in runtime.manuals.values()}
        return [{**m,'manual_id':ids.get(m['source'])} for m in runtime.workspace.saved()]

    @app.post('/api/runs/{rid}/memory/{citation}',status_code=201)
    def save_memory(rid:str,citation:int):
        try:
            return {'id':runtime.workspace.save(rid,citation)}
        except KeyError:
            raise HTTPException(404,'找不到可收藏的原文') from None

    @app.post('/api/memory/{mid}/removal',status_code=202)
    def request_removal(mid:str):
        try:
            return runtime.workspace.propose_forget(mid)
        except KeyError:
            raise HTTPException(404,'收藏不存在') from None

    @app.get('/api/approvals')
    def approvals():
        return runtime.workspace.approvals()

    @app.post('/api/approvals/{aid}')
    def decide(aid:str,body:Decision):
        try:
            return {'status':runtime.workspace.decide(aid,body.approve)}
        except KeyError:
            raise HTTPException(404,'审批不存在') from None
        except RunConflict as exc:
            raise HTTPException(409,str(exc)) from exc

    @app.get('/api/audit')
    def audit():
        return runtime.workspace.history()

    static = REPO_ROOT / 'web'
    if static.exists():
        app.mount('/static', StaticFiles(directory=static), name='static')

    @app.get('/')
    def home(launch: str = ''):
        html = (static / 'index.html').read_text(encoding='utf-8')
        for name in ('app.js', 'picker.js', 'connection.js', 'style.css', 'effects.js', 'effects.css', 'theme.css', 'operations.js', 'operations.css'):
            if not (static / name).is_file():
                continue
            revision = hashlib.sha256((static / name).read_bytes()).hexdigest()[:16]
            html = html.replace(f'/static/{name}"', f'/static/{name}?v={revision}"')
        if launch and len(launch) <= 32:
            launches.append(launch)
        return HTMLResponse(html, headers={'Cache-Control':'no-store'})

    return app
