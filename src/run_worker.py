"""Single local model worker; closing an HTTP subscription does not own the job."""
import logging
from functools import partial
import sqlite3
import threading
import time

from .governance import principal
from .api_agent import answer_with_api
from .workflow import checkpointing


logger = logging.getLogger(__name__)


class RunWorker:
    def __init__(self, runtime):
        self.rt = runtime
        self.store = runtime.store
        self.wake = threading.Event()
        self.closing = threading.Event()
        self.thread = None
        self.lease = None

    def start(self):
        # A separate SQLite file reserves the worker even during model loading.
        # The OS releases this lock after an unclean exit.
        self.lease = sqlite3.connect(str(self.store.path)+'.worker',timeout=0,check_same_thread=False)
        try:
            self.lease.execute('BEGIN EXCLUSIVE')
        except sqlite3.OperationalError:
            self.lease.close()
            raise RuntimeError('此工作区已有 Folio 运行进程') from None
        self.store.recover(self.rt.workflow_revision)
        with self.rt.lock:
            for row in self.store.pending():
                event = threading.Event()
                if row['cancel']:
                    event.set()
                self.rt.active[row['sid']] = event
        self.thread = threading.Thread(target=self.serve, name='folio-worker',daemon=True)
        self.thread.start()

    def close(self):
        with self.rt.lock:
            self.closing.set()
            for stop in self.rt.active.values():
                stop.set()
        self.wake.set()
        self.thread.join()
        self.lease.close()

    def submit(self, sid, key, payload):
        def waiting():
            return {'event':'stage',**self.rt.decorate_trace({'stage':'model','label':'等待当前任务释放本地模型',
                    'tool':'LocalModelRuntime','status':'waiting','elapsed_ms':0})}
        with self.rt.lock:
            run_id, fresh = self.store.submit(sid,key,payload,self.rt.workflow_revision,waiting)
            if fresh:
                self.rt.active[sid] = threading.Event()
        self.wake.set()
        return run_id

    def cancel(self, sid):
        with self.rt.lock:
            if not self.store.cancel_run(sid):
                return False
            self.rt.active[sid].set()
            # A queued cancellation must not wait for a different user's inference.
            for pending in self.store.pending():
                if pending['sid'] == sid:
                    job = self.store.get_run(pending['id'])
                    if job['state']=='queued':
                        self.store.finish(job,self.blank_result(job,'cancelled'))
                        self.rt.active.pop(sid,None)
                    break
        self.wake.set()
        return True

    def retry(self, run_id):
        with self.rt.lock:
            sid=self.store.retry(run_id,self.rt.workflow_revision)
            self.rt.active[sid]=threading.Event()
        self.wake.set()

    def serve(self):
        try:
            # SQLite checkpoints and closes the WAL when its last connection
            # closes. Keep one idle reader open across the small event commits.
            # Finishing the SELECT releases the read snapshot so WAL can recycle.
            with self.store.connect() as workspace:
                workspace.execute('SELECT id FROM runs LIMIT 1').fetchall()
                self.run_queue()
        except Exception as exc:
            logger.exception('任务队列暂停，检查点已保留')
            self.rt.error = '任务队列暂停：'+type(exc).__name__
            self.rt.status = 'error'

    def run_queue(self):
        while not self.closing.is_set():
            self.wake.clear()
            with self.rt.lock:
                run_id=self.store.claim() if self.rt.status=='ready' else None
            if not run_id:
                self.wake.wait(.25)
                continue
            job=self.store.get_run(run_id)
            try:
                with self.rt.answer_lock:
                    result=self.execute(job)
            except Exception as exc:
                logger.exception('任务执行失败 %s',run_id)
                result=self.blank_result(job,'error')
                result['failure']={'node':self.store.get_run(run_id)['node'],'type':type(exc).__name__}
            with self.rt.lock:
                if self.closing.is_set():
                    return  # Retain the last complete checkpoint for the next boot.
                for delay in (.1,.3,1,None):
                    try:
                        self.store.finish(job,result)
                        break
                    except sqlite3.OperationalError:
                        if delay is None:
                            raise
                        if self.closing.wait(delay):
                            return
                self.rt.active.pop(job['sid'],None)

    def blank_result(self, job, status):
        model_id=job['payload']['model_id']
        return {'status':status,'answer':'本次回答失败，请重试。' if status=='error' else '已停止本次回答。',
                'sources':[],'trace':self.stages(job),'backend':'none','model_used':False,'warnings':[],
                'model_id':model_id,'model_label':job['payload'].get('model_label') or self.rt.models[model_id].label}

    def stages(self, job):
        return [{k:v for k,v in event.items() if k not in ('event','seq','ts')}
                for event in self.store.timeline(job['id'],stages_only=True)]

    def execute(self, job):
        rt=self.rt
        args=job['payload']
        stop=rt.active[job['sid']]
        if stop.is_set():
            return self.blank_result(job,'cancelled')
        model_id = args['model_id']
        is_api = model_id == 'api' and args['mode'] == 'answer'
        label = args['model_label'] if is_api else rt.models[model_id].label
        offset=max(0, round((time.time()-job['created'])*1000))
        def emit(event):
            if event['event']=='stage':
                event={**rt.decorate_trace(event),'elapsed_ms':event.get('elapsed_ms',0)+offset}
            elif event['event']=='sources':
                event={**event,'sources':rt.decorate(event)['sources']}
            self.store.record(job,event)
        if is_api:
            emit({'event':'stage','stage':'model','label':'使用 API 模型 '+label,'tool':'API',
                  'status':'running','model_id':model_id,'model_label':label})
        elif args['mode']=='answer':
            emit({'event':'stage','stage':'model','label':'使用本地模型：'+label,'tool':'LocalModelRuntime',
                  'status':'running','model_id':model_id,'model_label':label})
            rt.select_model(model_id)
        current=self.store.get(job['sid'])
        history=[]
        prior=[]
        for message in current['messages']:
            if message['id']==job['user_id']:
                break
            prior.append(message)
        for i,message in enumerate(prior):
            meta=message.get('result') or {}
            if message['role']=='user' and i+1<len(prior):
                meta=prior[i+1].get('result') or {}
            if is_api and meta.get('api_revision') != args['api_revision']:
                continue
            if message['role']=='user' or meta.get('status')=='generated' or (is_api and meta.get('status') in ('clarification','no_answer')):
                history.append({'role':message['role'],'content':message['content'],'route':meta.get('route','manual')})
        role = 'api_reader' if is_api else 'evidence' if args['mode']=='evidence' else 'agent'
        reader = {'api_chat': partial(answer_with_api, rt.api_connection, args['api_revision'], rt.manuals)} if is_api else {}
        with principal(role,emit), checkpointing(job,lambda node,data:self.store.checkpoint(job,node,data)):
            result=rt.agent.answer(args['question'],history,sources=args['sources'],active_sources=current['active_sources'],
                   dialogue_context=current.get('dialogue_context',{}),emit=emit,cancel=stop,
                   response_mode='api' if is_api else args['mode'], **reader)
        result=rt.decorate(result)
        if is_api:
            result['api_revision'] = args['api_revision']
        result.update(trace=self.stages(job), model_id=model_id,model_label=label,model_used=result.get('backend') in ('local_model','api'))
        if result['status']=='error':
            result['failure']={'node':self.store.get_run(job['id'])['node'],'type':'workflow_error'}
        result['metrics']={**result.get('metrics',{}),'runtime_wait_ms':offset,'request_total_ms':round((time.time()-job['created'])*1000)}
        return result

