"""Durable local chat turns. The run, its events and its messages share a database."""
import json
import time
import uuid

from .store import ConversationStore


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


class RunConflict(ValueError):
    pass


class RunStore(ConversationStore):
    def __init__(self, path):
        super().__init__(path)
        with self.connect() as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY, sid TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    request_key TEXT NOT NULL, payload TEXT NOT NULL, revision TEXT NOT NULL,
                    state TEXT NOT NULL, node TEXT NOT NULL, attempt INTEGER NOT NULL,
                    checkpoint TEXT, user_id TEXT NOT NULL, assistant_id TEXT, cancel INTEGER NOT NULL DEFAULT 0,
                    created REAL NOT NULL, updated REAL NOT NULL, UNIQUE(sid,request_key));
                CREATE UNIQUE INDEX IF NOT EXISTS one_active_turn ON runs(sid) WHERE state IN ('queued','running');
                CREATE INDEX IF NOT EXISTS run_queue ON runs(state,created);
                CREATE TABLE IF NOT EXISTS run_events (
                    seq INTEGER PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
                    attempt INTEGER NOT NULL, ts REAL NOT NULL, body TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS run_stream ON run_events(run_id,seq);
            ''')
            if 'recoveries' not in {r['name'] for r in db.execute('PRAGMA table_info(runs)')}:
                db.execute('ALTER TABLE runs ADD COLUMN recoveries INTEGER NOT NULL DEFAULT 0')

    def get(self, sid):
        with self.connect() as db:
            db.execute('BEGIN')
            session = self.get_in(db,sid)
            if session:
                active = db.execute("SELECT id FROM runs WHERE sid=? AND state IN ('queued','running')",(sid,)).fetchone()
                session['active_run'] = active['id'] if active else None
            return session

    @staticmethod
    def log(db, run_id, attempt, event):
        db.execute('INSERT INTO run_events(run_id,attempt,ts,body) VALUES(?,?,?,?)',
                   (run_id, attempt, time.time(), encode(event)))

    @staticmethod
    def queue_size(db):
        count = db.execute("SELECT count(*) FROM runs WHERE state IN ('queued','running')").fetchone()[0]
        if count >= 32:
            raise RunConflict('本机任务队列已满，请稍后重试')
        return count

    def submit(self, sid, key, payload, revision, waiting=None):
        body = encode(payload)
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            existing = db.execute('SELECT id,payload FROM runs WHERE sid=? AND request_key=?',(sid,key)).fetchone()
            if existing:
                if json.loads(existing['payload']) != payload:
                    raise RunConflict('同一请求标识已用于不同问题')
                return existing['id'], False
            if not db.execute('SELECT 1 FROM sessions WHERE id=?',(sid,)).fetchone():
                raise KeyError(sid)
            if db.execute("SELECT 1 FROM runs WHERE sid=? AND state IN ('queued','running')",(sid,)).fetchone():
                raise RunConflict('当前对话已有回答正在生成')
            count = self.queue_size(db)
            run_id = uuid.uuid4().hex
            now = time.time()
            mid = self.append_in(db,sid,'user',payload['question'])
            db.execute("""INSERT INTO runs(id,sid,request_key,payload,revision,state,node,attempt,user_id,created,updated)
                          VALUES(?,?,?,?,?,'queued','scope',1,?,?,?)""",(run_id,sid,key,body,revision,mid,now,now))
            self.log(db,run_id,1,{'event':'start','session_id':sid,'run_id':run_id})
            if count and waiting:
                self.log(db,run_id,1,waiting())
            return run_id, True

    def get_run(self, run_id):
        with self.connect() as db:
            row = db.execute('SELECT * FROM runs WHERE id=?',(run_id,)).fetchone()
            if row is None:
                raise KeyError(run_id)
            job = dict(row)
            job['payload'] = json.loads(job['payload'])
            job['checkpoint'] = json.loads(job['checkpoint']) if job['checkpoint'] else None
            return job

    def pending(self):
        with self.connect() as db:
            return [dict(r) for r in db.execute("SELECT id,sid,cancel FROM runs WHERE state IN ('queued','running') ORDER BY created,rowid")]

    def recover(self, revision):
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            for job in db.execute("SELECT * FROM runs WHERE state IN ('running','queued')").fetchall():
                changed = revision != job['revision']
                if job['state']=='queued' and not changed:
                    continue
                if job['recoveries'] >= 3 and not changed:
                    result={'run_id':job['id'],'answer':'此步骤连续中断，可从工作台手动重试。',
                            'status':'error','sources':[],'trace':[],'model_used':False,'backend':'none',
                            'model_id':json.loads(job['payload'])['model_id'],
                            'failure':{'node':job['node'],'type':'recovery_limit'}}
                    self.finish_in(db,job,result)
                    continue
                attempt = job['attempt']+1
                node = 'scope' if changed else job['node']
                db.execute("""UPDATE runs SET state='queued',revision=?,attempt=?,node=?,updated=?,recoveries=recoveries+1,
                              checkpoint=CASE WHEN ? THEN NULL ELSE checkpoint END WHERE id=?""",
                           (revision,attempt,node,time.time(),changed,job['id']))
                self.log(db,job['id'],attempt,{'event':'start','run_id':job['id'],'session_id':job['sid']})
                self.log(db,job['id'],attempt,{'event':'stage','stage':'recovery','label':
                         '工作流版本已更新，重新核对手册' if changed else '从已保存的步骤继续',
                         'details':node,'status':'completed'})

    def claim(self):
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute("SELECT id FROM runs WHERE state='queued' ORDER BY updated,created,rowid LIMIT 1").fetchone()
            if row:
                db.execute("UPDATE runs SET state='running',updated=? WHERE id=?",(time.time(),row['id']))
                return row['id']

    def record(self, job, event):
        with self.connect() as db:
            self.log(db,job['id'],job['attempt'],event)

    def checkpoint(self, job, node, snapshot):
        with self.connect() as db:
            db.execute('UPDATE runs SET node=?,checkpoint=?,updated=?,recoveries=0 WHERE id=? AND attempt=?',
                       (node,encode(snapshot),time.time(),job['id'],job['attempt']))
            self.log(db,job['id'],job['attempt'],{'event':'checkpoint','next':node})

    def finish(self, job, result):
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            self.finish_in(db,job,result)

    def finish_in(self, db, job, result):
        current = db.execute('SELECT state,cancel,assistant_id FROM runs WHERE id=?',(job['id'],)).fetchone()
        if not current or current['state'] not in ('running','queued'):
            return
        if current['cancel']:
            result.update(status='cancelled',answer='已停止本次回答。',sources=[],backend='none',model_used=False)
        result['run_id'] = job['id']
        status = result['status']
        state = {'error':'failed','cancelled':'cancelled'}.get(status,'completed')
        mid = self.append_in(db,job['sid'],'assistant',result['answer'],result)
        db.execute("""UPDATE runs SET state=?,assistant_id=?,updated=?,checkpoint=CASE WHEN ?='completed' THEN NULL ELSE checkpoint END
                      WHERE id=?""",(state,mid,time.time(),state,job['id']))
        event = {'event':'error','message':result['answer'],'result':result} if state=='failed' else {'event':'done','result':result}
        self.log(db,job['id'],job['attempt'],dict(event,message_id=mid))

    def cancel_run(self, sid):
        with self.connect() as db:
            return db.execute("UPDATE runs SET cancel=1 WHERE sid=? AND state IN ('queued','running')",(sid,)).rowcount>0

    def retry(self, run_id, revision):
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            job = db.execute('SELECT * FROM runs WHERE id=?',(run_id,)).fetchone()
            if not job:
                raise KeyError(run_id)
            if job['state'] not in ('failed','cancelled'):
                raise RunConflict('只有失败或已停止的任务可以重试')
            self.queue_size(db)
            last = db.execute('SELECT id FROM messages WHERE session_id=? ORDER BY created DESC,rowid DESC LIMIT 1',(job['sid'],)).fetchone()
            if not last or last['id'] != job['assistant_id']:
                raise RunConflict('这段对话已有后续消息，请在新一轮重新提问')
            attempt = job['attempt']+1
            db.execute('DELETE FROM messages WHERE id=?',(job['assistant_id'],))
            db.execute("""UPDATE runs SET state='queued',recoveries=0,attempt=?,assistant_id=NULL,cancel=0,updated=?,
                          node=CASE WHEN revision=? THEN node ELSE 'scope' END,
                          checkpoint=CASE WHEN revision=? THEN checkpoint ELSE NULL END,revision=? WHERE id=?""",
                       (attempt,time.time(),revision,revision,revision,run_id))
            self.log(db,run_id,attempt,{'event':'start','run_id':run_id,'session_id':job['sid']})
            self.log(db,run_id,attempt,{'event':'stage','stage':'recovery','label':'用户已重新启动任务','status':'completed'})
            return job['sid']

    def events(self, run_id, after=0, attempt=None, limit=128):
        with self.connect() as db:
            return [{'seq':r['seq'],'attempt':r['attempt'],'ts':r['ts'],**json.loads(r['body'])}
                    for r in db.execute('SELECT * FROM run_events WHERE run_id=? AND seq>? AND (? IS NULL OR attempt=?) ORDER BY seq LIMIT ?',
                                        (run_id,after,attempt,attempt,limit))]

    def timeline(self, run_id, *, stages_only=False):
        types = ('stage',) if stages_only else ('stage','checkpoint','start','tool')
        placeholders = ','.join('?' for _ in types)
        with self.connect() as db:
            rows = db.execute(f"""SELECT seq,attempt,ts,body FROM run_events WHERE run_id=?
                                  AND json_extract(body,'$.event') IN ({placeholders}) ORDER BY seq""",(run_id,*types))
            return [{'seq':r['seq'],'ts':r['ts'],'attempt':r['attempt'],**json.loads(r['body'])} for r in rows]

    def recent(self):
        with self.connect() as db:
            rows=db.execute("""SELECT r.id,r.sid,r.state,r.attempt,r.node,r.created,r.updated,r.revision,
                               json_extract(r.payload,'$.question') AS question,json_extract(r.payload,'$.model_id') AS model_id,
                               COALESCE(json_extract(m.result,'$.model_label'),json_extract(r.payload,'$.model_label')) AS model_label,
                               json_extract(m.result,'$.status') AS outcome,json_extract(m.result,'$.metrics') AS metrics
                               FROM runs r LEFT JOIN messages m ON m.id=r.assistant_id ORDER BY r.created DESC,r.rowid DESC LIMIT 100""")
            result=[]
            for row in rows:
                item=dict(row)
                item['metrics']=json.loads(item['metrics'] or '{}')
                result.append(item)
            return result

