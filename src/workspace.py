"""Explicit cross-session memory, preferences and transactional approval decisions."""
import json
import time
import uuid

from .governance import authorize
from .runs import RunConflict


class Workspace:
    def __init__(self, store):
        self.store=store
        with store.connect() as db:
            db.executescript('''
            CREATE TABLE IF NOT EXISTS preferences (name TEXT PRIMARY KEY,value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS saved_evidence (
                id TEXT PRIMARY KEY,source TEXT NOT NULL,page INTEGER NOT NULL,excerpt TEXT NOT NULL,
                question TEXT NOT NULL,created REAL NOT NULL,UNIQUE(source,page,excerpt));
            CREATE TABLE IF NOT EXISTS approvals (
                id TEXT PRIMARY KEY,action TEXT NOT NULL,target TEXT NOT NULL,status TEXT NOT NULL,
                created REAL NOT NULL,expires REAL NOT NULL);
            CREATE UNIQUE INDEX IF NOT EXISTS pending_approval ON approvals(action,target) WHERE status='pending';
            CREATE TABLE IF NOT EXISTS audit (
                seq INTEGER PRIMARY KEY,ts REAL NOT NULL,principal TEXT NOT NULL,action TEXT NOT NULL,
                target TEXT NOT NULL,outcome TEXT NOT NULL);
            ''')

    @staticmethod
    def audit(db, role, action, target, outcome):
        db.execute('INSERT INTO audit(ts,principal,action,target,outcome) VALUES(?,?,?,?,?)',
                   (time.time(),role,action,target,outcome))

    def record(self,role,action,target,outcome):
        with self.store.connect() as db:
            self.audit(db,role,action,target,outcome)

    def preferences(self):
        with self.store.connect() as db:
            return dict(db.execute('SELECT name,value FROM preferences').fetchall())

    def set_model(self, value):
        authorize('operator','preferences.set')
        with self.store.connect() as db:
            db.execute("INSERT OR REPLACE INTO preferences VALUES('model_id',?)",(value,))
            self.audit(db,'operator','preferences.set',value,'saved')

    def saved(self):
        with self.store.connect() as db:
            return [dict(row) for row in db.execute('SELECT * FROM saved_evidence ORDER BY created DESC,rowid DESC')]

    def save(self, run_id, citation):
        authorize('operator','memory.save')
        with self.store.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            row=db.execute("""SELECT r.payload,m.result FROM runs r JOIN messages m ON r.assistant_id=m.id
                              WHERE r.id=? AND r.state='completed'""",(run_id,)).fetchone()
            sources=json.loads(row['result']).get('sources',[]) if row else []
            ref=next((s for s in sources if s['citation']==citation),None)
            if not ref:
                raise KeyError('找不到可收藏的原文')
            values=(ref['source'],ref['page_no'],ref['text'])
            existing=db.execute('SELECT id FROM saved_evidence WHERE source=? AND page=? AND excerpt=?',values).fetchone()
            if existing:
                return existing['id']
            saved_id=uuid.uuid4().hex
            db.execute('INSERT INTO saved_evidence VALUES(?,?,?,?,?,?)',
                       (saved_id,*values,json.loads(row['payload'])['question'],time.time()))
            self.audit(db,'operator','memory.save',saved_id,'saved')
            return saved_id

    def expire(self,db,now):
        rows=db.execute("SELECT id,target FROM approvals WHERE status='pending' AND expires<=?",(now,)).fetchall()
        for row in rows:
            db.execute("UPDATE approvals SET status='expired' WHERE id=?",(row['id'],))
            self.audit(db,'runtime','memory.forget',row['target'],'expired')

    def propose_forget(self,target):
        authorize('operator','memory.request_forget')
        with self.store.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            if not db.execute('SELECT 1 FROM saved_evidence WHERE id=?',(target,)).fetchone():
                raise KeyError('收藏不存在')
            now=time.time()
            self.expire(db,now)
            existing=db.execute("SELECT * FROM approvals WHERE target=? AND status='pending'",(target,)).fetchone()
            if existing:
                return dict(existing)
            aid=uuid.uuid4().hex
            db.execute("INSERT INTO approvals VALUES(?,'memory.forget',?,'pending',?,?)",(aid,target,now,now+600))
            self.audit(db,'operator','memory.forget',target,'requested')
            return dict(db.execute('SELECT * FROM approvals WHERE id=?',(aid,)).fetchone())

    def decide(self, aid, approve):
        desired='approved' if approve else 'rejected'
        with self.store.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            row=db.execute('SELECT * FROM approvals WHERE id=?',(aid,)).fetchone()
            if not row:
                raise KeyError('审批记录不存在')
            authorize('operator',row['action'])
            if row['status']==desired:
                return desired
            if row['status']!='pending':
                raise RunConflict('此审批已经结束')
            outcome='expired' if row['expires']<=time.time() else desired
            if outcome=='approved':
                db.execute('DELETE FROM saved_evidence WHERE id=?',(row['target'],))
            db.execute('UPDATE approvals SET status=? WHERE id=?',(outcome,aid))
            self.audit(db,'operator',row['action'],row['target'],outcome)
            return outcome

    def approvals(self):
        with self.store.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            self.expire(db,time.time())
            return [dict(r) for r in db.execute("""SELECT a.*,s.source,s.page FROM approvals a LEFT JOIN saved_evidence s ON s.id=a.target
                                                WHERE a.status='pending' ORDER BY a.created""")]

    def history(self):
        with self.store.connect() as db:
            return [dict(r) for r in db.execute('SELECT * FROM audit ORDER BY seq DESC LIMIT 100')]

