"""Small SQLite store: conversations survive browser refresh and server restart."""
import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path


class ConversationStore:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript('''
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY, title TEXT NOT NULL,
                    created REAL NOT NULL, updated REAL NOT NULL,
                    active_sources TEXT NOT NULL DEFAULT '[]');
                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    role TEXT NOT NULL, content TEXT NOT NULL, result TEXT, created REAL NOT NULL);
                CREATE INDEX IF NOT EXISTS messages_session ON messages(session_id, created);
            ''')
            columns={row['name'] for row in db.execute('PRAGMA table_info(sessions)')}
            if 'dialogue_context' not in columns:
                db.execute("ALTER TABLE sessions ADD COLUMN dialogue_context TEXT NOT NULL DEFAULT '{}'")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA foreign_keys=ON')
        try:
            with db:
                yield db
        finally:
            db.close()

    def create(self):
        sid = uuid.uuid4().hex
        now = time.time()
        with self.connect() as db:
            db.execute('INSERT INTO sessions (id,title,created,updated,active_sources) VALUES (?, ?, ?, ?, ?)', (sid, '新对话', now, now, '[]'))
        return self.get(sid)

    def list(self):
        with self.connect() as db:
            return [dict(r) for r in db.execute('SELECT id,title,created,updated FROM sessions ORDER BY updated DESC LIMIT 100')]

    def get(self, sid):
        with self.connect() as db:
            db.execute('BEGIN')
            return self.get_in(db, sid)

    @staticmethod
    def get_in(db, sid):
        row = db.execute('SELECT * FROM sessions WHERE id=?', (sid,)).fetchone()
        if row is None:
            return None
        result = dict(row)
        result['active_sources'] = json.loads(result['active_sources'])
        result['dialogue_context'] = json.loads(result['dialogue_context'])
        result['messages'] = []
        for row in db.execute('SELECT * FROM messages WHERE session_id=? ORDER BY created,rowid', (sid,)):
            msg = dict(row)
            msg['result'] = json.loads(msg['result']) if msg['result'] else None
            result['messages'].append(msg)
        return result

    def append(self, sid, role, content, result=None):
        with self.connect() as db:
            return self.append_in(db, sid, role, content, result)

    @staticmethod
    def append_in(db, sid, role, content, result=None):
        now = time.time()
        mid = uuid.uuid4().hex
        db.execute('INSERT INTO messages VALUES (?,?,?,?,?,?)',
                   (mid, sid, role, content, json.dumps(result, ensure_ascii=False) if result else None, now))
        db.execute('UPDATE sessions SET updated=? WHERE id=?', (now, sid))
        if role == 'user':
            db.execute("UPDATE sessions SET title=? WHERE id=? AND title='新对话'", (content[:32], sid))
        if result and result.get('status') in ('generated','clarification'):
            db.execute('UPDATE sessions SET active_sources=? WHERE id=?',
                       (json.dumps(result.get('active_sources', []), ensure_ascii=False), sid))
            db.execute('UPDATE sessions SET dialogue_context=? WHERE id=?',
                       (json.dumps(result.get('dialogue_context', {}),ensure_ascii=False),sid))
        elif result and result.get('status')=='no_answer' and result.get('active_sources'):
            # Lack of an answer does not erase an explicitly identified product.
            # A rejected question is not a new topic to inherit on follow-up.
            db.execute('UPDATE sessions SET active_sources=? WHERE id=?',
                       (json.dumps(result['active_sources'],ensure_ascii=False),sid))
            if result.get('product_changed'):
                db.execute("UPDATE sessions SET dialogue_context='{}' WHERE id=?",(sid,))
        return mid

    def delete(self, sid):
        with self.connect() as db:
            return db.execute('DELETE FROM sessions WHERE id=?', (sid,)).rowcount > 0

    def rename(self, sid, title):
        with self.connect() as db:
            return db.execute('UPDATE sessions SET title=? WHERE id=?', (title, sid)).rowcount > 0
