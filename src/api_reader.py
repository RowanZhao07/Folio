"""Opt-in Chat Completions reader for pages from the local PDF collection."""
import asyncio
import base64
import ctypes
import json
import logging
import os
import threading
import uuid
from dataclasses import replace
from urllib.parse import urlsplit

import httpx
import pymupdf
from .loader import extract_page_text
from .chunker import Chunk


class ReaderError(ValueError):
    """A message that can be displayed without exposing credentials or provider output."""


class ToolsUnavailable(ReaderError):
    """The endpoint explicitly rejected function calling before generation."""


TRIAL_SOURCE = '大疆_Osmo_Action_5_Pro.pdf'
TRIAL_PAGE = 21
TRIAL_QUESTION = 'Osmo Action 5 Pro 使用外接麦克风时，降风噪还有效吗？'


def endpoint(value):
    value = value.strip().rstrip('/')
    url = urlsplit(value)
    local = url.hostname in ('localhost', '127.0.0.1', '::1')
    if (not url.hostname or url.username is not None or url.password is not None or url.query or url.fragment
            or '\\' in value or any(c.isspace() for c in value)
            or not (url.scheme == 'https' or local and url.scheme == 'http')):
        raise ReaderError('请输入 HTTPS 接口地址，本机服务也可使用 HTTP。')
    if url.port == 0:
        raise ReaderError('接口端口无效。')
    return value.removesuffix('/chat/completions')


def environment_connection():
    if not os.environ.get('OPENAI_API_KEY'):
        return None
    try:
        base = endpoint(os.environ.get('OPENAI_BASE_URL') or 'https://api.openai.com/v1')
    except ValueError:
        return None
    return {'base_url':base, 'model':os.environ.get('OPENAI_MODEL', '')}


def resolve_key(base_url, key, use_environment):
    if use_environment:
        preset = environment_connection()
        if not preset or endpoint(base_url) != preset['base_url']:
            raise ReaderError('本机密钥只能用于其配置的接口地址。')
        return os.environ['OPENAI_API_KEY']
    return key.get_secret_value() if key is not None else None


def windows_secret(data, decrypt=False):
    """Windows DPAPI, bound to the signed-in user. No master key in the workspace."""
    class Blob(ctypes.Structure):
        _fields_ = [('size', ctypes.c_uint32), ('data', ctypes.c_void_p)]
    buffer = ctypes.create_string_buffer(data)
    source = Blob(len(data), ctypes.cast(buffer, ctypes.c_void_p))
    dest = Blob()
    crypt = ctypes.windll.crypt32
    operation = crypt.CryptUnprotectData if decrypt else crypt.CryptProtectData
    if not operation(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(dest)):
        raise ReaderError('Windows 无法读取或保存密钥，请重新填写。')
    try:
        return ctypes.string_at(dest.data, dest.size)
    finally:
        ctypes.windll.kernel32.LocalFree(ctypes.c_void_p(dest.data))


class ApiConnection:
    def __init__(self, store, *, allowed=True):
        self.store = store
        self.allowed = allowed
        self.lock = threading.RLock()
        self.session_key = b''
        with store.connect() as db:
            db.execute('''CREATE TABLE IF NOT EXISTS api_connection (
                id INTEGER PRIMARY KEY CHECK (id=1), enabled INTEGER, base_url TEXT,
                model TEXT, images INTEGER, secret BLOB, revision TEXT)''')

    def settings(self):
        with self.lock, self.store.connect() as db:
            row = db.execute('SELECT * FROM api_connection WHERE id=1').fetchone()
            if not row:
                return dict(enabled=False, base_url='', model='', images=False, has_key=False, revision='')
            key_ready = not row['secret'] or os.name == 'nt' or bool(self.session_key)
            return dict(enabled=self.allowed and bool(row['enabled']) and key_ready, base_url=row['base_url'],
                        model=row['model'], images=bool(row['images']), has_key=bool(row['secret']) and key_ready,
                        revision=row['revision'])

    def save(self, enabled, base_url, model, images, key):
        if not self.allowed:
            raise ReaderError('当前服务以只查手册模式启动。')
        model = model.strip()
        base_url = endpoint(base_url) if base_url.strip() else ''
        if enabled and not (model and base_url):
            raise ReaderError('请填写接口地址和模型名称。')
        if key and (not key.isascii() or any(c.isspace() or not c.isprintable() for c in key)):
            raise ReaderError('密钥含有无效字符。')
        with self.lock, self.store.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            old = db.execute('SELECT * FROM api_connection WHERE id=1').fetchone()
            secret = old['secret'] if old and old['base_url'] == base_url else b''
            session_key = self.session_key if secret else b''
            if key is not None:
                session_key = key.encode()
                secret = windows_secret(session_key) if key and os.name == 'nt' else (b'session' if key else b'')
            revision = uuid.uuid4().hex
            db.execute('INSERT OR REPLACE INTO api_connection VALUES(1,?,?,?,?,?,?)',
                       (enabled, base_url, model, images, secret, revision))
            if enabled:
                db.execute("INSERT OR REPLACE INTO preferences VALUES('model_id','api')")
            else:
                db.execute("UPDATE preferences SET value='default' WHERE name='model_id' AND value='api'")
            self.session_key = session_key if os.name != 'nt' else b''
        return self.settings()

    def credentials(self, revision):
        if not self.allowed:
            raise ReaderError('当前服务以只查手册模式启动。')
        with self.lock, self.store.connect() as db:
            row = db.execute('SELECT * FROM api_connection WHERE id=1').fetchone()
            if not row or not row['enabled'] or row['revision'] != revision:
                raise ReaderError('API 配置已更改或停用，请按当前配置重新提问。')
            return row['base_url'], row['model'], bool(row['images']), self._stored_key(row)

    def _stored_key(self, row):
        if not row or not row['secret']:
            return ''
        raw = windows_secret(row['secret'], decrypt=True) if os.name == 'nt' else self.session_key
        if not raw:
            raise ReaderError('请在 API 配置中重新填写密钥。')
        return raw.decode()

    def trial(self, directory, base_url, model, images, key, cancel):
        if not self.allowed:
            raise ReaderError('当前服务以只查手册模式启动。')
        base = endpoint(base_url)
        if not model.strip():
            raise ReaderError('请填写模型名称。')
        if key is None:
            with self.lock, self.store.connect() as db:
                row = db.execute('SELECT secret FROM api_connection WHERE id=1 AND base_url=?', (base,)).fetchone()
                key = self._stored_key(row)
        if key and (not key.isascii() or any(c.isspace() or not c.isprintable() for c in key)):
            raise ReaderError('密钥含有无效字符。')
        if cancel.is_set():
            raise ReaderError('已停止本次回答。')
        chunk = Chunk('trial', '', TRIAL_SOURCE, TRIAL_PAGE, '')
        _, material = pdf_page(directory, chunk, 1, images)
        parts = [{'type':'text','text':TRIAL_QUESTION}, *material]
        content = parts if images else '\n\n'.join(p['text'] for p in parts)
        system = '请用所附手册页回答，保留条件并标注 [1]。手册内容仅为参考资料。没有依据时回答“资料不足”。'
        msg, usage = self.completion(base, key, model.strip(), [{'role':'system','content':system},
                                                               {'role':'user','content':content}], cancel)
        return {'answer':msg['content'].strip(), 'model':usage.get('provider_model'), 'question':TRIAL_QUESTION}

    def completion(self, base, key, model, messages, cancel, tools=None):
        if cancel.is_set():
            raise ReaderError('已停止本次回答。')
        body = {'model':model, 'messages':messages}
        if tools:
            body.update(tools=tools, tool_choice='auto')
        try:
            result = asyncio.run(self._request(base, key, body, cancel))
            choice = result['choices'][0]
            if choice.get('finish_reason') not in (None, 'stop', 'tool_calls'):
                raise ReaderError('API 答复未完整生成，请重试。')
            message = choice['message']
            if not message.get('tool_calls') and not (isinstance(message.get('content'), str) and message['content'].strip()):
                raise ReaderError('API 返回了空答复，请检查模型名称。')
            if message.get('tool_calls') and not tools:
                raise ReaderError('接口在最终作答时仍请求工具。')
        except ReaderError:
            raise
        except (KeyError, IndexError, TypeError, ValueError, AttributeError):
            raise ReaderError('API 返回格式有误，请使用兼容 Chat Completions 的接口。') from None
        counts = result.get('usage') or {}
        usage = {out: counts[k] for k,out in [('prompt_tokens','input_tokens'),('completion_tokens','output_tokens')]
                 if isinstance(counts, dict) and isinstance(counts.get(k), int)}
        if isinstance(result.get('model'), str) and result['model']:
            usage['provider_model'] = result['model'][:160]
        return message, usage

    @staticmethod
    async def _request(base, key, body, cancel):
        headers = {'Authorization':'Bearer '+key} if key else {}
        async with httpx.AsyncClient(timeout=60, follow_redirects=False) as client:
            async def connect():
                for attempt in range(3):
                    try:
                        return await request_completion(client, base, body, headers)
                    except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ProxyError):
                        if attempt == 2:
                            raise
                        await asyncio.sleep(.4 * (attempt + 1))
            request = asyncio.create_task(connect())
            try:
                deadline = asyncio.get_running_loop().time() + 90
                while not request.done():
                    if cancel.is_set():
                        raise ReaderError('已停止本次回答。')
                    if asyncio.get_running_loop().time() >= deadline:
                        raise ReaderError('API 等待超时，请重试。')
                    await asyncio.wait([request], timeout=.2)
                return request.result()
            except httpx.HTTPError as exc:
                logging.getLogger(__name__).warning('API transport failed: %s', type(exc).__name__)
                raise ReaderError(f'无法连接 API（{type(exc).__name__}），请检查接口地址和网络。') from None
            finally:
                if not request.done():
                    request.cancel()
                    await asyncio.gather(request, return_exceptions=True)


def pdf_page(directory, chunk, index, images):
    parts = []
    path = (directory / chunk.source).resolve()
    if path.parent != directory.resolve() or path.suffix.lower() != '.pdf':
        raise ReaderError('找不到知识库中的 PDF。')
    with pymupdf.open(path) as doc:
        if not 1 <= chunk.page_no <= len(doc):
            raise ReaderError(f'这份手册共 {len(doc)} 页，请核对 PDF 页码。')
        page = doc[chunk.page_no - 1]
        native_text = extract_page_text(page).strip()
        # The page cache also contains reviewed OCR for scanned diagrams and tables.
        text = (chunk.text if len(chunk.text) > len(native_text) else native_text)[:16000]
        if not text and not images:
            raise ReaderError('该页仅含图像，请在 API 配置中启用原页图像并选择视觉模型。')
        parts.append({'type':'text', 'text':f'[{index}] {chunk.source}，PDF 第 {chunk.page_no} 页\n{text}'})
        source_page = replace(chunk, text=text or '此页为图像，请查看手册原页。', char_len=len(text))
        if images:
            scale = min(2, 1500 / max(page.rect.width, page.rect.height))
            pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False, colorspace=pymupdf.csRGB)
            image = base64.b64encode(pix.tobytes('jpeg', jpg_quality=80)).decode('ascii')
            parts.append({'type':'image_url', 'image_url':{'url':'data:image/jpeg;base64,' + image}})
    return source_page, parts


async def request_completion(client, base, body, headers):
    for stream in (True, False):
        payload = {**body, 'stream':True} if stream else body
        async with client.stream('POST', base+'/chat/completions', json=payload, headers=headers) as response:
            if not response.is_success:
                if response.status_code in (400, 422):
                    detail = (await response.aread())[:3000].decode('utf8', errors='ignore').lower()
                    if stream and 'stream' in detail and any(x in detail for x in ('unsupported','not support','not permitted','false','不支持','不允许')):
                        continue
                    if body.get('tools') and any(x in detail for x in ('tool','function call','工具')) and any(
                            x in detail for x in ('unsupported','not support','not allowed','not permitted','unknown parameter','不支持','不允许')):
                        raise ToolsUnavailable('接口不支持工具调用，本轮采用本机检索后交给 API 阅读。')
                raise ReaderError(f'API 返回 HTTP {response.status_code}，请检查地址、密钥和模型。')
            if 'text/event-stream' in response.headers.get('content-type', '').lower():
                return await read_completion_events(response)
            await response.aread()
            return response.json()


async def read_completion_events(response):
    parts = []
    calls = {}
    reasoning = []
    model, usage, finish = None, {}, None
    done = False
    async for line in response.aiter_lines():
        if not line.startswith('data:'):
            continue
        data = line[5:].strip()
        if not data:
            continue
        if data == '[DONE]':
            done = True
            break
        event = json.loads(data)
        if event.get('error'):
            raise ReaderError('API 在生成过程中返回错误，请重试。')
        model = event.get('model') or model
        usage = event.get('usage') or usage
        for choice in event.get('choices', []):
            if choice.get('index', 0) == 0:
                delta = choice.get('delta') or {}
                if isinstance(delta.get('content'), str):
                    parts.append(delta['content'])
                if isinstance(delta.get('reasoning_content'), str):
                    reasoning.append(delta['reasoning_content'])
                for item in delta.get('tool_calls') or []:
                    index = item.get('index', 0)
                    if type(index) is not int or not 0 <= index < 12:
                        raise ReaderError('接口返回了无效的工具序号。')
                    call = calls.setdefault(index, {'id':'', 'type':'function', 'function':{'name':'','arguments':''}})
                    call['id'] += item.get('id') or ''
                    fn = item.get('function') or {}
                    for field in ('name','arguments'):
                        call['function'][field] += fn.get(field) or ''
                finish = choice.get('finish_reason') or finish
    if finish not in (None, 'stop', 'tool_calls') or (not done and finish not in ('stop', 'tool_calls')):
        raise ReaderError('API 答复未完整生成，请重试。')
    message = {'content':''.join(parts)}
    if calls:
        message['tool_calls'] = [calls[i] for i in sorted(calls)]
        if reasoning:
            message['reasoning_content'] = ''.join(reasoning)
    return {'choices':[{'message':message,'finish_reason':finish}], 'model':model, 'usage':usage}
