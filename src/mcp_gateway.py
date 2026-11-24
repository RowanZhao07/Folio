"""Opt-in, read-only MCP Streamable HTTP endpoint for the local manual collection."""
import hmac
import json
import os
import threading
import time
from collections import deque

from fastapi import HTTPException, Request, Response
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .governance import ACTIONS, VERSION, call, principal


class ListArgs(BaseModel):
    model_config=ConfigDict(extra='forbid')


class SearchArgs(ListArgs):
    query: str=Field(min_length=1,max_length=500)
    manual_id: str | None=Field(default=None,max_length=64)
    limit: int=Field(default=3,ge=1,le=5)


TOOLS={'manuals.list':ListArgs,'manuals.search':SearchArgs}
PROTOCOL='2025-11-25'


def register_mcp(app, rt):
    secret=os.environ.get('FOLIO_MCP_TOKEN','')
    rt.mcp_enabled=bool(secret)
    calls=deque()
    guard=threading.Lock()

    def execute(name,args):
        if name=='manuals.list':
            return [{'id':m['id'],'title':m['title'],'pages':m['pages']} for m in rt.manuals.values()]
        if not args.query.strip():
            raise ValueError('检索词不能为空')
        if args.manual_id and args.manual_id not in rt.manuals:
            raise ValueError('手册不存在')
        if not rt.answer_lock.acquire(blocking=False):
            raise ValueError('本地模型正在处理任务，请稍后再查')
        try:
            scope=[rt.manuals[args.manual_id]['name']] if args.manual_id else None
            result=rt.agent.retriever.retrieve(args.query,sources=scope)
            return [{'source':c.source,'page':c.page_no,'text':c.text[:900]} for c in result['chunks'][:args.limit]]
        finally:
            rt.answer_lock.release()

    @app.post('/mcp')
    async def mcp(request:Request):
        if not secret:
            raise HTTPException(404,'MCP 接口未启用')
        if not hmac.compare_digest(request.headers.get('authorization','').encode(),('Bearer '+secret).encode()):
            raise HTTPException(401,'需要只读 MCP 凭据',headers={'WWW-Authenticate':'Bearer'})
        def rpc_error(code,message,rid=None):
            return JSONResponse({'jsonrpc':'2.0','id':rid,'error':{'code':code,'message':message}})
        if request.headers.get('mcp-protocol-version',PROTOCOL)!=PROTOCOL:
            raise HTTPException(400,'不支持该 MCP 协议版本')
        raw=bytearray()
        async for part in request.stream():
            if len(raw)+len(part)>16384:
                raise HTTPException(413,'MCP 请求过大')
            raw.extend(part)
        try:
            body=json.loads(raw)
        except (ValueError,UnicodeError):
            return rpc_error(-32700,'Invalid JSON')
        if not isinstance(body,dict) or body.get('jsonrpc')!='2.0' or not isinstance(body.get('method'),str):
            return rpc_error(-32600,'Invalid request')
        rid=body.get('id')
        if 'id' in body and (type(rid) not in (str,int)):
            return rpc_error(-32600,'Invalid request id')
        method=body['method']
        if 'id' not in body:
            return Response(status_code=202) if method.startswith('notifications/') else rpc_error(-32600,'Missing request id')
        params=body.get('params',{})
        if not isinstance(params,dict):
            return rpc_error(-32602,'Invalid parameters',rid)
        if method=='initialize':
            result={'protocolVersion':PROTOCOL,'capabilities':{'tools':{'listChanged':False}},
                    'serverInfo':{'name':'folio-manuals','version':VERSION}}
        elif method=='ping':
            result={}
        elif method=='tools/list':
            result={'tools':[{'name':name,'description':ACTIONS[name][0],'inputSchema':model.model_json_schema(),
                     'annotations':{'readOnlyHint':True,'openWorldHint':False}} for name,model in TOOLS.items()]}
        elif method=='tools/call':
            name=params.get('name')
            if not isinstance(name,str) or name not in TOOLS:
                rt.workspace.record('mcp','tools.call','','denied')
                return rpc_error(-32602,'Unknown tool',rid)
            try:
                args=TOOLS[name].model_validate(params.get('arguments',{}),strict=True)
            except ValidationError:
                return rpc_error(-32602,'Invalid tool arguments',rid)
            with guard:
                now=time.monotonic()
                while calls and now-calls[0]>=60:
                    calls.popleft()
                if len(calls)>=30:
                    raise HTTPException(429,'手册工具请求过于频繁',headers={'Retry-After':'60'})
                calls.append(now)
            if rt.status!='ready':
                raise HTTPException(503,'知识库正在启动')
            def audit(event):
                rt.workspace.record('mcp',name,'',event['status'])
            try:
                with principal('mcp',audit):
                    value=await run_in_threadpool(call,name,execute,name,args)
                result={'content':[{'type':'text','text':json.dumps(value,ensure_ascii=False)}],'isError':False}
            except ValueError as exc:
                result={'content':[{'type':'text','text':str(exc)}],'isError':True}
            except Exception:
                result={'content':[{'type':'text','text':'本机手册检索失败'}],'isError':True}
        else:
            return rpc_error(-32601,'Method not found',rid)
        return {'jsonrpc':'2.0','id':rid,'result':result}

