# -*- coding: utf-8 -*-
"""交互界面（Task 4：图文对话界面）。

默认使用 Gradio（课程推荐）：
    - Chatbot 显示会话
    - Textbox 输入问题
    - 显示答案、相关文字片段与来源（图片关联为 v2 升级）
同时提供命令行交互（run_cli.py），无浏览器也可快速体验。
"""
from __future__ import annotations

import logging
import os
from typing import List, Optional

from .agent import ProductDocAgent

logger = logging.getLogger(__name__)


def _sanitize_proxy_env() -> None:
    """修复代理环境下 gradio/httpx 的兼容问题。

    某些代理工具会把 NO_PROXY 写成含方括号 IPv6 的形式（如 "[::1]"），
    而 httpx 解析 NO_PROXY 时会抛 `InvalidURL: Invalid port: ':1]'`。
    这里把 "[::1]" 还原为 "::1"，避免 gradio 导入失败。
    """
    for key in ("NO_PROXY", "no_proxy"):
        val = os.environ.get(key)
        if val and "[::1]" in val:
            os.environ[key] = val.replace("[::1]", "::1")


def format_answer(result: dict) -> str:
    """把 Agent 结果格式化为界面文本。"""
    answer = result["answer"]
    if result["status"] == "generated" and result["sources"]:
        cites = "；".join(
            f"{s['source']} p{s['page_no']}" for s in result["sources"][:3]
        )
        answer += f"\n\n📖 参考来源：{cites}"
    return answer


def build_gradio(agent: ProductDocAgent, title: str = "产品文档问答 Agent"):
    """构建 Gradio 对话界面。"""
    _sanitize_proxy_env()
    try:
        import gradio as gr
    except ImportError as e:  # pragma: no cover
        raise ImportError("缺少依赖 gradio，请执行：pip install gradio") from e

    def respond(message: str, history: List[List[str]]):
        message = (message or "").strip()
        if not message:
            return history, ""
        result = agent.answer(message)
        reply = format_answer(result)
        history = history + [[message, reply]]
        return history, ""

    with gr.Blocks(title=title) as demo:
        gr.Markdown(f"# {title}")
        gr.Markdown("基于产品手册知识库（BM25 检索 + Agent 链路）。输入安装/连接/设置/使用/故障处理相关问题。")
        chatbot = gr.Chatbot(height=480)
        msg = gr.Textbox(label="请输入问题", placeholder="例如：怎样连接石头 APP？")
        send = gr.Button("发送")
        clear = gr.Button("清空")
        send.click(respond, [msg, chatbot], [chatbot, msg])
        msg.submit(respond, [msg, chatbot], [chatbot, msg])
        clear.click(lambda: ([], ""), None, [chatbot, msg])
    return demo


def run_cli(agent: ProductDocAgent):
    """命令行交互循环。"""
    print("=" * 60)
    print("产品文档问答 Agent（输入 quit / exit / 退出 结束）")
    print("=" * 60)
    while True:
        try:
            q = input("\n您的问题：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break
        if q.lower() in {"quit", "exit", "退出", "q"}:
            print("再见！")
            break
        if not q:
            continue
        result = agent.answer(q)
        print("\n" + format_answer(result))
