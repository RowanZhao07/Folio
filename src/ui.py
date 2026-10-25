# -*- coding: utf-8 -*-
"""交互界面（Task 4：图文对话界面）。

默认使用 Gradio，采用“深海 / 虎鲸”暗色主题（Ocean 主题 + 自定义渐变玻璃质感 CSS）。
界面要素：标题区、会话 Chatbot、问题输入、来源展示、状态栏（检索模式/命中数）。
同时提供命令行交互（run_cli.py），无浏览器也可快速体验。
"""
from __future__ import annotations

import logging
import os
from typing import List, Optional, Tuple

from .agent import ProductDocAgent
from .config import Config
from .loader import render_page_cached

logger = logging.getLogger(__name__)


def _sanitize_proxy_env() -> None:
    """修复代理环境下 gradio/httpx 的兼容问题（NO_PROXY 含 "[::1]"）。"""
    for key in ("NO_PROXY", "no_proxy"):
        val = os.environ.get(key)
        if val and "[::1]" in val:
            os.environ[key] = val.replace("[::1]", "::1")


# “深海 / 虎鲸”主题：深蓝 → 青色渐变 + 玻璃拟态
DEEP_SEA_CSS = """
:root {
    --sea-1: #061224;
    --sea-2: #0b2a4a;
    --sea-3: #11436b;
    --orca: #2ec7ff;
    --orca-2: #7dd8ff;
}
.gradio-container {
    background:
        radial-gradient(1200px 600px at 20% -10%, #143a5c 0%, transparent 55%),
        radial-gradient(900px 500px at 100% 0%, #0e3d5c 0%, transparent 50%),
        linear-gradient(160deg, #061224 0%, #0a2440 45%, #0b1e33 100%) !important;
    min-height: 100vh;
}
#title-block {
    text-align: center;
    padding: 26px 16px 6px;
}
#title-block h1 {
    font-size: 2.1rem;
    font-weight: 800;
    letter-spacing: 0.5px;
    background: linear-gradient(90deg, #7dd8ff 0%, #2ec7ff 45%, #8ff0ff 100%);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent !important;
    margin: 0 0 6px;
}
#title-block .sub {
    color: #9fd8f0;
    font-size: 0.95rem;
    letter-spacing: 0.3px;
}
#mode-badge {
    display: inline-block;
    margin-top: 8px;
    padding: 3px 12px;
    border-radius: 999px;
    font-size: 0.78rem;
    color: #bdf0ff;
    background: rgba(46, 199, 255, 0.14);
    border: 1px solid rgba(46, 199, 255, 0.35);
}
.gradio-container .message.user {
    background: rgba(46, 199, 255, 0.16) !important;
    border: 1px solid rgba(46, 199, 255, 0.28) !important;
}
.gradio-container .message.bot {
    background: rgba(255, 255, 255, 0.06) !important;
    border: 1px solid rgba(125, 216, 255, 0.18) !important;
}
footer { display: none !important; }
"""


def format_answer(result: dict) -> str:
    """把 Agent 结果格式化为界面文本（答案 + 来源 + 状态）。"""
    answer = result["answer"]
    mode = result.get("mode", "sparse")
    n = len(result.get("sources", []))
    meta = f"🔍 检索：{'混合(RRF)' if mode == 'hybrid' else 'BM25'} · 命中 {n} 条"
    if result["status"] == "generated" and result["sources"]:
        cites = "\n".join(
            f"- {s['source']}（第 {s['page_no']} 页）" for s in result["sources"][:3]
        )
        answer += f"\n\n📖 **参考来源**\n{cites}"
    return f"{answer}\n\n---\n{meta}"


def render_source_images(sources: List[dict], cfg: Config, max_images: int = 4) -> List[Tuple[str, str]]:
    """优先展示已关联的局部配图，无关联时明确展示手册原页。

    对应课程 Task 4：“根据问题展示对应文字与手册图片”；
    来源指纹、页码和区域由程序核验，不让模型生成路径或裁切坐标。
    """
    imgs: List[Tuple[str, str]] = []
    seen = set()
    for s in sources:
        if len(imgs) >= max_images:
            break
        figures = s.get('figures', [])
        if figures:
            from .figures import FigureIndex
            catalog = FigureIndex(cfg.data_dir, cfg.index_dir)
            for figure in figures:
                if len(imgs) >= max_images:
                    break
                if figure['id'] in seen:
                    continue
                seen.add(figure['id'])
                png = catalog.render(figure['id'], s['source'])
                if png is not None:
                    imgs.append((str(png), f"{figure['caption']} · PDF 第 {figure['page_no']} 页"))
            continue
        key = (s["source"], s["page_no"])
        if key in seen:
            continue
        seen.add(key)
        png = render_page_cached(s["source"], s["page_no"], cfg.data_dir, cfg.index_dir)
        if png is not None:
            imgs.append((str(png), f"手册原页 · {s['source']} · 第 {s['page_no']} 页"))
    return imgs


def chat_turn(agent: ProductDocAgent, message: str, history: List[dict]):
    """执行一轮对话：返回 (新历史 messages, 清空的输入, 相关图片列表)。"""
    message = (message or "").strip()
    if not message:
        return history, "", []
    result = agent.answer(message, history=history)
    reply = format_answer(result)
    images = render_source_images(result.get("sources", []), agent.cfg)
    history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": reply},
    ]
    return history, "", images


def build_gradio(agent: ProductDocAgent, title: str = "产品文档问答 Agent"):
    """构建“深海 / 虎鲸”主题的 Gradio 对话界面（含相关手册页面图 Gallery）。

    注意：Gradio 6.x 的 Chatbot 使用 messages 格式（[{role, content}]）；
    theme/css 需在 launch() 时传入（由 run_ui.py 负责）。
    """
    _sanitize_proxy_env()
    try:
        import gradio as gr
    except ImportError as e:  # pragma: no cover
        raise ImportError("缺少依赖 gradio，请执行：pip install gradio") from e

    def respond(message: str, history: List[dict]):
        return chat_turn(agent, message, history)

    with gr.Blocks(title=title) as demo:
        gr.HTML(
            '<div id="title-block">'
            f"<h1>🐋 {title}</h1>"
            '<div class="sub">基于产品手册知识库 · LangGraph Agent · BM25 + 稠密混合检索</div>'
            '<div id="mode-badge">答案 + 相关文字 + 手册原图（图文问答）</div>'
            "</div>"
        )
        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(height=520, show_label=False)
                with gr.Row():
                    msg = gr.Textbox(
                        label="", placeholder="输入安装 / 连接 / 设置 / 使用 / 故障处理相关问题…",
                        scale=8, show_label=False,
                    )
                    send = gr.Button("发送", variant="primary", scale=1)
                    clear = gr.Button("清空", scale=1)
            with gr.Column(scale=2):
                gallery = gr.Gallery(label="📄 相关手册页面", columns=1, height=520, object_fit="contain")
        send.click(respond, [msg, chatbot], [chatbot, msg, gallery])
        msg.submit(respond, [msg, chatbot], [chatbot, msg, gallery])
        clear.click(lambda: ([], "", []), None, [chatbot, msg, gallery])
    # 主题与 CSS 延后到 launch() 传入（Gradio 6.x 已从 Blocks 构造器移出）
    demo._ui_theme = gr.themes.Ocean()
    demo._ui_css = DEEP_SEA_CSS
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
