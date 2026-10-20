# -*- coding: utf-8 -*-
"""Agent 链路（Task 2：完整问答 Agent 链路）。

编排方式与 LangGraph 的 StateGraph 语义一一对应（状态 + 节点 + 条件边）：

    graph:
        START
          │
          ▼
      ┌─────────┐
      │ retrieve │   ← 节点：调用检索工具，把手册检索封装为可调用工具
      └────┬────┘
           │ (条件边 route：top_score 是否超过阈值)
      ┌────▼─────────┐     否
      │ is_relevant? ├──────────────► no_answer（兜底：明确提示“未找到资料”）
      └────┬─────────┘
           │ 是
           ▼
      ┌─────────┐
      │ generate │   ← 节点：把问题 + 检索片段组织成答案（LLM 生成）
      └────┬────┘
           ▼
         END

课程要求：
    - “将手册检索封装为可调用的工具或节点，返回相关文字及图片信息”
    - “对于没有相关资料、工具执行失败等情况，程序应返回明确提示”
    - “报告中说明状态和流程设计，以及模型与程序各自承担的工作”

v2 升级：把同样的节点函数注册进 `langgraph.graph.StateGraph` 即可无缝迁移
（node=retrieve/generate，conditional edge=route），本实现的语义完全一致。
"""
from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from .config import Config
from .llm import BaseLLM, build_prompt
from .retriever import Retriever

logger = logging.getLogger(__name__)


@dataclass
class AgentState:
    """Agent 状态：保存问题、中间结果、检索片段与最终回答（LangGraph 的 state）。"""
    question: str = ""
    history: List[dict] = field(default_factory=list)
    retrieved: Optional[dict] = None          # 检索节点输出
    chunks: List[Any] = field(default_factory=list)
    scores: List[float] = field(default_factory=list)
    answer: str = ""
    status: str = "idle"                       # idle | retrieved | generated | no_answer | error


# 节点函数：与 LangGraph 节点签名保持一致（state -> dict 更新）
def retrieve_node(state: AgentState, retriever: Retriever) -> dict:
    """检索节点：调用检索工具，更新状态中的检索结果。"""
    try:
        result = retriever.retrieve(state.question)
    except Exception as e:  # 工具执行失败 → 明确提示
        logger.exception("检索工具执行失败")
        return {
            "status": "error",
            "answer": f"检索工具执行失败：{e}",
            "retrieved": {"question": state.question, "chunks": [], "scores": [], "top_score": 0.0, "is_relevant": False},
        }
    return {
        "status": "retrieved",
        "retrieved": result,
        "chunks": result["chunks"],
        "scores": result["scores"],
    }


def route_edge(state: AgentState) -> str:
    """条件边：根据检索结果决定下一节点。"""
    if state.status == "error":
        return "end"
    r = state.retrieved or {}
    if r.get("is_relevant"):
        return "generate"
    return "no_answer"


def generate_node(state: AgentState, llm: BaseLLM, system_prompt: str) -> dict:
    """生成节点：把问题与检索片段交给模型组织答案。"""
    answer = llm.generate(system_prompt, state.question, state.chunks)
    return {"status": "generated", "answer": answer}


def no_answer_node(state: AgentState) -> dict:
    """兜底节点：未检索到相关资料时返回明确提示。"""
    return {
        "status": "no_answer",
        "answer": (
            "抱歉，我在产品手册知识库中没有检索到与您问题相关的资料。\n\n"
            "建议：换个更具体的说法（例如带上产品型号、功能名或操作对象）再试一次。"
        ),
    }


class ProductDocAgent:
    """产品文档问答 Agent：把检索工具、路由与生成组合为可调用的问答链路。"""

    def __init__(self, retriever: Retriever, llm: BaseLLM, cfg: Config, system_prompt: Optional[str] = None):
        self.retriever = retriever
        self.llm = llm
        self.cfg = cfg
        self.system_prompt = system_prompt or (
            "你是产品文档问答助手。请严格依据【检索到的资料】回答用户问题，"
            "保留操作步骤与必要条件；资料中没有提供的内容请明确说明，不要臆造。"
        )
        # 注册节点与条件边（与 LangGraph StateGraph 一一对应）
        self.nodes: Dict[str, Callable] = {
            "retrieve": lambda s: retrieve_node(s, self.retriever),
            "generate": lambda s: generate_node(s, self.llm, self.system_prompt),
            "no_answer": no_answer_node,
        }

    def answer(self, question: str, history: Optional[List[dict]] = None) -> dict:
        """执行一次完整问答：检索 → 路由 → 生成。返回完整状态（含证据与来源）。"""
        state = AgentState(question=question.strip(), history=history or [])
        if not state.question:
            state.status = "no_answer"
            state.answer = "请输入问题。"
            return self._to_result(state)

        # 检索
        state.__dict__.update(self.nodes["retrieve"](state))

        # 条件路由
        next_node = route_edge(state)
        if next_node == "end":
            pass
        elif next_node == "no_answer":
            state.__dict__.update(self.nodes["no_answer"](state))
        else:
            state.__dict__.update(self.nodes["generate"](state))

        return self._to_result(state)

    def explain(self, question: str) -> str:
        """返回带来源的证据说明（供界面展示“相关文字”，课程 Task 4 要求）。"""
        r = self.answer(question)
        if r["status"] == "generated":
            return build_prompt(self.system_prompt, question, r["chunks"])
        return r["answer"]

    @staticmethod
    def _to_result(state: AgentState) -> dict:
        chunks = state.chunks or []
        return {
            "question": state.question,
            "status": state.status,
            "answer": state.answer,
            "chunks": chunks,
            "scores": state.scores,
            "sources": [
                {"source": ch.source, "page_no": ch.page_no, "section": ch.section}
                for ch in chunks
            ],
        }
