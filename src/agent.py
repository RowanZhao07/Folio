# -*- coding: utf-8 -*-
"""Agent 链路（Task 2：完整问答 Agent 链路）。

编排方式与 LangGraph `StateGraph` 一一对应（状态 + 节点 + 条件边）：

    START → retrieve ──(条件边 route)──▶ generate ──▶ END
                        │
                        └──▶ no_answer ──▶ END

课程要求：
    - “将手册检索封装为可调用的工具或节点，返回相关文字及图片信息”
    - “对于没有相关资料、工具执行失败等情况，程序应返回明确提示”
    - “报告中说明状态和流程设计，以及模型与程序各自承担的工作”

实现策略：优先用 LangGraph（安装 `langgraph` 后自动启用）；未安装时
回退到语义完全一致的纯 Python 状态机，保证任意环境下都能运行。
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional

from .config import Config
from .llm import BaseLLM, build_prompt
from .retriever import Retriever

logger = logging.getLogger(__name__)

# 状态字段（LangGraph 与纯 Python 运行器共用同一组 dict 状态）
_STATE_KEYS = ("question", "history", "retrieved", "chunks", "scores", "answer", "status")


def new_state(question: str, history: Optional[List[dict]] = None) -> Dict[str, Any]:
    return {
        "question": question.strip(),
        "history": history or [],
        "retrieved": None,
        "chunks": [],
        "scores": [],
        "answer": "",
        "status": "idle",
    }


# ---------------- 节点函数（dict 状态；LangGraph 与纯 Python 共用） ----------------
def retrieve_node(state: Dict[str, Any], retriever: Retriever) -> Dict[str, Any]:
    """检索节点：调用检索工具，更新状态中的检索结果。"""
    try:
        result = retriever.retrieve(state["question"])
    except Exception as e:  # 工具执行失败 → 明确提示
        logger.exception("检索工具执行失败")
        return {
            "status": "error",
            "answer": f"检索工具执行失败：{e}",
            "retrieved": None,
            "chunks": [],
            "scores": [],
        }
    return {
        "status": "retrieved",
        "retrieved": result,
        "chunks": result["chunks"],
        "scores": result["scores"],
    }


def route_condition(state: Dict[str, Any]) -> str:
    """条件边：根据检索结果决定下一节点。返回 "generate" | "no_answer" | "end"。"""
    if state.get("status") == "error":
        return "end"
    r = state.get("retrieved")
    if r and r.get("is_relevant"):
        return "generate"
    return "no_answer"


def generate_node(state: Dict[str, Any], llm: BaseLLM, system_prompt: str) -> Dict[str, Any]:
    """生成节点：把问题与检索片段交给模型组织答案。"""
    answer = llm.generate(system_prompt, state["question"], state["chunks"])
    return {"status": "generated", "answer": answer}


def no_answer_node(state: Dict[str, Any]) -> Dict[str, Any]:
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
        self._langgraph_app = None

    # ---------------- LangGraph 运行器（优先） ----------------
    def _get_langgraph_app(self):
        """惰性构建 LangGraph 图；未安装 langgraph 时返回 None。

        self._langgraph_app 取值：None=未尝试，False=不可用，否则为编译好的图。
        """
        if self._langgraph_app is False:
            return None
        if self._langgraph_app is not None:
            return self._langgraph_app
        try:
            from langgraph.graph import END, START, StateGraph
            from typing_extensions import TypedDict
        except ImportError:
            self._langgraph_app = False  # 标记不可用
            return None

        class State(TypedDict):
            question: str
            history: list
            retrieved: Optional[dict]
            chunks: list
            scores: list
            answer: str
            status: str

        g = StateGraph(State)
        g.add_node("retrieve", lambda s: retrieve_node(s, self.retriever))
        g.add_node("generate", lambda s: generate_node(s, self.llm, self.system_prompt))
        g.add_node("no_answer", no_answer_node)
        g.add_edge(START, "retrieve")
        g.add_conditional_edges(
            "retrieve",
            route_condition,
            {"generate": "generate", "no_answer": "no_answer", "end": END},
        )
        g.add_edge("generate", END)
        g.add_edge("no_answer", END)
        self._langgraph_app = g.compile()
        return self._langgraph_app

    @property
    def using_langgraph(self) -> bool:
        return self._get_langgraph_app() is not None

    # ---------------- 纯 Python 运行器（回退） ----------------
    def _run_pure_python(self, state: Dict[str, Any]) -> Dict[str, Any]:
        state.update(retrieve_node(state, self.retriever))
        nxt = route_condition(state)
        if nxt == "end":
            pass
        elif nxt == "no_answer":
            state.update(no_answer_node(state))
        else:
            state.update(generate_node(state, self.llm, self.system_prompt))
        return state

    # ---------------- 对外接口 ----------------
    def answer(self, question: str, history: Optional[List[dict]] = None) -> dict:
        """执行一次完整问答：检索 → 路由 → 生成。返回完整状态（含证据与来源）。"""
        state = new_state(question, history)
        if not state["question"]:
            state["status"] = "no_answer"
            state["answer"] = "请输入问题。"
            return self._to_result(state)

        app = self._get_langgraph_app()
        if app is not None:
            state = dict(app.invoke(state))
        else:
            state = self._run_pure_python(state)
        return self._to_result(state)

    def explain(self, question: str) -> str:
        """返回带来源的证据说明（供界面展示“相关文字”，课程 Task 4 要求）。"""
        r = self.answer(question)
        if r["status"] == "generated":
            return build_prompt(self.system_prompt, question, r["chunks"])
        return r["answer"]

    @staticmethod
    def _to_result(state: Dict[str, Any]) -> dict:
        chunks = state.get("chunks") or []
        retrieved = state.get("retrieved") or {}
        return {
            "question": state.get("question", ""),
            "status": state.get("status", "idle"),
            "answer": state.get("answer", ""),
            "chunks": chunks,
            "scores": state.get("scores", []),
            "sources": [
                {"source": ch.source, "page_no": ch.page_no, "section": ch.section}
                for ch in chunks
            ],
            "mode": retrieved.get("mode", "sparse"),
            "sparse_coverage": retrieved.get("sparse_coverage"),
            "dense_similarity": retrieved.get("dense_similarity"),
        }
