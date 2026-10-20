# -*- coding: utf-8 -*-
"""大模型接口（Task 3：本地模型推理）。

对应《深入理解 AI Agent》1.1.3（LLM：Agent 的大脑）与 RAG 的“生成”环节：
    生成器拿到检索片段作为上下文，综合生成答案。

本版本提供两种后端：
    - RuleBasedLLM（默认，v1）：把检索片段按步骤整理成结构化答案，
      无外部模型即可交互，用于验证“检索 → 增强 → 生成”全链路。
    - TransformersLLM（v2）：加载本地 MiniMind / Qwen3-0.6B 权重做真实生成。

指导书要求：回答应“依据资料回答，保留操作顺序和必要条件；
资料没有提供的内容请明确说明”，本实现遵循该约束。
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import List, Optional

from .chunker import Chunk

logger = logging.getLogger(__name__)


class BaseLLM(ABC):
    """生成器接口。"""

    @abstractmethod
    def generate(self, system: str, question: str, context: List[Chunk]) -> str:
        """基于 system 提示词、用户问题与检索上下文生成答案。"""


def build_prompt(system: str, question: str, context: List[Chunk]) -> str:
    """构造“增强”后的 Prompt（RAG 的 Augment 环节），同时供真实模型与日志使用。"""
    parts = [system, "", f"【用户问题】{question}", "", "【检索到的资料】"]
    for i, ch in enumerate(context, 1):
        parts.append(f"[{i}] (来源:{ch.source} 第{ch.page_no}页 章节:{ch.section or '-'})\n{ch.text}")
    parts.append("")
    parts.append("请依据上述资料回答，保留操作步骤与必要条件；资料未提供的内容请明确说明。")
    return "\n".join(parts)


class RuleBasedLLM(BaseLLM):
    """规则式答案组装（v1 默认后端）。

    不做自由生成，而是：
        1. 回显问题；
        2. 按得分顺序列出检索片段作为“依据”；
        3. 无资料时给出明确兜底提示。
    目的：在未部署本地模型时，也能端到端演示与调试检索链路。
    """

    def generate(self, system: str, question: str, context: List[Chunk]) -> str:
        if not context:
            return (
                "抱歉，我在产品手册知识库中没有检索到与您问题相关的资料。\n\n"
                "建议：换个更具体的说法（例如带上产品型号或功能名）再试一次。"
            )
        lines = [f"根据产品手册知识库，为您整理与“{question}”相关的内容如下：", ""]
        for i, ch in enumerate(context, 1):
            title = f"【来源 {i}】《{ch.source}》第 {ch.page_no} 页"
            if ch.section:
                title += f"（章节：{ch.section}）"
            lines.append(title)
            lines.append(ch.text.strip())
            lines.append("")
        lines.append("—— 以上为检索到的原始资料（v1 规则式答案组装，未接本地生成模型）。")
        return "\n".join(lines)


class TransformersLLM(BaseLLM):
    """[v2] 本地模型推理（MiniMind / Qwen3-0.6B）。

    通过 transformers 加载权重，封装为可调用的推理函数；
    模型只在进程内加载一次，避免每次提问重复加载（指导书要求）。
    """

    def __init__(self, model_path: str, device: str = "cpu", max_new_tokens: int = 512):
        self.model_path = model_path
        self.device = device
        self.max_new_tokens = max_new_tokens
        self._model = None
        self._tokenizer = None

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "缺少依赖 torch / transformers，请执行：pip install torch transformers"
            ) from e
        logger.info("加载本地模型：%s（device=%s）", self.model_path, self.device)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_path, trust_remote_code=True, torch_dtype=torch.float16
        ).to(self.device)
        self._model.eval()

    def generate(self, system: str, question: str, context: List[Chunk]) -> str:
        self._load()
        prompt = build_prompt(system, question, context)
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self.device)
        with __import__("torch").no_grad():
            out = self._model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, do_sample=True, temperature=0.7
            )
        return self._tokenizer.decode(out[0], skip_special_tokens=True)


def build_llm(cfg) -> BaseLLM:
    """按配置构造生成器。"""
    if cfg.llm_backend == "rule":
        return RuleBasedLLM()
    if cfg.llm_backend == "transformers":
        return TransformersLLM(cfg.llm_model_path, cfg.llm_device, cfg.llm_max_new_tokens)
    raise ValueError(f"未知 llm_backend：{cfg.llm_backend}")
