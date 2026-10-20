# -*- coding: utf-8 -*-
"""大模型接口（Task 3：本地模型推理）。

对应《深入理解 AI Agent》1.1.3（LLM：Agent 的大脑）与 RAG 的“生成”环节：
    生成器拿到检索片段作为上下文，综合生成答案。

两种后端：
    - RuleBasedLLM（回退）：把检索片段按步骤整理成结构化答案，无外部模型即可交互。
    - TransformersLLM（默认）：加载本地/远端轻量模型（GPU 优先，CPU 回退），
      用「任务说明 + 问题 + 检索资料」的提示词生成，遵循“依据资料回答、不臆造”约束。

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
    """规则式答案组装（无本地模型时的回退后端）。"""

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
        lines.append("—— 以上为检索到的原始资料（规则式答案组装，未接本地生成模型）。")
        return "\n".join(lines)


class TransformersLLM(BaseLLM):
    """本地模型推理（默认 Qwen2.5-1.5B-Instruct，可换 MiniMind / Qwen3）。

    - 设备自动选择：GPU（CUDA）优先，否则 CPU。
    - 模型只在进程内加载一次，避免每次提问重复加载（指导书要求）。
    - 使用模型的 chat template 组织消息，生成遵循资料约束的回答。
    """

    def __init__(self, model_path: str, device: Optional[str] = None, max_new_tokens: int = 512):
        self.model_path = model_path
        self.device = device or self._auto_device()
        self.max_new_tokens = max_new_tokens
        self._model = None
        self._tokenizer = None

    @staticmethod
    def _auto_device() -> str:
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
        return "cpu"

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as e:  # pragma: no cover
            raise ImportError("缺少依赖 torch / transformers，请安装后重试") from e

        logger.info("加载本地模型：%s（device=%s）", self.model_path, self.device)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        kwargs = {}
        if self.device == "cuda":
            kwargs["torch_dtype"] = torch.float16
        self._model = AutoModelForCausalLM.from_pretrained(self.model_path, **kwargs)
        self._model = self._model.to(self.device)
        self._model.eval()

    def generate(self, system: str, question: str, context: List[Chunk]) -> str:
        import torch

        self._load()
        prompt = build_prompt(system, question, context)
        # 用 chat template 组织消息（Qwen 系列自带模板）
        messages = [{"role": "user", "content": prompt}]
        if hasattr(self._tokenizer, "apply_chat_template"):
            enc = self._tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, return_tensors="pt"
            )
        else:
            enc = self._tokenizer(prompt, return_tensors="pt")
        # apply_chat_template / tokenizer 返回 BatchEncoding，取 input_ids
        input_ids = enc if isinstance(enc, torch.Tensor) else enc["input_ids"]
        input_ids = input_ids.to(self.device)

        with torch.no_grad():
            out = self._model.generate(
                input_ids=input_ids,
                max_new_tokens=self.max_new_tokens,
                do_sample=True, temperature=0.7, top_p=0.9,
            )
        # 去掉输入部分，只保留新生成
        new_tokens = out[0][input_ids.shape[1]:]
        return self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def build_llm(cfg) -> BaseLLM:
    """按配置构造生成器；模型加载失败时回退到规则式。"""
    if cfg.llm_backend == "transformers":
        try:
            return TransformersLLM(cfg.llm_model_path, cfg.llm_device, cfg.llm_max_new_tokens)
        except Exception as e:
            logger.warning("本地模型不可用，回退规则式答案组装：%s", e)
            return RuleBasedLLM()
    return RuleBasedLLM()
