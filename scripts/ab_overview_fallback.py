# -*- coding: utf-8 -*-
"""A/B：没有干净产品概述时，程序骨架 vs 退化为日常对话（无手册依据）。"""
import re
import sys

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config
from src.indexer import BM25Index
from src.pipeline import auto_enable_dense, build_retriever
from src.llm import build_llm
from src.agent import ProductDocAgent

PRODUCTS = [
    "OPPO_ColorOS_给长辈的玩机指南.pdf",
    "创想三维_Ender3_V3_SE_中文用户手册.pdf",
    "大疆_Osmo_Action_5_Pro.pdf",
    "宇树_G1_官方手册页面图像_离线汇编.pdf",
    "石头_G10S_Pro.pdf",
    "奔图_P3300系列_中文用户指南.pdf",
]
CATEGORY = re.compile(r"相机|摄像|路由器|手表|无人机|打印机|扫地|机器人|手机|稳定器|云台")

cfg = auto_enable_dense(load_config())
cfg.llm_model_path = "Qwen/Qwen2.5-1.5B-Instruct"
idx = BM25Index.load(cfg.index_dir / "bm25_index.pkl")
agent = ProductDocAgent(build_retriever(cfg, idx), build_llm(cfg), cfg)
agent.llm._load()

SYSTEM = "你是产品助手。用一两句话介绍用户问的产品是什么、主要用途。不要编造具体参数。"

for source in PRODUCTS:
    name = source.removesuffix(".pdf").replace("_", " ")
    manual = agent.answer(f"请介绍一下{name}")
    chat = "".join(agent.llm._stream(SYSTEM, f"请用一两句话介绍「{name}」是什么产品、主要用途。",
                                     [], None, max_new_tokens=96))
    print("=" * 70)
    print("产品:", name)
    print("骨架:", (manual.get("answer") or "")[:150].replace("\n", " "))
    print("  引用:", bool(re.search(r"\[\d+\]", manual.get("answer") or "")),
          "| 提到产品名:", name.split()[0] in (manual.get("answer") or ""))
    print("闲聊:", chat[:150].replace("\n", " "))
    print("  引用:", bool(re.search(r"\[\d+\]", chat)),
          "| 提到产品名:", name.split()[0] in chat,
          "| 产品类别词:", bool(CATEGORY.search(chat)),
          "| 数字个数:", len(re.findall(r"\d+", chat)))
