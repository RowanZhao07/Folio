# -*- coding: utf-8 -*-
"""端到端测试：分词 / 切分 / BM25 检索 / Agent 链路。

用法：
    python -m pytest tests/test_pipeline.py
"""
from __future__ import annotations

import sys
import os
import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunker import Chunk, split_document  # noqa: E402
from src.config import load_config  # noqa: E402
from src.indexer import BM25Index  # noqa: E402
from src.loader import Document, PageText  # noqa: E402
from src.pipeline import build_index  # noqa: E402
from src.tokenizer import count_tokens, split_sentences, tokenize  # noqa: E402


def test_tokenize() -> None:
    toks = tokenize("华为 WATCH GT4 怎么测量心率？")
    print("[tokenize]", toks)
    assert any("心率" in t or "华为" in t for t in toks)
    assert count_tokens("连接石头APP后扫码配对") > 3


def test_chunker() -> None:
    doc = Document(
        source="测试手册.pdf", path=Path("x.pdf"),
        pages=[PageText(page_no=1, text=(
            "第1章 快速上手\n"
            "1.1 开机\n长按电源键三秒开机。开机后进入主界面。\n"
            "1.2 连接APP\n下载APP后扫码连接。扫码前请打开机器人上盖。"
        ))],
    )
    cfg = load_config()
    cfg.chunk_size = 40
    cfg.chunk_overlap = 10
    chunks = split_document(doc, cfg)
    print("[chunker] 块数 =", len(chunks))
    assert len(chunks) >= 1
    assert all(ch.char_len <= cfg.max_chunk_size for ch in chunks)


def test_bm25() -> None:
    idx = BM25Index(k1=1.5, b=0.75)
    for i, text in enumerate([
        "下载石头 APP 后，点击扫码连接，打开机器人上盖并扫描机身二维码",
        "TP-LINK 无线路由器支持 2.4GHz 与 5GHz 双频 Wi-Fi",
        "华为 WATCH GT 4 支持测量心率与血氧饱和度",
    ]):
        idx.add(Chunk(chunk_id=f"d{i}", text=text, source="t.pdf", page_no=i + 1, section=""))
    idx.build()
    hits = idx.search("怎样连接石头 APP", top_k=2)
    print("[bm25] top1 =", hits[0][0].text[:20], "score =", round(hits[0][1], 3))
    assert "石头" in hits[0][0].text


def test_agent(cfg=None) -> None:
    cfg = cfg or load_config()
    cfg.llm_backend = "rule"  # 检索/链路测试用规则式，避免依赖本地模型
    idx_path = cfg.index_dir / "bm25_index.pkl"
    if not idx_path.exists():
        print("索引不存在，先建库…")
        idx, _, _ = build_index(cfg)
    else:
        from src.indexer import BM25Index as _I
        idx = _I.load(idx_path)

    from src.agent import ProductDocAgent
    from src.llm import build_llm
    from src.retriever import Retriever

    agent = ProductDocAgent(Retriever(idx, cfg), build_llm(cfg), cfg)
    print(f"[agent] using_langgraph = {agent.using_langgraph}")
    assert agent.using_langgraph, "应使用 LangGraph 编排（langgraph 已安装）"

    questions = [
        "怎样连接石头 APP？",
        "TP-LINK 无线路由器如何设置上网？",
        "华为 WATCH GT4 如何测量心率？",
        "如何做红烧肉？",
    ]
    for q in questions:
        r = agent.answer(q)
        print(f"\nQ: {q}\n状态: {r['status']}  命中: {len(r['chunks'])}")
        print("A:", r["answer"][:160].replace("\n", " "), "…")
        if r["status"] == "generated":
            assert r["chunks"], "有答案但无证据片段"
            print("来源:", r["sources"][0])
        else:
            assert r["status"] == "no_answer"
            print("(未检索到相关资料，正确走兜底分支)")


@pytest.mark.integration
@pytest.mark.skipif(os.getenv('FOLIO_MODEL_TESTS') != '1', reason='Set FOLIO_MODEL_TESTS=1 for local model integration')
def test_hybrid() -> None:
    """v2 混合检索：BM25 + bge 稠密 + RRF。未安装 sentence-transformers/chromadb 时跳过。"""
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        print("[hybrid] 跳过：未安装 sentence-transformers")
        return

    from src.agent import ProductDocAgent
    from src.llm import build_llm
    from src.pipeline import build_retriever

    cfg = load_config()
    cfg.enable_dense = True
    cfg.llm_backend = "rule"  # 混合检索测试用规则式，避免依赖本地模型
    idx = BM25Index.load(cfg.index_dir / "bm25_index.pkl")
    retriever = build_retriever(cfg, idx)
    assert retriever.dense is not None, "应已加载稠密向量库"

    agent = ProductDocAgent(retriever, build_llm(cfg), cfg)
    # 语义查询：BM25 单路会把“问界”排到第 2/3，稠密应把“大疆”顶到最前
    r = agent.answer("无人机怎么导出照片")
    print(f"[hybrid] mode={r['mode']}  命中={len(r['chunks'])}  top来源={r['sources'][0]['source'] if r['sources'] else None}")
    assert r["mode"] == "hybrid"
    assert r["status"] == "generated"
    assert r["sources"] and r["sources"][0]["source"].startswith("大疆"), "语义查询应命中大疆手册"

    # 无关问题在混合模式下仍应走兜底（稀疏无关键词命中 + 稠密相似度低于阈值）
    r2 = agent.answer("如何做红烧肉？")
    print(f"[hybrid] 无关问题 status={r2['status']}")
    assert r2["status"] == "no_answer", "无关问题应走兜底"


@pytest.mark.integration
@pytest.mark.skipif(os.getenv('FOLIO_MODEL_TESTS') != '1', reason='Set FOLIO_MODEL_TESTS=1 for local model integration')
def test_llm() -> None:
    """本地模型生成（GPU 优先）。未安装 torch/transformers 或模型未下载时跳过。"""
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        print("[llm] 跳过：未安装 torch/transformers")
        return

    from src.llm import TransformersLLM

    cfg = load_config()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[llm] device={device}  模型={cfg.llm_model_path}")
    try:
        llm = TransformersLLM(cfg.llm_model_path, device=device, max_new_tokens=128)
        out = llm.generate(
            "你是产品文档问答助手，请依据资料回答。",
            "怎样连接石头APP？",
            [],
        )
        print("[llm] 生成:", out[:120].replace("\n", " "))
        assert out.strip(), "本地模型应能生成文本"
    except Exception:
        raise  # Opt-in integration failures must fail, never masquerade as passes.


def main() -> int:
    return pytest.main([__file__, '-q'])


if __name__ == "__main__":
    raise SystemExit(main())
