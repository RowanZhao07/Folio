# -*- coding: utf-8 -*-
"""集中配置：知识库路径、切分参数、检索参数、模型路径。

对应课设要求：
    - 文档建库（Task 1）：加载 → 切分 → 嵌入 → 存储
    - Agent 链路（Task 2）：LangGraph 风格编排
    - 本地模型推理（Task 3）：Qwen2.5-1.5B-Instruct
    - 图文界面（Task 4）：Folio / FastAPI，保留 Gradio 对照入口

已建稠密索引时，启动器自动启用 BM25 + BGE / RRF 混合检索。
本地模型选择相关原文，未通过原文一致性检查时显式回退为来源摘录。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# Application inference is offline. Explicit model downloads are a separate setup command.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

# 修复代理环境兼容问题：NO_PROXY 若含方括号 IPv6（如 "[::1]"），
# httpx（huggingface_hub / gradio / chromadb 均依赖）会抛
# `InvalidURL: Invalid port: ':1]'`。这里在进程早期统一还原为 "::1"。
for _k in ("NO_PROXY", "no_proxy"):
    _v = os.environ.get(_k)
    if _v and "[::1]" in _v:
        os.environ[_k] = _v.replace("[::1]", "::1")

# 仓库根目录：本文件位于 <repo>/src/config.py，因此上级目录即仓库根
REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Config:
    # ---------- 知识库 ----------
    # 知识库 PDF 所在目录（相对仓库根；也可用绝对路径）
    data_dir: Path = REPO_ROOT / "data" / "manuals"

    # 索引产物保存目录（离线建库结果，默认加入 .gitignore）
    index_dir: Path = REPO_ROOT / "index"

    # ---------- 文档切分（Task 1，指导书建议 300~600 字符、重叠 50~100）----------
    chunk_size: int = 500            # 目标块大小（字符）
    chunk_overlap: int = 80          # 相邻块重叠（字符）
    max_chunk_size: int = 700        # 硬上限，避免超长块

    # ---------- OCR（无可提取文字层的扫描件/转曲 PDF）----------
    ocr_enabled: bool = True         # 是否对无文字层 PDF 自动 OCR
    ocr_dpi: int = 200               # OCR 渲染分辨率（越高越准，越慢）

    # ---------- 分词 / tokenization ----------
    # 停用词：检索时剔除的低信息量词（《深入理解 AI Agent》3.2.3 实验 3-5）
    use_stopwords: bool = True
    # 是否优先使用 jieba 分词（未安装时回退到字符 n-gram + ASCII 正则分词）
    use_jieba: bool = True

    # ---------- 检索（Task 1/2）----------
    top_k: int = 5                   # 返回候选块数
    # BM25 参数（书中 k1=1.5, b=0.75）
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    # 稀疏检索相关性判定：
    #   coverage = top_score / ΣIDF(查询词) —— 顶块命中查询词信息量的比例。
    #   低于 min_coverage 视为“未检索到相关资料”，走兜底分支。
    min_coverage: float = 0.12
    min_score: float = 0.5           # 绝对得分下限，过滤仅命中极常见词的噪声

    # ---------- 稠密嵌入 / 向量库 ----------
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    embedding_max_tokens: int = 512
    vector_store: str = "chroma"     # "chroma" | "numpy"
    enable_dense: bool = False       # 启动器检测到向量索引后自动启用
    dense_threshold: float = 0.55    # 稠密检索余弦相似度下限，低于视为不相关（仅用于语义“救援”）
    rrf_k: int = 60                  # RRF 融合平滑常数（《深入理解 AI Agent》3.2.4）

    # ---------- 本地模型（Task 3）----------
    llm_backend: str = "transformers"   # "transformers"（本地模型）| "rule"（规则式回退）
    # 本地模型：默认 Qwen3-4B-Instruct（GGUF Q4_K_M，llama.cpp 加载）；
    # 也可填 HF 目录/模型名（transformers 加载），如 Qwen/Qwen2.5-1.5B-Instruct。
    llm_model_path: str = os.getenv(
        "FOLIO_MODEL_PATH", str(REPO_ROOT / "Qwen3" / "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"))
    llm_device: str = ""                # 留空=自动（CUDA 优先，CPU 回退）；可写 "cuda" / "cpu"
    llm_max_new_tokens: int = 768
    llm_local_files_only: bool = True  # Startup never silently downloads weights.
    context_max_chars: int = 4200
    history_max_turns: int = 3
    generation_timeout: int = 90
    answer_repair_budget_ms: int = 20000  # Do not repeat an already slow draft.
    review_batch: bool = True             # 批量语义核对（1 次调用代替 N 次），显著降延迟
    semantic_review: bool = False         # 可选的额外模型复核；本地回答始终先做锚定校验

    # ---------- 界面（Task 4）----------
    ui_host: str = "127.0.0.1"
    ui_port: int = 7860
    ui_share: bool = False

    def ensure_dirs(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)


def load_config() -> Config:
    """返回集中配置对象。所有可调参数都集中在本文件，便于报告说明与统一管理。"""
    cfg = Config()
    for version in ("folio-v7", "folio-v6", "folio-v5", "folio-v3"):
        current = REPO_ROOT / "index" / version
        if (current / "manifest.json").exists() and not (current / '.building').exists():
            cfg.index_dir = current
            break
    if os.getenv("FOLIO_INDEX_DIR"):
        cfg.index_dir = Path(os.environ["FOLIO_INDEX_DIR"]).resolve()
    cfg.llm_backend = os.getenv("FOLIO_LLM_BACKEND", cfg.llm_backend)
    cfg.llm_model_path = os.getenv("FOLIO_MODEL_PATH", cfg.llm_model_path)
    cfg.llm_device = os.getenv("FOLIO_DEVICE", cfg.llm_device)
    cfg.ui_port = int(os.getenv("FOLIO_PORT", cfg.ui_port))
    return cfg


# 常用中文停用词（极简子集，可按需扩充）
STOPWORDS: set[str] = {
    "的", "了", "和", "与", "或", "及", "在", "是", "有", "被", "把", "让", "使",
    "对", "为", "以", "于", "等", "并", "而", "但", "则", "其", "这", "那", "该",
    "一个", "一种", "可以", "可能", "需要", "进行", "使用", "通过", "以及", "如果",
    "因为", "所以", "但是", "然后", "就是", "没有", "不是", "不能", "不要", "请勿",
    "例如", "比如", "如下", "上述", "以下", "其中", "相关", "相应", "有关", "其他",
    "我们", "您", "你", "我", "他", "她", "它", "它们", "自己", "什么", "怎么",
    "如何", "为什么", "哪个", "哪些", "是否", "能够", "已经", "正在", "还是", "或者",
    "表示", "说明", "内容", "部分", "情况", "问题", "时候", "时候", "方式", "方法",
    "的", "地", "得", "着", "了", "过", "呢", "吧", "吗", "啊", "哦", "嗯",
    # 常见手册停用词
    "本产品", "本机", "产品", "设备", "机器", "系统", "功能", "页面", "界面",
    # 通用动词 / 高频功能词（单字，检索价值低，避免噪声误命中）
    "做", "用", "可", "要", "会", "能", "想", "看", "说", "来", "去", "给", "把",
    "拿", "放", "装", "开", "关", "长", "短", "大", "小", "新", "旧", "高", "低",
    "好", "坏", "按", "点", "选", "设", "改", "换", "加", "减", "查", "找", "调",
    "启", "停", "连", "接", "断", "测", "试", "配", "置", "更", "最", "很", "都",
    "也", "就", "才", "还", "又", "再", "只", "不", "没", "中", "上", "下", "里",
    "外", "内", "前", "后", "左", "右", "第", "各", "每", "某", "些", "个", "种",
    "次", "台", "部", "款", "条", "张", "本", "份", "页", "号", "码", "版", "位",
    "者", "们", "怎样", "怎么样", "怎么办", "是不是", "可不", "一下", "一点",
}


def _ensure_stopwords() -> set[str]:
    return STOPWORDS
