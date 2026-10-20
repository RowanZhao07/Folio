# 基于产品文档的大模型智能体（产品文档问答 Agent）

软件课程设计项目 —— 以产品说明书为知识库，设计并实现一个产品文档问答系统：
用户输入有关安装、连接、设置、使用或故障处理的问题，系统检索相关文字（及图片），
并由大模型根据检索内容组织回答，最终通过对话界面显示。

> **v0.2**：完成「离线建库 → 混合检索 → LangGraph Agent → 本地模型生成 → 界面」全流程。
> - 检索：从零实现 **BM25 稀疏检索** + **bge-small-zh-v1.5 稠密嵌入 + Chroma 向量库 + RRF 混合检索**。
> - 生成：**本地模型**（GPU 优先，默认 Qwen2.5-1.5B-Instruct，可换 MiniMind / Qwen3）；无模型时回退规则式组装。

---

## 目录结构

```
Agent4Data/
├── README.md                 # 本文件
├── pyproject.toml            # 包元数据与依赖声明
├── requirements.txt          # 依赖（v1 核心 + v2 可选）
├── .gitignore                # 忽略索引/PDF/venv
├── data/
│   └── manuals/              # 知识库 PDF（16 份产品手册，gitignore）
├── course_docs/              # 课程任务书/指导书/PPT/报告模板
├── docs/
│   └── ARCHITECTURE.md       # 架构说明（对应课设四任务 + 理论映射）
├── src/                      # 核心源码
│   ├── config.py             # 集中配置（路径/切分/检索/模型/界面参数）
│   ├── loader.py             # PyMuPDF 加载 PDF（文本 + 图片关联）
│   ├── tokenizer.py          # jieba 分词 + 停用词 + token 估算
│   ├── chunker.py            # 结构感知切分（章节/段落/句子 + 重叠）
│   ├── indexer.py            # 从零实现 BM25（倒排索引 / TF / IDF / 长度归一）
│   ├── dense.py              # bge-small-zh-v1.5 稠密嵌入 + Chroma/numpy 向量库
│   ├── ocr.py                # 无文字层 PDF 的 OCR（RapidOCR 文字识别）
│   ├── retriever.py          # 检索工具（稀疏 / 稠密 / RRF 混合检索）
│   ├── llm.py                # 生成器（规则式 / Transformers 本地模型 GPU 推理）
│   ├── agent.py              # LangGraph StateGraph 编排（检索→路由→生成）
│   ├── pipeline.py           # 离线建库流水线
│   └── ui.py                 # Gradio“深海/虎鲸”主题界面 + 命令行交互
├── scripts/
│   ├── build_index.py        # 离线建库入口（--dense 启用稠密向量库）
│   ├── run_cli.py            # 命令行交互 demo
│   └── run_ui.py             # Gradio 界面入口
└── tests/
    └── test_pipeline.py      # 端到端测试（分词/切分/BM25/混合检索/Agent）
```

## 快速开始

```bash
# 1. 创建虚拟环境并安装依赖（Python 3.10+）
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt

# 2. 放置知识库 PDF（16 份产品手册）到 data/manuals/ 目录
#    （已在工作区就绪；目录默认加入 .gitignore）

# 3. 离线建库（加载 → 切分 → BM25 索引）
python scripts/build_index.py

# 3.1 （可选，v2）同时构建稠密向量库 + 混合检索：
#     先安装：pip install torch --index-url https://download.pytorch.org/whl/cpu
#            pip install sentence-transformers chromadb
python scripts/build_index.py --dense

# 4. 交互方式二选一
python scripts/run_cli.py      # 命令行交互
python scripts/run_ui.py       # Gradio 网页界面（默认 http://127.0.0.1:7860）
```

## 与课程四任务的对应

| 课程任务 | 实现位置 | 说明 |
|---|---|---|
| 任务一：离线建库 | `loader.py` `chunker.py` `tokenizer.py` `indexer.py` `dense.py` `pipeline.py` | 加载→切分→索引→存储；稀疏(BM25) + 稠密(bge+Chroma) 双索引；保留源文档/页码/章节元数据 |
| 任务二：Agent 链路 | `agent.py` `retriever.py` | LangGraph StateGraph 编排；检索封装为工具；检索→条件路由→生成；含"无资料/工具失败"兜底 |
| 任务三：本地模型推理 | `llm.py` | GPU 优先的本地模型生成（默认 Qwen2.5-1.5B-Instruct）；模型不可用时回退规则式 |
| 任务四：图文界面 | `ui.py` `loader.py` | Gradio“深海/虎鲸”暗色主题；答案 + 相关文字 + 命中章节页码渲染成手册原图（Gallery） |

## 关键设计（与《深入理解 AI Agent》的对应）

- **Agent = LLM + 上下文 + 工具**（第 1 章）：`ProductDocAgent` 把检索封装为工具，
  上下文 = 问题 + 检索片段，生成器组织答案。
- **RAG 稀疏检索 BM25**（第 3.2.3 节）：`indexer.py` 从零实现倒排索引 / TF / IDF / 长度归一。
- **稠密检索 + 向量库**（第 3.2.2 节）：`dense.py` 用 bge-small-zh-v1.5 生成嵌入，Chroma 持久化（无 chromadb 时回退 numpy）。
- **混合检索 RRF**（第 3.2.4 节）：`retriever.hybrid_search` 用 RRF（k=60）融合 BM25 与稠密两路排名。
- **分词与 tokenization**（第 3.2.3 实验 3-5）：`tokenizer.py` 用 jieba 中文分词 + 去停用词，
  并提供 token 数估算，用于切分长度控制。
- **结构感知切分**（第 3.2.1 节）：`chunker.py` 按章节标题 → 句子递归切分 + 重叠。
- **兜底与护栏**（第 1.2 节 Harness）：无相关资料的明确提示、工具失败的明确提示。
- **LangGraph 编排**（课设任务二）：`agent.py` 用 `StateGraph` 声明「检索→条件路由→生成/兜底」图；
  未安装 langgraph 时自动回退到语义一致的纯 Python 状态机。

## 已完成 / 待办

- ✅ 文档加载、切分、分词与 tokenization
- ✅ BM25 稀疏 + bge 稠密 + Chroma 向量库 + RRF 混合检索
- ✅ LangGraph Agent 链路（含兜底）
- ✅ 本地模型 GPU 生成（Qwen2.5-1.5B-Instruct）
- ✅ 无文字层 PDF 的 OCR（RapidOCR）
- ✅ 图文问答：命中章节页码渲染成手册原图（Gallery）
- ⏳ 图片关联精化（按图注/章节建立更细的文字↔图片对应，可选）

## 说明

- 知识库 16 份 PDF（含 OCR 后的 2 份）现**纳入 git 版本控制**（已从 `.gitignore` 移除 `data/manuals/`）；
  上传 GitHub 时请注意仓库体积与版权（见 `docs/GITHUB.md`）。
- 本地模型默认 **Qwen2.5-1.5B-Instruct**（约 3GB，首次运行自动下载到 HuggingFace 缓存）；
  可在 `src/config.py` 换 `llm_model_path` 为 MiniMind / Qwen3-0.6B / MiniCPM-1B 等。
- 模型不可用（未装 torch/transformers 或权重缺失）时，自动回退规则式答案组装，仍可交互。
