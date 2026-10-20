# 架构说明

本文档说明产品文档问答 Agent 的架构设计，以及它与课程四任务和《深入理解 AI Agent》
（李博杰 著）核心概念的对应关系。

## 1. 总体架构

```
用户界面（Gradio）
      │ 问题
      ▼
┌─────────────────────────────────────────────┐
│              ProductDocAgent                │
│  ┌──────────┐   ┌──────────┐   ┌─────────┐ │
│  │ retrieve │──▶│  route   │──▶│generate │ │
│  └──────────┘   └──────────┘   └─────────┘ │
│   (检索工具)      (条件边)        (生成器)    │
│        │              │ 无资料↓              │
│        │              └────────▶ no_answer  │
│        ▼                                    │
│   知识库索引（BM25 倒排索引）                  │
└─────────────────────────────────────────────┘
      ▲
离线建库：PDF → 加载(PyMuPDF) → 切分 → 分词 → 索引
```

## 2. 离线建库（课程任务一）

流程：**加载 → 切分 → 索引 → 存储**，对应《深入理解 AI Agent》3.2 节 RAG 管道。

1. **加载**（`loader.py`）：PyMuPDF 提取逐页文本，记录页码与图片数。
2. **OCR**（`ocr.py`）：对无可提取文字层的 PDF（扫描件/转曲），渲染页面为位图后
   用 RapidOCR(ONNX) 逐页识别，回填文本（指导书任务要求 1.1）。
3. **分词 / tokenization**（`tokenizer.py`）：jieba 中文分词 + 停用词过滤 +
   token 数估算。这是稀疏检索（BM25）的前提。
4. **切分**（`chunker.py`）：结构感知切分——先按章节标题（第 N 章 / N.N 编号）分节，
   再按句子打包成目标长度（默认 500 字符、重叠 80 字符），保留源文档/页码/章节元数据。
5. **稀疏索引**（`indexer.py`）：从零实现 BM25，构建倒排索引 `term -> [(doc_id, tf)]`，
   计算 IDF 与平均文档长度；`pickle` 持久化到 `index/bm25_index.pkl`。
6. **稠密向量库**（`dense.py`，`--dense` 时启用）：bge-small-zh-v1.5 生成 512 维向量，
   Chroma 持久化（`index/chroma/`）；无 chromadb 时回退 numpy（`index/dense/`）。

## 3. 检索（课程任务一/二）

对应《深入理解 AI Agent》3.2 节三种检索方式：

- **稀疏 BM25**（3.2.3）：精确关键词匹配，`indexer.py`。
- **稠密 bge**（3.2.2）：语义匹配，`dense.py`，余弦相似度。
- **混合 RRF**（3.2.4）：`retriever.hybrid_search` 把两路排名用 RRF（k=60）融合。

相关性判定：稀疏路用 coverage（顶块得分 / ΣIDF 查询词），稠密路用余弦阈值（默认 0.55）；
两者取或，用于决定“生成”还是“未找到资料”兜底。

## 4. Agent 链路（课程任务二）

`agent.py` 用 LangGraph `StateGraph` 声明「状态 + 节点 + 条件边」图
（未安装 langgraph 时自动回退到语义一致的纯 Python 状态机）：

| 组件 | 实现 | 说明 |
|---|---|---|
| 状态 State | `new_state()` | 问题、检索结果、候选块、得分、答案、状态 |
| 节点 retrieve | `retrieve_node` | 把手册检索封装为可调用工具，返回相关文字 |
| 条件边 route | `route_condition` | 命中则走 generate；未命中走 no_answer；工具异常走 END |
| 节点 generate | `generate_node` | 问题 + 检索片段 → 生成器组织答案 |
| 节点 no_answer | `no_answer_node` | “未找到相关资料”的明确兜底提示 |

对应课程要求：
- “将手册检索封装为可调用的工具或节点” → `Retriever.retrieve`
- “对没有相关资料、工具执行失败等情况返回明确提示” → route + no_answer + 异常捕获

## 5. 本地模型推理（课程任务三）

`llm.py` 提供生成器抽象 `BaseLLM.generate(system, question, context)`：

- **`TransformersLLM`（默认）**：加载轻量本地模型（默认 Qwen2.5-1.5B-Instruct，
  可换 MiniMind / Qwen3-0.6B）。设备自动选择 **GPU(CUDA) 优先、CPU 回退**，
  模型进程内只加载一次，用 chat template 组织消息，遵循“依据资料回答、不臆造”约束。
- **`RuleBasedLLM`（回退）**：模型不可用时，把检索片段按来源整理输出，保证端到端可交互。

对应指导书要求：模型输入应包含用户问题和检索资料，输出围绕资料组织；
不应把文档未提供的参数或过程写成确定事实。

## 6. 图文界面（课程任务四）

`ui.py` 用 Gradio（“深海/虎鲸”暗色主题）：Chatbot 显示会话、Textbox 输入、
展示答案 + 来源（页码）+ **相关手册原图**。

图文关联：检索命中 chunk 携带「源文档文件名 + 页码」，`loader.render_page_cached`
把该页渲染为 PNG（带缓存）后交给 `gr.Gallery` 展示——图文关联在程序中完成，
不让模型生造本地图片路径（指导书任务要求）。

## 7. 检索进一步升级（可选）

对应《深入理解 AI Agent》3.2.4 的第三阶段：

- **重排序**：`BAAI/bge-reranker-v2-m3` 跨编码器精排（在 RRF 融合后的候选池上精排，可选）。

## 8. 评估（对应第 7 章）

`tests/test_pipeline.py` 用固定问题做端到端回归；生产版可补充
**recall@k / MRR / nDCG** 与“失败用例归因”，见书中表 3-3。
