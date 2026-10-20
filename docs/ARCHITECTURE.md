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

1. **加载**（`loader.py`）：PyMuPDF 提取逐页文本，记录页码与图片数；
   无文字层的 PDF（扫描件/转曲）记录警告，交由 OCR 步骤处理。
2. **分词 / tokenization**（`tokenizer.py`）：jieba 中文分词 + 停用词过滤 +
   token 数估算。这是稀疏检索（BM25）的前提。
3. **切分**（`chunker.py`）：结构感知切分——先按章节标题（第 N 章 / N.N 编号）分节，
   再按句子打包成目标长度（默认 500 字符、重叠 80 字符），保留源文档/页码/章节元数据。
4. **索引**（`indexer.py`）：从零实现 BM25，构建倒排索引 `term -> [(doc_id, tf)]`，
   计算 IDF 与平均文档长度；`pickle` 持久化到 `index/bm25_index.pkl`。

## 3. Agent 链路（课程任务二）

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

## 4. 本地模型推理（课程任务三）

`llm.py` 提供生成器抽象 `BaseLLM.generate(system, question, context)`：

- **v1 `RuleBasedLLM`**：规则式答案组装（默认）。把检索片段按来源整理输出，
  无外部模型即可端到端交互，用于验证检索链路。
- **v2 `TransformersLLM`**：加载本地 MiniMind / Qwen3-0.6B，进程内只加载一次，
  用「任务说明 + 问题 + 检索资料」的提示词生成，遵循“依据资料回答、不臆造”约束。

## 5. 图文界面（课程任务四）

`ui.py` 用 Gradio：Chatbot 显示会话、Textbox 输入、展示答案与来源（页码）。
图片关联为 v2 升级（`loader.render_page_to_png` 已预留页面渲染能力）。

## 6. 检索升级路线（v2）

对应《深入理解 AI Agent》3.2.2–3.2.4：

- **稠密检索**：`BAAI/bge-small-zh-v1.5` 嵌入 + Chroma/FAISS（余弦相似度）。
- **混合检索**：BM25 与稠密两路结果用 **RRF**（k=60）融合。
- **重排序**：`BAAI/bge-reranker-v2-m3` 跨编码器精排（可选）。

## 7. 评估（对应第 7 章）

`tests/test_pipeline.py` 用固定问题做端到端回归；生产版可补充
**recall@k / MRR / nDCG** 与“失败用例归因”，见书中表 3-3。
