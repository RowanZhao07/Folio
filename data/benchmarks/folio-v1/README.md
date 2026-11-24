# Folio 问答银标题库 v1

2026-10-26，从本地 16 份 PDF 的章节、原文和页面信息生成 **1234 道不同问题**：训练 864、验证 192、测试 178。另有 `challenge.json` 的 44 个诊断场景、48 轮问答，包含具体数值、条件、否定、资料不足和跨轮指代。

每条 JSONL 提供 `question`、`reference_answer`、`keywords`、`answer_direction`、来源 PDF、物理页码、类别、分组及标注来源。参考答案是删除独立数字行/页脚版权后的原文摘录，不是人工定稿答案；独立数字行也可能是步骤序号，核对时必须打开原页。

## 使用边界

- **银标，不是准确率金标准。** 自动章节边界可能包含相邻功能，关键词可能包含泛化词；表格、图标、跨型号适用性需原页复核。不得把关键词通过率写成回答正确率。
- 题库基于文档标题生成，语言分布较简单。当前测试是同一批手册的新主题页测试，不是新产品泛化测试；Ender 图文手册仅产生 2 道训练题，其余覆盖由诊断题补充。
- 同页、相邻四页块、重复标题及相同长句合并为不可拆分组，再按约 70/15/15 切分。冻结文件的 SHA256 在 `manifest.json`。已验证跨切分问题、完整答案、页面及组标识不重叠；不保证消除所有语义近重复。
- 手册作为外部知识可由三个切分共同检索；验证/测试**答案标签不参与梯度训练**。这与把测试答案放入训练集不同。
- `challenge.json` 的事实锚点经过原页文本核对，但包含历史题型与训练主题，属于诊断集，不是独立盲测。验收仍需用户侧独立出题和事实审阅。
- `quality_audit.json` 列出 49 道已识别需隔离题，剩余 1185 道仅表示通过启发式质量筛选，尚未人工验收。训练还须与真实检索候选对齐，不能把所有摘录直接当作最终回答训练。

## 重现

```powershell
.venv\Scripts\python.exe scripts/evaluate_benchmark.py --validate-only --output runtime/benchmark-v1/check
.venv\Scripts\python.exe scripts/evaluate_benchmark.py --split validation --output runtime/benchmark-v1/validation-base
.venv\Scripts\python.exe scripts/audit_benchmark.py
```

`scripts/build_benchmark.py` 用于下一版重建，需指定**新输出目录**；不要覆盖已用于训练或评估的冻结版本。训练命令、对照结果、限制及失败案例见 `docs/BENCHMARK_20261026.md`。
