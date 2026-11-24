# Folio 更新、题库、GPU 微调与实测报告

日期：2026-10-26。结论：队友更新已同步、索引已重建；已生成 1234 道有原文和关键词方向的银标题并完成验证/测试；CUDA LoRA 试验完成，**暂不替换默认模型**。当前工作流能改善纯 BM25，但尚无充分证据证明其在新问题上明显优于简单混合检索；条件完整性、适用性和标注质量是优先问题。

## 更新了什么

本地从 `b7821f3` 快进到队友的 `187dca3f97bf29cb680ac2239222a623c9904bab`，保留原提交作者；origin 已改为 `https://github.com/RowanZhao07/Folio.git`。队友本次提交涉及 49 个文件，增加 4531 行、删除 202 行。

|改进|解决的问题/边界|
|---|---|
|使用 BGE tokenizer 按 512 token 上限切分|避免中文字符数不等于 token 数导致嵌入截断；本次实建最大块 512 token。|
|混合页/轮廓字 OCR、版面顺序、带源 SHA 的文字校正|改善文字漏识别、顺序错乱；图标语义和表格关系尚未全部解决。|
|正值 BM25 IDF、混合检索、章节与原子证据规划|改善小知识库排序、标题定位和跨段操作证据。|
|开启/关闭、否定、参数、数值和多子问处理|减少答错方向或混入相邻操作；仍有复杂条件漏答。|
|小模型输出证据 ID，程序拼接原文、补步骤与条件|抑制自由生成和伪造引用；原文忠实不代表适用或完整。|
|最终来源过滤、局部配图、原页入口|来源与实际回答匹配，操作图片更聚焦。|
|源文件指纹校验、启动/停止/安装检查|能检测源 PDF 改动并显示准备/失败状态。|

本机原先是 schema 4 的 2306 块；保留旧索引后在 `index/folio-v6` 重建，得到 **16 份手册、4673 块、2447 个图文资源条目**。图文条目数不是人工核实的独立语义图片数。

本轮另外修复启动器强制覆盖正常 Hugging Face 缓存路径、安装检查硬编码模型目录的问题；现在尊重已有 `HF_HOME` / `FOLIO_MODEL_PATH`，支持完整的单文件/分片权重校验。抽出统一 selector prompt 供推理与训练共用，保持原推理提示内容一致。本轮没有修改证据规划/回答规则来追逐测试分数。

## 题库与实验设计

题库见 [`data/benchmarks/folio-v1`](../data/benchmarks/folio-v1/README.md)。

|切分|冻结原始银标题|启发式隔离|其余待复核题|
|---|---:|---:|---:|
|训练|864|36|828|
|验证|192|9|183|
|测试|178|4|174|
|合计|1234|49|1185|

每题包含问题、原文参考答案、关键词组、答案方向、来源 PDF/物理页码、类别、分组及来源标记。题目从文档标题和段落生成；**不是由当前 Agent 的回答反推答案**。同页、相邻四页块、重复标题和相同长句合并后分组切分；SHA256 冻结，跨集合问题、完整答案、页面、组 ID 检查通过。删除独立数字行和版权行后，全部参考摘录能与源页对应。

仍有相邻主题混入、缺图标、泛化关键词和不自然题干；自动筛选通过不等于人工认可。训练过程对既定问题做真实候选对齐，最后只有 475 条训练轨迹可用，包含少量“支持候选被移除”的负例。候选集缺答案不等于整个知识库无答案。验证轨迹 100 条，2 条因超过 1600 token 未参与验证损失；完整 selector 推理评价仍用了 100 条。

另有 44 场景/48 轮诊断题，覆盖 16 份手册的数值、条件、否定、拒答与多轮切换。该集合含训练主题和历史题型，不能视为独立金标或盲测。独立人工金标仍缺，当前结果不得写成“准确率”。

对照使用相同知识库和已知产品范围，比较：BM25 top-1 原文、混合检索 top-1 原文、完整规则证据流程、基础模型 Agent、LoRA Agent。前两者使用原始问题，Agent 还会做产品词剥离/问题处理，因此是整套流程对照，不是严格相同查询的检索器消融。验证与测试均清检索缓存并预热；模型评估依次运行，未同时争用 GPU。基准计时是进程内推理，不包含浏览器网络和页面渲染。

“严格代理通过”定义为：生成成功、全部参考关键词命中、至少一个指定原页命中、引用编号有效。另记录关键词召回、原文 3-gram、长度、状态与耗时。该定义**不能判断否定逻辑、型号适用性或答案是否覆盖所有子问**。

## 完整验证和封存测试

|方案|验证通过/192|测试通过/178|测试关键词召回|测试 P95|
|---|---:|---:|---:|---:|
|BM25 top-1|54（28.1%）|62（34.8%）|40.4%|0.7 ms|
|混合检索 top-1|81（42.2%）|89（50.0%）|57.6%|12.3 ms|
|规则证据流程|100（52.1%）|80（44.9%）|68.2%|43.8 ms|
|基础模型 Agent|103（53.6%）|90（50.6%）|72.9%|584.6 ms|
|LoRA Agent|112（58.3%）|92（51.7%）|72.7%|1298.1 ms|

按不可拆分主题组做 4000 次配对 bootstrap；测试集有 51 组。95% 区间单位均为百分点：

- 基础 Agent − BM25：+15.7，区间 **[+1.9, +29.5]**。
- 基础 Agent − 混合 top-1：+0.6，区间 **[−12.6, +13.5]**，未证实优势。
- 基础 Agent − 规则证据：+5.6，区间 **[+1.7, +9.9]**；验证集仅 +1.6，区间跨 0，表现受题分布影响。
- LoRA − 基础 Agent：验证 +4.7，[+2.1,+7.6]；测试只有 **+1.1，[0,+2.9]**。

按训练前确定的启发式筛掉质量问题后，测试 174 题的通过数为 BM25 62、混合 89、规则 77、基础 Agent 87、LoRA 89；结论仍不支持默认采用 LoRA。区间只刻画题组采样不确定性，不能弥补银标偏差。

这些结果支持“结构化取证有价值”，但**不支持‘现在的 Agent 已能普遍显著改善回答’**。同一代理指标的低分也可能来自合理简答或关键词问题。必须结合下面的具体回答核对。

## GPU 训练实际结果与采用决定

- GPU：RTX 4060 Laptop 8GB；Python 3.13.9、torch 2.11.0+cu128、Transformers 5.20.2、PEFT 0.21.0。
- 基座：Qwen2.5-1.5B-Instruct；BF16 LoRA，`q_proj/v_proj`，rank 8、alpha 16，1,089,536 可训练参数。
- 475 条训练轨迹；batch 1、累积 8、学习率 1e-4、最多 1600 token、仅答案 ID 计入 loss，过长样本跳过而非截断。
- 2 轮、120 步，**258.9 秒**，峰值分配 **5.42 GiB**。验证 CE 从 0.6069→0.2229→0.2001，按验证选 epoch 2。
- 100 条 selector 弱标签验证：精确 ID 集 23→54/100，宏 F1 0.651→0.847；这是候选选择组件指标，不是问答准确率。
- 首次试验发现 GT4 通用防水表适用性不明后已停止，记录为 `invalidated_data_audit`；排除有关样本后重训为 `folio-selector-v2`。

测试前已固定候选和采用门槛：测试增益区间下界大于 0、旧回归/边界不退化、无未解决适用性问题、P95 不超过基础版 1.5 倍。v2 测试增益不稳定，P95 约 **2.22 倍**，旧保留题与诊断题各有一轮回退，未通过门槛。**默认仍使用基础模型；adapter 仅保存供研究与复核。** 没有继续用测试结果调参，也没有执行 RL。

权重在 `models/folio-selector-v2/best`，训练日志在 `runtime/selector-training-v2.log`；两者是本机产物，不纳入 Git。可归档的小体积训练元数据见 [training.json](evaluations/20261026/training.json)，包括数据 hash、loss、显存与采用状态。LoRA 的机制参考 [Hugging Face PEFT 官方文档](https://huggingface.co/docs/peft/v0.21.0/package_reference/lora)。

本次 adapter 以未合并 PEFT 模式推理，延迟包含额外开销；不能据此推断合并权重后仍为同一速度。即使以后消除这部分开销，本次测试增益与旧题回退仍不足以通过采用门槛。

## 回归、服务与事实核对

|已公开题集|基础版|LoRA|性质|
|---|---:|---:|---|
|旧回归|47/47|47/47|公开回归|
|v0.5 保留题|20/20|19/20|已被揭示、不是新盲测|
|课程验收|40/40|40/40|公开回归|
|v0.6 保留题|20/20|20/20|已公开|
|用户 20 组题的文字检查|24/24|24/24|24 轮、有重叠|
|新增诊断题原始规则|32/48|31/48|自编诊断、含评分误报|

不同集合存在重叠，不合并成“199 道独立测试”。历史 `twenty_cases` 使用单数 `status/source/page`，初次通用评分器未兼容，曾得到 22/24；已修正评分器并对**同一保存答案**重评分为 24/24，未修改答案或预期。

真实 HTTP/SSE 基础版另跑队友原脚本：**20/20 组、24/24 轮**，22 次本地模型回答、0 次原文降级，另两次正确澄清/拒答；PDF hash、原页 PNG、图文关联、会话持久化和临时会话清理均按原脚本检查。6 组专门配图测试 **6/6**。服务为 `http://127.0.0.1:7860`，CUDA、混合检索、LangGraph、模型/图目录均 ready。

自动测试：本次开始时 101 项通过；新增训练 mask、评分契约、模型缓存等检查后 **107 项通过，2 项可选集成测试未运行**。1234 条冻结数据另通过完整校验。真实模型与 HTTP 测试已另外执行。安装检查全部通过。

对测试的两条代理增益题和固定随机种子的 8 条其他题进行了源文本复核，见 [answer-review.json](evaluations/20261026/answer-review.json)。这是 Codex 审阅，不是独立人工准确率审核。重要例子：

- “添加和管理重要日卡片”：两版只答管理，**关键词检查却通过**。
- “生命体滞留监测怎么操作”：只给概述，漏开关路径与激活条件。
- “重启 ADS”：漏等待一分钟及重启期间 ADS 功能不可用；参考关键词还包含印刷页码 `147`，说明标签也需修。
- “我的机器上周扫了多少面积”：返回局部清扫范围，未说明静态手册无法读取个人历史数据。
- LoRA 的路由器追问回退：重置后是否还可直接上网，应说明配置重置后需重新配置，模型却只给两类上网设置介绍。
- 诊断题也有误报：G1 第 17 页与预设第 14 页有相同急停说明；“晾晒到干透”被只认“晒干”的关键词误判；RCTA 第 173 页已有足够证据，规则却只接受 174 页。详见 [challenge-review.json](evaluations/20261026/challenge-review.json)。

## 复现入口

```powershell
# 已冻结题库校验、评估；已有结果目录可按相同配置续跑，配置变化会拒绝混入
.venv\Scripts\python.exe scripts/evaluate_benchmark.py --validate-only --output runtime/benchmark-v1/check
.venv\Scripts\python.exe scripts/evaluate_benchmark.py --split validation --output runtime/benchmark-v1/validation-base
.venv\Scripts\python.exe scripts/evaluate_benchmark.py --split test --output runtime/benchmark-v1/test-base
.venv\Scripts\python.exe scripts/evaluate_benchmark.py --split test --arms agent --adapter models/folio-selector-v2/best --output runtime/benchmark-v1/test-lora
.venv\Scripts\python.exe scripts/audit_benchmark.py

# 仅在重做实验时使用新输出目录；不要覆盖已完成训练记录
.venv\Scripts\python.exe -m pip install -e '.[training]'
.venv\Scripts\python.exe scripts/evaluate_benchmark.py --split train --arms evidence --output runtime/benchmark-v1/train-traces
.venv\Scripts\python.exe scripts/train_selector.py prepare --output runtime/benchmark-v1/selector-data-v2
.venv\Scripts\python.exe scripts/train_selector.py train --data runtime/benchmark-v1/selector-data-v2 --output models/folio-selector-next

# 服务端检查
.venv\Scripts\python.exe scripts/launch_local.py --no-browser
.venv\Scripts\python.exe scripts/evaluate_twenty.py --output runtime/http-twenty-next
.venv\Scripts\python.exe scripts/evaluate_figures.py
```

做进程内模型评估/训练前用 `scripts/stop_local.py` 停止服务，防止重复加载争用显存。数据准备只读 train/validation；完整 test 文件只用于最终测量。下一轮调参需要另封存新金标，不能继续把本轮已查看的测试当盲测。

全量回答、候选单位、来源、延迟及 freeze 文件保存在 `runtime/benchmark-v1/`；紧凑结果与版本 hash 已归档到 [evaluations/20261026](evaluations/20261026/)。逐章架构问题与验收建议见 [手册审计](AGENT_AUDIT_20261026.md)。
