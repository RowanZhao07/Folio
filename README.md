# Folio

**All for 查清,越查越清!**

Folio 是一个可以对照原文的产品手册问答工具。问一句“外接麦克风还能降风噪吗”，可以读到结论，也可以点开引用，核对厂家写下这句话的那一页。

![Folio 对话首页，输入框左侧是运行状态和产品范围，右侧是模型和发送按钮](docs/images/folio-home.png)

**v0.12.0 · 本地预热与连续对话**　输入型号和问题即可开始。左下角可查看本机运行状态、指定产品；右下角可切换模型。点击 ↑ 发送，生成中同一按钮变为 ■。回答下方的建议会填入输入框，可以编辑后继续发送。

## 回答怎样生成

Folio 在 16 份产品手册中做关键词和向量检索。意图路由结合规则、BGE 向量原型、随仓库提供的六类分类头和本地生成模型。每轮形成一份任务计划，让检索、写作和校验使用同一组子问题与必答证据。

- **产品概述**优先读取每本手册的章节清单，按原页组织产品信息和主要功能。14 份手册使用带页码的产品简介和功能条目，其余使用自动提取的清单。
- **操作与故障**保留前提、步骤和引用。仅有一句改述与原文匹配较弱时，尝试局部修复并保留通过的句子。缺少必答步骤时整篇回退到手册原文。参数、否定、前提和顺序继续接受校验。
- **连续追问**使用会话中的型号和上一轮命中的手册章节。问好、聊天或请它写首诗，都可以直接用日常对话。手册检索后仍缺少直接依据时，支持聊天的本地模型会转入「日常交流」，解释一般概念、建议核对资料，或追问一个具体细节。这类回答没有手册引用。
- **选定产品**后可以直接问“这是什么”“它有哪些功能”。Folio 会结合选定的型号检索手册。遇到表格条件无法对应的情况，会保留原页供核对。

## 固定题集评测

下表保留 v0.11.0 发布时的历史结果，取自同一套 123 题、同一款 Qwen2.5-1.5B-Instruct 的 v2 和 v3 运行记录。它衡量这套回归题上的表现。多轮题使用预置历史，真实网页追问另行验证。[题集](data/benchmarks/retention-v1.jsonl) · [评测汇总](docs/evaluations/v011-retention.json)

| 指标 | v2 | v3 |
| --- | ---: | ---: |
| Recall@5 | 0.821 | 0.821 |
| 状态判对比例 | 0.959 | 0.984 |
| 草稿通过比例 | 0.626 | 0.634 |
| 手册原文回退比例 | 0.268 | 0.301 |
| Hard Violation（脚本代理指标） | 0.333 | 0.325 |
| P50 / P95 延迟 | 8.98 / 43.87 秒 | 7.69 / 46.14 秒 |

v3 将 4 道开放式问题归为日常对话，3 道进入了正确路由。“帮忙写一首关于相机的诗”在这次历史评测中被送入手册链路。v0.12.0 已对该问法单独验证，能直接进入日常交流。5 道预置多轮题均回退到原文。Hard Violation 统计全部题目中“状态为 generated 且草稿未标记为通过”的比例，不能据此推算用户看到的答案有多少事实错误。

### 产品范围与答非所问（product-v2，34 题）

这套专项题集检查产品概述引用的手册、选定型号与问题冲突时的澄清，以及回答或追问中是否出现版权、目录等预设关键词。问句多使用手册名称，评测范围限于这组问法。[34 道题](data/benchmarks/product-v2.jsonl) · [评测结果](docs/evaluations/v012-product-v2.json) · [评测脚本](scripts/evaluate_product_v2.py)

本次使用 Qwen2.5-1.5B-Instruct。12/12 道概述题引用了预期手册，8/8 道跨产品题和 8/8 道无产品泛问都触发澄清。34 道回答及其追问建议中，预设的版权和不当追问关键词均命中 0 次。

例如，选中 A 手册后在问题里明确点名 B，Folio 会先澄清；直接问“怎么设置”也会提示补充产品。概述使用手册清单里的简介和功能条目，引用指向相应页。追问建议从功能条目生成。[产品简介](data/manifests/curated.json) · [功能和页码](data/manifests/curated_capabilities.json)

## 从一个问题开始

> Osmo Action 5 Pro 使用外接麦克风时，降风噪还有效吗？

**使用外接麦克风时，降风噪功能不再生效。** 《Osmo Action 5 Pro 用户手册》第 21 页说明，相机通过算法降低的是内置麦克风拾取的风噪。接着问“那它降低的是哪个麦克风的风噪？”，可以沿用同一产品继续查。[查看手册原页](data/manuals/大疆_Osmo_Action_5_Pro.pdf#page=21)

| 我想做什么 | 在 Folio 里怎么做 |
| --- | --- |
| 查某款产品的用法 | 在「对话」里直接写型号和问题，也可以打开「知识库」，搜索型号后点「询问这份手册」。 |
| 自己核对一句原文 | 点开回答里的引用编号或「依据」面板看相关段落和页码；有对应操作配图时还可以放大查看。 |
| 接着上次的问题问 | 点击左上角「Folio」打开历史记录，选中标题即可继续追问。重新打开网页时会进入新对话。 |
| 看回答是怎么找到的 | 展开「执行记录」查看检索词、文件和页码，或在工作台收藏需要再读的依据。 |

回答里的编号可以打开对应原页。工作台保留每轮的任务记录，便于回查检索和校验过程。[手册目录](data/manuals/) · [检索与编排设计](docs/ARCHITECTURE.md) · [配图关联方式](docs/FIGURES.md)

## 启动 Folio

在已经准备好环境、模型和索引的 Windows 电脑上，双击 [Start-Folio.cmd](Start-Folio.cmd)。启动器会打开新对话页，默认地址为 `http://127.0.0.1:7860/#chat`。如果端口已被占用，实际端口记录在 `runtime/server.port`。使用完毕可双击 [Stop-Folio.cmd](Stop-Folio.cmd) 释放模型占用的资源。

### 预热与启动耗时

启动器在本机服务响应后打开浏览器。知识库准备好后可以先发送问题，页面提示预热中的问题会排队。生成模型、BGE 首次编码及本地意图分类头的加载结束后，服务开始处理队列。输入框左下角的运行状态可查看模型和检索方式。

默认的 Qwen3 GGUF 由 llama.cpp 加载并实际运行一次短输入。启动器同时准备手册索引，复用已有的规划器缓存。关闭启动窗口后，服务继续驻留，再次双击会复用已加载的模型。双击 `Stop-Folio.cmd` 可释放资源。

`/api/health` 的 `startup_ms` 统计服务内初始化耗时，`warmup` 记录各模型的耗时。首次构建缓存、磁盘缓存状态和本机硬件都会影响时间。

本机一次停服后重启实测（Windows、CPU、Qwen3-4B Q4_K_M、ONNX BGE、已有索引和缓存），从运行 CMD 到首页可访问为 **3.96 秒**，到模型与混合检索均就绪为 **16.74 秒**。其中生成模型耗时 12.90 秒，BGE 2.15 秒，意图分类头 0.34 秒，三项并行执行。此记录不含模型下载、建库和用户提问后的生成时间。

### 首次安装

队友第一次使用时，请先克隆仓库或把 Release 的源码 ZIP **完整解压**。每份源码都需要在自己的目录创建 `.venv`、安装依赖、准备模型并建立索引。Git 仓库包含 16 份手册和意图分类头。虚拟环境和生成的索引保存在各自的电脑上。

新版启动器发现缺少项目 Python 时，会尝试复用现有环境（可用 `FOLIO_VENV` 指定虚拟环境目录），或创建 `.venv` 并安装基础依赖。首次完整运行还需安装以下模型依赖、下载权重并建立索引。已解压 ZIP 的读者，直接在包含 `Start-Folio.cmd` 的目录打开 PowerShell；已经有 `.venv` 时，从设置 `$py` 的那行开始。

在 Windows PowerShell 中使用 Python 3.10 或更高版本。以下示例安装 CPU 版 PyTorch。使用 NVIDIA GPU 时，请按驱动版本选择对应的 CUDA 构建。

```powershell
git clone https://github.com/RowanZhao07/Folio.git
cd Folio
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install torch --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -e '.[dense,llm,ocr,test]'
```

### 下载模型，建立索引

**默认的 4B 模型只需下载一个文件，约 2.50 GB。** 在仓库根目录继续执行下面的 PowerShell 命令。第一行安装读取 GGUF 文件的运行库，第二行将指定量化文件放进 Folio 会查找的 `Qwen3` 文件夹。第三行下载中文检索模型 BGE，用于找到相关手册段落。

```powershell
& $py -m pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
& $py -c "from huggingface_hub import hf_hub_download; hf_hub_download('unsloth/Qwen3-4B-Instruct-2507-GGUF', 'Qwen3-4B-Instruct-2507-Q4_K_M.gguf', local_dir='Qwen3')"
& $py -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-small-zh-v1.5')"
& $py -X utf8 scripts/build_index.py --dense --output index/folio-v7
& $py -X utf8 scripts/launch_local.py
```

已有 BGE 和索引的电脑，可以另下载约 95 MB 的 FP32 ONNX 编码器，加快语义检索预热。在仓库根目录运行下面两行，完成后双击 `Stop-Folio.cmd`，再双击 `Start-Folio.cmd`。启动时会自动从本地读取权重，沿用原有向量索引。

```powershell
& $py -m pip install onnxruntime
& $py -c "from huggingface_hub import hf_hub_download; hf_hub_download('Xenova/bge-small-zh-v1.5', 'onnx/model.onnx', revision='75c43b069aac4d136ba6bc1122f995fedcfd2781', local_dir='models/bge-small-zh-v1.5-onnx')"
```

也可以从模型页面的 **Files** 下载同名 GGUF 文件，放在 `Qwen3/` 下。安装运行库时若提示缺少 C++ 编译器，可按官方 Windows 安装说明准备编译工具，或采用下方的 1.5B 方案。[4B 量化文件](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/blob/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf) · [运行库安装说明](https://llama-cpp-python.readthedocs.io/en/latest/)

**改用 Qwen2.5-1.5B-Instruct** 时，保留上面的 BGE 和建库步骤。在同一 PowerShell 窗口下载学生基座、设置启动模型，再启动 Folio。首次准备两款模型后，可直接从输入框右下角切换。

```powershell
& $py -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-1.5B-Instruct')"
$env:FOLIO_MODEL_PATH = 'Qwen/Qwen2.5-1.5B-Instruct'
& $py -X utf8 scripts/launch_local.py
```

**MiniMind2** 可用 `& $py scripts/prepare_minimind.py` 下载到 `models/MiniMind2`。

**Folio 自训的意图分类头**随源码提供。[训练权重](models/intent-classifier.pt)与[轻量推理文件](models/intent-classifier.npz)各约 690 KiB。启动时先核对训练权重的 SHA-256，匹配后用 NumPy 推理，省去单独为分类头加载 PyTorch 的开销。重新运行[训练脚本](scripts/train_intent_classifier.py)会同时更新两个文件。在固定题集的 123 条问句向量上，两种实现预测的类别完全一致。此项只验证推理实现的一致性。[本机使用说明](本机使用说明.md)

## 验证与项目文件

运行 `& $py -m pytest -q` 可执行常规回归测试。已准备本地模型和索引时，将 `FOLIO_MODEL_TESTS` 设为 `1` 可一并运行混合检索和模型生成测试。服务启动后，可运行以下命令，将逐题验收结果写入新的目录。

```powershell
& $py -X utf8 scripts/evaluate_platform.py --output-dir runtime/acceptance-01
```

2026 年 11 月 24 日的 v0.8 验收记录包含 148 次通过的检查，覆盖多轮追问、资料不足、配图核对和课程题目。逐题答案、引用页码与当时使用的模型可在报告中核查。[验收报告](docs/PLATFORM_20261124.md)　[验收汇总](docs/evaluations/20261124/release/summary.json)

自然语言回答与口语问法专项检查可运行 `& $py -X utf8 scripts/evaluate_generation.py --output runtime/generation-check.json`。结果分别记录模型整理、原文降级、引用和配图；固定题的关键词检查不代表通用准确率。

| 目录 | 内容 |
| --- | --- |
| [src/](src/) 与 [web/](web/) | 手册处理、检索、对话编排和网页界面 |
| [scripts/](scripts/) 与 [tests/](tests/) | 安装自检、模型准备、建库和回归测试 |
| [data/manuals/](data/manuals/) 与 [course_docs/](course_docs/) | 产品手册原件和课程材料 |
| [docs/](docs/) | 架构、配图规则、评测方法和历史记录 |

通用模型权重、可重建索引和个人会话数据库分别保存在本机的模型缓存、`index/` 和 `runtime/`。完整目录说明见[文件与版本控制范围](docs/PROJECT_LAYOUT.md)。
