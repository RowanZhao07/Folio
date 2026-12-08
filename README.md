# Folio

**All for 查清,越查越清!**

Folio 是一个可以对照原文的产品手册问答工具。问一句“外接麦克风还能降风噪吗”，可以读到结论，也可以点开引用，核对厂家写下这句话的那一页。

![Folio 对话首页，输入框左侧是运行状态和产品范围，右侧是模型和发送按钮](docs/images/folio-home.png)

**v0.11.0 · 手册对话与连续追问**　输入型号和问题即可开始。左下角可查看本机运行状态、指定产品；右下角可切换模型。点击 ↑ 发送，生成中同一按钮变为 ■。回答下方的建议会填入输入框，可以编辑后继续发送。

## 回答怎样生成

Folio 在 16 份产品手册中做关键词和向量检索。意图路由结合规则、BGE 向量原型、随仓库提供的六类分类头和本地生成模型。每轮形成一份任务计划，让检索、写作和校验使用同一组子问题与必答证据。

- **产品概述**优先读取每本手册的章节清单，按原页组织产品信息和主要功能。清单由程序提取，个别文档的封面或版权信息仍可能混入概述。
- **操作与故障**保留前提、步骤和引用。仅有一句改述与原文匹配较弱时，尝试局部修复并保留通过的句子。缺少必答步骤时整篇回退到手册原文。参数、否定、前提和顺序继续接受校验。
- **连续追问**使用会话中的型号和上一轮命中的手册章节。普通闲聊可以走日常对话；产品事实缺乏直接依据时，提示补充型号或资料。

## 固定题集评测

下表取自同一套 123 题、同一款 Qwen2.5-1.5B-Instruct 的 v2 和 v3 运行记录。它衡量这套回归题上的表现。多轮题使用预置历史，真实网页追问另行验证。[题集](data/benchmarks/retention-v1.jsonl) · [评测汇总](docs/evaluations/v011-retention.json)

| 指标 | v2 | v3 |
| --- | ---: | ---: |
| Recall@5 | 0.821 | 0.821 |
| 状态判对比例 | 0.959 | 0.984 |
| 草稿通过比例 | 0.626 | 0.634 |
| 手册原文回退比例 | 0.268 | 0.301 |
| Hard Violation（脚本代理指标） | 0.333 | 0.325 |
| P50 / P95 延迟 | 8.98 / 43.87 秒 | 7.69 / 46.14 秒 |

v3 将 4 道开放式问题归为日常对话，3 道进入了正确路由。“帮忙写一首关于相机的诗”仍被送入手册链路。5 道预置多轮题均回退到原文。Hard Violation 统计全部题目中“状态为 generated 且草稿未标记为通过”的比例，不能据此推算用户看到的答案有多少事实错误。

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

### 首次安装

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

也可以从模型页面的 **Files** 下载同名 GGUF 文件，放在 `Qwen3/` 下。安装运行库时若提示缺少 C++ 编译器，可按官方 Windows 安装说明准备编译工具，或采用下方的 1.5B 方案。[4B 量化文件](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/blob/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf) · [运行库安装说明](https://llama-cpp-python.readthedocs.io/en/latest/)

**改用 Qwen2.5-1.5B-Instruct** 时，保留上面的 BGE 和建库步骤。在同一 PowerShell 窗口下载学生基座、设置启动模型，再启动 Folio。首次准备两款模型后，可直接从输入框右下角切换。

```powershell
& $py -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-1.5B-Instruct')"
$env:FOLIO_MODEL_PATH = 'Qwen/Qwen2.5-1.5B-Instruct'
& $py -X utf8 scripts/launch_local.py
```

**MiniMind2** 可用 `& $py scripts/prepare_minimind.py` 下载到 `models/MiniMind2`。**Folio 自训的意图分类头**约 689 KiB，已随源码提供。它使用 BGE 问句向量辅助判断问题类型，下载项目后即可随检索模型一起使用。[分类头](models/intent-classifier.pt) · [分类头训练脚本](scripts/train_intent_classifier.py) · [本机使用说明](本机使用说明.md)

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
