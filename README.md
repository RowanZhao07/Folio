# <img src="web/assets/folio-logo.png" width="42" alt=""> Folio · 本地产品手册助手

Folio 可以回答具体型号的使用问题，并让读者回到手册原页核对答案。它面向本机单用户，提供中文问答网页、可切换的 Qwen 和 MiniMind2，以及能在服务中断后继续执行的任务工作台。本仓库包含课程使用的 16 份产品手册、源码和验收用例。模型权重与检索索引在使用者的电脑上准备。

例如，问“Osmo Action 5 Pro 使用外接麦克风时，降风噪功能还会生效吗？”，Folio 会直接给出 **“当使用外接麦克风时，降风噪功能不再生效。”** 点击引用即可核对《Osmo Action 5 Pro 用户手册》第 21 页。同一会话可以继续追问，也可以指定另一款产品。

![Folio 运行工作台，展示任务、实际模型、耗时与手册来源](docs/evaluations/20261124/workbench.jpg)

## 从提问到核对原文

| 入口 | 适合做什么 |
| --- | --- |
| 智能回答 | 选择 Qwen 或 MiniMind2。手册问题先识别产品范围，再检索章节，由模型选择有依据的原文。回答保留关键条件、例外和引用编号。型号有歧义时会追问，证据不足时会说明。 |
| 只查手册 | 直接查看检索到的原文和页码，适合核对规格、独立阅读操作步骤，或在未准备生成模型时使用。 |
| 引用与配图 | 从引用打开手册原页。操作步骤有匹配的局部图时，可以放大、拖动并查看它在 PDF 中的位置。例如 USB 接线步骤会显示相机、线缆与电脑的完整接线图。 |
| 日常交流 | 招呼、答辩紧张或出行问题走单独的对话分支。路线问题可提供地图入口，已给距离和速度时可计算步行时间。本地模型无法核实实时天气或交通，生成结果未通过检查时，界面会标明“简短提示”。 |

检索结合 BM25 关键词、BGE 中文向量和排名融合。候选原文按章节和问题压缩，尽量保留否定、数量单位和操作前提。证据不足时，流程可以调整查询再检索一次。回答中的引用绑定到实际使用的文件和页码，配图还会校验源 PDF 指纹。可以从这里查看[检索与编排设计](docs/ARCHITECTURE.md)及[配图关联规则](docs/FIGURES.md)。

## 运行工作台

提交问题后，Folio 将提问与任务一起写入 SQLite。同一请求重复提交会返回原任务。关闭网页会断开进度订阅，后台仍可继续处理；重新打开对话即可接回。需要中止任务时，点击“停止生成”。

工作台显示每一轮实际使用的模型、工具、文件、页码、尝试次数、耗时和可获得的 token 用量。聊天中的执行记录在首段回答出现后收起，随时可以展开。服务重启后从最近完成的节点继续，正在执行的节点可能重新运行。最后一轮失败或已停止时，可以从工作台重试。

会话保存当前产品和追问上下文。“收藏依据”可跨会话保存原文与页码，永久移除收藏需要确认。可选的本机只读 MCP 接口向客户端提供手册枚举和搜索，默认关闭。权限、操作审计与部署边界见[架构说明](docs/ARCHITECTURE.md)。

## 启动

**已准备好环境、模型和索引的 Windows 电脑**，双击 [Start-Folio.cmd](Start-Folio.cmd)，或在项目根目录运行以下命令。

```powershell
.\.venv\Scripts\python.exe scripts/launch_local.py
```

启动器预热模型并打开浏览器，默认端口为 7860。端口已占用时会选择可用端口，实际端口记录在 `runtime/server.port`。点击侧栏“工作台”查看任务。停止本项目服务可用 [Stop-Folio.cmd](Stop-Folio.cmd)。

## 新环境安装与建库

以下命令使用 Windows PowerShell 和 Python 3.10 或更高版本。先克隆项目并创建虚拟环境。

```powershell
git clone https://github.com/RowanZhao07/Folio.git
cd Folio
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
```

按设备安装 PyTorch。下面是 CPU 安装示例；需要 GPU 加速时，在同一虚拟环境中安装与本机 NVIDIA 驱动兼容的 CUDA 版 PyTorch。随后安装检索、模型、OCR 和测试依赖。

```powershell
& $py -m pip install torch --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -e '.[dense,llm,ocr,test]'
```

首次联网准备 Qwen 与 BGE。如需使用两个模型或复跑完整验收，同时准备 MiniMind2。正常问答使用本地权重。已有 Qwen 权重时可将 `FOLIO_MODEL_PATH` 指向模型目录。

```powershell
& $py -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-1.5B-Instruct'); snapshot_download('BAAI/bge-small-zh-v1.5')"
& $py scripts/prepare_minimind.py
& $py scripts/prepare_minimind.py --verify-only
```

使用仓库中的手册建立索引，完成后启动网页。建库会读取 PDF、对需要的页面做 OCR、切分段落，并生成检索索引和配图目录。替换手册后需要重建；可以使用 `FOLIO_INDEX_DIR` 指定其他已构建的索引目录。

```powershell
& $py -X utf8 scripts/build_index.py --dense --output index/folio-v6
& $py -X utf8 scripts/launch_local.py
```

已有索引、只需要原文检索时，可用 `scripts/run_ui.py --evidence-only` 启动。稀疏检索对照入口为 `--sparse`，历史课程 Gradio 界面入口为 `--legacy`。更多配置和维护操作见[本机使用说明](本机使用说明.md)。

## v0.8 验收与复现

2026 年 11 月 24 日的本机记录为 **319 项 pytest 通过，148 次 HTTP 验收通过**。HTTP 验收包含以下六组。同一题在两个模型上运行时分别计数。这些公开用例用于开发回归；不同硬件、缓存和模型会影响延迟。

| 验收组 | 通过 | 核查内容 |
| --- | ---: | --- |
| 原始问题及改写 | 10/10 | 处理连续输入、同义说法、否定条件与资料不足 |
| 新增手册追问 | 10/10 | Qwen 和 MiniMind2 各 5 轮，核对事实、页码与配图 |
| 已有多轮手册回归 | 50/50 | 两个模型各 25 轮，核对产品切换、引用和配图 ID |
| 日常交流 | 30/30 | 检查路由、上下文和输出约束，其中 15 轮采用模型原答，15 轮采用简短提示 |
| 已审阅配图 | 8/8 | 核对原 PDF 指纹、页面与最终返回的图片字节 |
| 课程验收 | 40/40 | 包含操作问答、追问、产品切换和范围边界 |

要单独验证任务恢复，可运行故障测试。完整验收需要先启动当前源码对应的服务并准备好两个模型，输出目录应为空，以便保留每次运行的原始记录。

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_run_platform.py
.\.venv\Scripts\python.exe -X utf8 scripts/evaluate_platform.py --output-dir runtime/acceptance-01
```

[完整验收报告](docs/PLATFORM_20261124.md) · [机器可读汇总](docs/evaluations/20261124/release/summary.json) · [历史训练与基准实验](docs/BENCHMARK_20261026.md)

## 仓库导航

| 路径 | 内容 |
| --- | --- |
| [src/](src/) | 文档处理、检索、模型、任务编排、持久化与 HTTP 服务 |
| [web/](web/) | 聊天、手册浏览、任务时间线和收藏审批的原生网页界面 |
| [scripts/](scripts/) 与 [tests/](tests/) | 安装自检、模型准备、建库、验收入口及测试用例 |
| [data/manuals/](data/manuals/) 与 [course_docs/](course_docs/) | 产品手册原件与课程任务材料 |
| [docs/](docs/) | 架构、操作指南、分版本的评测记录及原始证据 |

本机会话数据库位于 `runtime/conversations.sqlite3`。日常对话、模型权重、可重建索引与临时文件均留在本机。提交范围见[文件目录说明](docs/PROJECT_LAYOUT.md)。
