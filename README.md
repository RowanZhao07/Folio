# Folio

**All for 查清,越查越清!**

Folio 是一个可以对照原文的产品手册问答工具。问一句“外接麦克风还能降风噪吗”，可以读到结论，也可以点开引用，核对厂家写下这句话的那一页。

![Folio v0.9.0 新对话首页，顶部是对话、知识库和工作台，下方是三款产品的提问示例和输入框](docs/images/folio-home.png)

在 **v0.9.0**，对话、知识库和工作台都可以从顶部导航进入。横屏显示涂鸦人物背景，竖屏显示海面背景。手册卡片与输入框采用磨砂玻璃效果，窄屏上可以左右滑动首页的示例问题。[查看本次发布](https://github.com/RowanZhao07/Folio/releases/tag/v0.9.0)

**v0.10.0** 更新：新增意图路由（正则 → BGE 向量原型 → 本地模型兜底）与低置信样本回流；模型菜单收敛为三种本机模型（Qwen3-4B-Instruct-2507 / Qwen2.5-1.5B-Instruct / MiniMind2），移除 API 与微调别名；核对未通过时直接展示手册原文，不再追加警告；没有产品名或只说“这玩意儿”时先列出手册请用户确认。

## 从一个问题开始

> Osmo Action 5 Pro 使用外接麦克风时，降风噪还有效吗？

**使用外接麦克风时，降风噪功能不再生效。** 《Osmo Action 5 Pro 用户手册》第 21 页说明，相机通过算法降低的是内置麦克风拾取的风噪。接着问“那它降低的是哪个麦克风的风噪？”，可以沿用同一产品继续查。[查看手册原页](data/manuals/大疆_Osmo_Action_5_Pro.pdf#page=21)

| 我想做什么 | 在 Folio 里怎么做 |
| --- | --- |
| 查某款产品的用法 | 在「对话」里直接写型号和问题，也可以打开「知识库」，搜索型号后点「询问这份手册」。 |
| 自己核对一句原文 | 点开回答里的引用编号或「依据」面板看相关段落和页码；有对应操作配图时还可以放大查看。 |
| 接着上次的问题问 | 点击左上角「Folio」打开历史记录，选中标题即可继续追问。重新打开网页时会进入新对话。 |
| 看回答是怎么找到的 | 展开「执行记录」查看检索词、文件和页码，或在工作台收藏需要再读的依据。 |

「智能回答」依据手册组织自然语言，可以合并和改述，同时保留操作条件、参数及引用；核对完成后显示正文。核对未通过时直接展示相关手册原文——原文本身就是一种合规回答，不再额外追加“整理未通过”之类的警告。改述后的配图继续关联到实际采用的原文步骤。

仓库附有 16 份产品手册，涵盖相机、无人机、智能手表、扫地机器人等设备。检索结合 BM25 关键词和 BGE 中文向量，并按章节组织候选原文。回答中的引用关联到具体文件和 PDF 页码。模型菜单只保留三种本机模型：**Qwen3-4B-Instruct-2507 (Q4_K_M)**（默认，GGUF）、**Qwen2.5-1.5B-Instruct**、**MiniMind2 (104M)**；不再提供 API 模型或微调别名。提问会先经过意图路由（正则 → BGE 向量原型 → 本地模型兜底），再按“介绍/操作/参数/故障/是否”选择回答方式；没有产品名或只说“这玩意儿”时，会直接列出可选手册请你确认，而不是猜。[手册目录](data/manuals/)　[检索与编排设计](docs/ARCHITECTURE.md)　[配图关联方式](docs/FIGURES.md)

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

首次运行需下载 Qwen 和 BGE，然后为仓库中的 PDF 建立索引。建库会提取文字，对需要的页面执行 OCR，并生成检索索引和配图目录。

```powershell
& $py -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-1.5B-Instruct'); snapshot_download('BAAI/bge-small-zh-v1.5')"
& $py -X utf8 scripts/build_index.py --dense --output index/folio-v7
& $py -X utf8 scripts/launch_local.py
```

默认模型是放在 `Qwen3/Qwen3-4B-Instruct-2507-Q4_K_M.gguf` 的量化权重（llama.cpp 加载，CPU 推理）。要用 Qwen2.5-1.5B-Instruct，设置 `FOLIO_MODEL_PATH=Qwen/Qwen2.5-1.5B-Instruct` 后启动；要切换 MiniMind2，先运行 `& $py scripts/prepare_minimind.py` 准备权重，再在模型菜单里选择。替换手册、迁移模型和重建索引的步骤见[本机使用说明](本机使用说明.md)。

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

模型权重、可重建索引和个人会话数据库分别保存在本机的模型缓存、`index/` 和 `runtime/`。完整目录说明见[文件与版本控制范围](docs/PROJECT_LAYOUT.md)。
