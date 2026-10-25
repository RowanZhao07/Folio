# <img src="web/assets/folio-logo.png" width="48" alt="Folio logo"> Folio

**产品手册助手。让每一次操作，都有据可依。**

本地产品手册知识库 + LangGraph 问答链路 + Qwen 本地推理。v0.6 提供持久化会话、产品范围选择、智能回答与只查手册、原文引用、操作局部配图、手册原页查看、停止生成与对话导出。

本机启动与维护见 [本机使用说明](本机使用说明.md)，目录与上传范围见 [文件说明](docs/PROJECT_LAYOUT.md)。当前电脑已配置本地 Qwen；新克隆的仓库需要按下文安装、下载模型并建库。

本机已增加操作步骤与局部配图关联：回答下方展示对应区域，支持放大、引用页码和原页跳转；配图目录校验源 PDF 指纹，关联数据随会话保存。构建、人工核对和当前验证结果见[配图说明](docs/FIGURES.md)。

项目标识使用用户提供的圆脸图标：[透明 PNG](web/assets/folio-logo.png)，已接入页面、回答头像和 favicon；后续 GitHub README 与项目展示复用此文件。

私密仓库上传与邀请队友：[GitHub 操作教程](docs/GITHUB.md)。

## 启动

在项目根目录运行（当前工作区环境与模型已准备）：

```powershell
.\.venv\Scripts\python.exe scripts/launch_local.py
```

浏览器打开 **http://127.0.0.1:7860**。界面立即提供运行状态；首次启动会预热模型，等待侧栏显示“本地模型已就绪”。

```powershell
# 不调用生成模型，只展示检索到的手册原文
.\.venv\Scripts\python.exe scripts/run_ui.py --evidence-only
# 对照 BM25 / 混合检索，或保留原课程 Gradio 入口
.\.venv\Scripts\python.exe scripts/run_ui.py --sparse
.\.venv\Scripts\python.exe scripts/run_ui.py --legacy
```

## 使用

1. 输入带型号的问题，或从“产品范围”选择手册；型号不清楚时会要求补充。
2. “智能回答”使用本地 Qwen 筛选相关原文，核对并补齐同一操作的必要步骤和条件；“只查手册”直接展示原文。
3. 在同一会话继续追问；也可明确说出另一产品型号。显式选择的产品范围优先。
4. 查看对应操作的局部图、放大和 PDF 原页。没有可靠图文关联时提供原页入口。“只查手册”直接返回原文；模型异常时明确标记来源摘录。
5. 对话保存在 `runtime/conversations.sqlite3`，刷新和重启后仍可打开。顶部可导出 Markdown。

## 新环境安装与建库

Python 3.10+。先安装与机器匹配的 PyTorch，再安装项目依赖：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e '.[dense,llm,ocr,test]'
```

模型需预先缓存或通过 `FOLIO_MODEL_PATH` 指向本地目录。可显式下载一次（需要联网）：

```powershell
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-1.5B-Instruct'); snapshot_download('BAAI/bge-small-zh-v1.5')"
```

应用运行时禁止自动下载模型。默认用 CUDA，无法使用 CUDA 时使用 CPU；可设置 `FOLIO_DEVICE=cpu`。索引与问题使用同一 BGE 嵌入模型。

```powershell
# 停止服务后建库；输出到独立目录，保留原 index/ 下的旧版索引
.\.venv\Scripts\python.exe scripts/build_index.py --dense --output index/folio-v6
```

`data/manuals/` 是知识库，`course_docs/` 是需求依据。启动器优先加载完整的 `index/folio-v6/`；可用 `FOLIO_INDEX_DIR` 指定其他目录。BGE 文本块包含特殊 token 后不超过 512 token；扫描页、混合文字/图像页做 OCR，校正记录与手册 SHA256 绑定。新增/替换手册后重新建库；源文件与索引不一致时应用会提示，避免使用过期证据。

## 验证

```powershell
.\.venv\Scripts\python.exe -m pytest -q -m 'not integration'
.\.venv\Scripts\python.exe scripts/check_install.py
# 需要服务已就绪；评测结束后删除该脚本创建的临时会话
.\.venv\Scripts\python.exe scripts/evaluate.py
.\.venv\Scripts\python.exe scripts/evaluate.py --generate --output runtime/evaluation-generation.json
# 47 轮回归（已纳入 v0.4 的全部旧保留题）
.\.venv\Scripts\python.exe scripts/evaluate_dialogues.py --dataset tests/regression_cases.json --output runtime/recheck-regression.json
# v0.5 新增 20 轮保留问题；本次验收后已揭示，下次调参需再准备新保留集
.\.venv\Scripts\python.exe scripts/evaluate_dialogues.py --dataset tests/holdout_v05.json --output runtime/recheck-v05.json
.\.venv\Scripts\python.exe scripts/evaluate_dialogues.py --dataset tests/course_acceptance.json --output runtime/recheck-course40.json
.\.venv\Scripts\python.exe scripts/evaluate_dialogues.py --dataset tests/course_holdout_v06.json --output runtime/recheck-v06.json
.\.venv\Scripts\python.exe scripts/evaluate_twenty.py --output runtime/recheck-twenty
```

回归集覆盖操作步骤、参数、来源页码、资料不足与产品歧义；生成评测实际调用本地模型，记录首事件、首字与完整回答耗时。报告分别统计模型回答与原文降级。关键词检查只能作为回归信号，不能代替事实核对。

可选真实模型集成测试需要先停止服务，避免同时加载两个 Qwen 实例：

```powershell
.\.venv\Scripts\python.exe scripts/stop_local.py
$env:FOLIO_MODEL_TESTS = '1'
$env:HF_HOME = Join-Path (Get-Location) 'models/huggingface'
$env:FOLIO_MODEL_PATH = Join-Path (Get-Location) 'models/Qwen2.5-1.5B-Instruct'
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/launch_local.py
```

全部题集均为手册自编题，已用于开发的题目属于回归测试；`holdout` 文件名保留历史，不再表示独立盲测。具体用例包括步骤顺序、关闭/开启方向、并列子问题、同一产品的多份手册、跨产品切换、参数限制、拒答和图文。旧版记录见 [v0.5 归档](docs/QUALITY_REPORT.md)，当前软件验证以本机使用说明列出的运行记录为准。

## 实现位置

| 课程要求 | 实现 |
|---|---|
| 全部手册建库、OCR、切分、向量库 | `loader.py`、`ocr.py`、`chunker.py`、`dense.py`、`pipeline.py` |
| 状态、多轮产品范围、章节证据与条件路由 | `agent.py`、`dialogue.py`、`evidence.py`、`retriever.py`、`indexer.py` |
| 本地模型推理 | `llm.py`，流式选择证据、停止条件、单实例加载 |
| 答案、文字、原图及交互 | `server.py`、`store.py`、`web/`；`ui.py` 保留 Gradio 入口 |

详见 [架构说明](docs/ARCHITECTURE.md)。本版本面向本机单用户；服务绑定回环地址。复杂多产品比较、低质量 OCR 和小模型事实忠实度仍需逐案评测。
