# 文件目录与上传范围

| 路径 | 用途 | 是否纳入 Git |
|---|---|---|
| `src/` | 检索、Agent、Qwen、图文关联、会话与服务 | 是 |
| `web/` | 页面、样式、交互、Logo | 是 |
| `scripts/` | 启停、建库、安装自检和可重复评测 | 是 |
| `tests/` | 程序测试、按手册编写的问答与配图回归用例 | 是 |
| `data/manuals/` | 16 份原始产品手册 | 是，保留原文件 |
| `data/figure_annotations.json` | 与手册 SHA256 绑定的人工配图区域 | 是 |
| `data/text_corrections.json` | 与手册 SHA256 绑定的 OCR 校正 | 是 |
| `course_docs/` | 原有课程任务书、指导书及模板 | 是，保留原材料 |
| `docs/` | 架构、配图、上传说明和历史评测材料 | 是 |
| `docs/images/folio-home.png` | README 使用的新对话首页截图 | 是 |
| `Start-Folio.cmd` / `Stop-Folio.cmd` | Windows 本机启停入口 | 是 |
| `pyproject.toml` / `requirements.txt` | 项目元数据与依赖声明 | 是 |
| `constraints-local.txt` | 当前电脑的关键依赖版本参考 | 是，其他机器按自身硬件选 PyTorch |
| `本机使用说明.md` | 本机启动、维护、配置说明 | 是 |
| `.python/` / `.venv/` / `*.egg-info/` | 解释器、虚拟环境和安装元数据 | 否 |
| `models/intent-classifier.pt` | Folio 自训六类意图分类头 | 是 |
| 其余 `models/` / `index/` | 模型权重、缓存、可重建索引与配图目录 | 否 |
| `runtime/` | 会话数据库、日志、缓存和本机评测输出 | 否 |
| `work/` / `not-exists/` | 开发临时文件或测试残留 | 否 |

## v0.8 发布目录

当前工作台的验收入口为 `scripts/evaluate_platform.py`。发布证据存放在 [20261124](evaluations/20261124/) 下，包含逐轮回答、真实接口返回的配图和 JUnit 记录。10 月的题库及 11 月 18 日的图文基线按原日期保留，供版本比较和配图回归使用。设计工具的本地缓存与重建前的备份归入 Git 忽略范围。

## 历史整理

2026-10-25：当前项目内 `work/` 的一次性补丁、截图和备份，以及测试残留 `not-exists/`，移至项目外的工作区 `work/Folio-local-archive-2026-10-25/`。保留可重复使用的正式构建、检查、评测入口于 `scripts/`。

完整环境快照 `installed-versions.txt` 移至 `runtime/environment/installed-versions.txt`，不作为跨机器通用依赖锁文件上传。源码整理前备份与逐文件差异清单位于项目同级 `Folio-仓库整理-2026-10-25/`。

项目路径保持不变，桌面快捷方式继续使用原路径。环境、模型、索引和日常会话无需重新创建。

## 文档状态

最新版报告见 [v0.8 工作台验收](PLATFORM_20261124.md)。

- 当前入口：[README](../README.md)、[本机使用说明](../本机使用说明.md)、[架构](ARCHITECTURE.md)、[配图](FIGURES.md)、[GitHub 上传](GITHUB.md)。
- 历史记录：`QUALITY_V04.md`、`QUALITY_REPORT.md`、`REPORT_FIXES.md`、`docs/evaluations/v05/`。其中数字和本机外部报告链接只对应当时版本；本机外部报告不随源码上传。
- 当前题集均为依据手册编写并用于开发的回归题；保留历史 `holdout` 文件名，不表示未公开盲测。

Git 只管理上表中需要共享的项目文件。不要将整个项目目录打包上传，也不要用 `git add -f` 强行加入模型或会话数据库。
