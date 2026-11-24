# Folio v0.7 迭代记录

后续双模型多轮、配图及日常交流的结果见 [v0.7.1 交付复测](ITERATION_20261118_NOVEL.md)。本页的数字对应 v0.7 当次测试。

本次按照 `course_docs/` 中的两份 DOCX 和《2026 软件课程设计》PPTX，更新产品手册问答与本地界面。没有修改课程原文件，没有迁移或删除原有聊天记录，也没有上传代码或发布在线服务。

## 课程要求对应

| 原始要求 | 本次处理 |
| --- | --- |
| 全部手册、OCR、文字与图片关联 | 复用完整 v6 索引；安装检查确认 16 份手册均入库、原文件指纹一致、嵌入最大长度 512 token。修正把章节标题条当作配图的情况。 |
| LangGraph 连接检索、模型与回答，报告能解释节点 | 保留 LangGraph；执行记录展示真实节点、工具、搜索词、文件、页码与累计耗时。 |
| MiniMind 本地推理 | 新增官方 MiniMind2 导出权重（104,030,976 参数），可在前端实际选择；保留既有 Qwen2.5-1.5B-Instruct。 |
| 文字、手册相关图片、等待与错误反馈、多轮 | 保留引用原页、配图预览、产品范围、历史会话、导出与停止，升级圆角玻璃界面。 |
| 切分与检索设置比较、检查输入截断 | 不替换既有嵌入模型，不重建兼容性不明的向量；对查询术语边界、原文单元压缩和实际模型 token 数进行回归检查。 |

两份 DOCX 明确使用 MiniMind 参考工程；PPT 第 14 页将 MiniMind 列为建议并列出 Qwen3-0.6B、MiniCPM-1B，未规定参数上限。本次接入 MiniMind，避免只保留 Qwen 与 DOCX 要求不一致。Gradio 在任务书中为界面参考；原 `--legacy` 入口保留。

指导书要求先查召回与输入截断、保留完整条件和操作步骤。当前采用“模型选择原文单元，程序按顺序组织并核对引用”的受控工作流，不宣称自由生成或开放式自主规划。执行记录不包含模型私有思维链。

## 检索和回答

原问题的依据在 `data/manuals/大疆_Osmo_Action_5_Pro.pdf` 第 21 页：

> 注意，当使用外接麦克风时，降风噪功能不再生效。

在本次修改前，当前磁盘代码与本机 Qwen 服务已经能检索这段，因此未复现用户历史那次拒答，不能把其原因确定为某个 tokenizer。复测发现以下可复现的薄弱环节并处理：

- 连续中文问句可能把“时降风噪”切成“时降／风噪”。根据现有索引已知术语恢复空格边界，保留否定、数字、条件，并防止 PDF 断行残词切坏已有词。
- “是不是……”和“不是……吗”曾可能被当作排除条件；现在按真假问句保留。
- 同一条 bullet 里的不同音频设置不必全部送入回答。直接事实压缩为完整条件句，保留相邻例外，模型输入仍包含问题、来源标题和必要指令。
- 唯一直接原文通过支持检查但模型空选时，明确返回带警告的手册原文，`backend=evidence`；其他空选不强行指定证据。
- 正常激活题排除没有询问的连接失败分支；故障题保留该分支条件和完整编号步骤。
- 增加关键未知概念检查：两种分词方式一致识别的具体名词若在所选产品全文中不存在，不让“瞬间”等少量共词支撑无关回答，也不通过改写丢掉该未知概念。
- 图像候选同时检查 PDF 中的几何形状与实际文字，过滤章节标题条。已人工审阅的图和真实图保留；已有历史记录仍按原样保存。

用户原始问句的回答证据由整条音频说明缩为 23 字符。最初基线 Qwen 输入为 229 token，当前该题为 182 token，约减少 20.5%。这是这一道题的实测，不是整个题库的平均节省。字符数、估算 token 和模型实际 token 分开记录。

## 模型切换与上下文

`/api/models` 给出白名单 ID、参数规模和本地准备状态；`/chat` 的 `model_id` 随答案存入 SQLite。缺少权重时禁用对应选项，HTTP 不接受任意模型路径。切换模型前释放上一模型，生成请求串行执行，排队请求可单独取消。直播与持久化执行记录使用同一请求时钟。

MiniMind 自由生成的初步检查出现过否定反转，因此没有直接展示自由生成文本。其原文选择使用 `prefix_allowed_tokens_fn` 限定为有效、无重复、范围内的 JSON 编号数组，最多 8 项，允许 `[]`，结束数组后只允许 EOS。此约束保证输出格式，不保证选择相关性，仍须经过证据与引用检查。Qwen 保留原有选择方式。实际采样 token 数从模型生成结果计数（包括结束 token），不是对输出文字重编码的估算。

MiniMind 来源为 [官方模型仓库](https://huggingface.co/jingyaogong/MiniMind2)，固定 revision `d18103e50a735dfb8ab801183be734bc635dfc22`。显式安装脚本下载允许的配置、tokenizer、safetensors 与说明文件，并逐一核验上游散列。模型声明 Apache-2.0，许可证原文取自 [MiniMind 参考工程](https://github.com/jingyaogong/minimind) 的固定提交；详细来源保存在本机 `models/MiniMind2/download-manifest.json`。不下载或执行远程 Python 代码，运行时保持离线。

## 界面

保留原生 HTML/CSS/JavaScript，应用无需前端构建。会话侧栏与聊天布局参考用户的 Codex 截图；提问和回答分别置于圆角玻璃面板，首段简短结论以黄色粗体突出。

执行时展开真实操作记录，首段答案出现后自动收起，用户可重新展开。停止、失败、需要补充和资料不足分别显示，不作为成功完成。来源和页码可核对，输入/输出 token 只显示实际提供的整数。浏览器会保存所选模型。

BorderGlow 的指针计算适配用户提供的源代码。本机未配置 `REACTBITS_LICENSE_KEY`，因此没有安装或复制 Pro 的 Blur Highlight / Stipple Gradient；文字入场与细颗粒渐变使用 Folio 自行实现的近似效果。官方参考：[Blur Highlight](https://pro.reactbits.dev/docs/components/blur-highlight)、[Stipple Gradient](https://pro.reactbits.dev/docs/components/stipple-gradient)。减少动态效果设置会关闭动画。

细节及三种宽度检查见 [界面说明](../web/UI_NOTES.md)。此外检查了打开长历史后切换新对话，避免焦点使欢迎区滚出屏幕。

## 复测

```powershell
.\.venv\Scripts\python.exe -m pytest -q -m 'not integration'
.\.venv\Scripts\python.exe scripts/check_install.py
.\.venv\Scripts\python.exe scripts/prepare_minimind.py --verify-only
.\.venv\Scripts\python.exe scripts/launch_local.py --no-browser
.\.venv\Scripts\python.exe scripts/evaluate_iteration.py --output docs/evaluations/20261118/acceptance.json
.\.venv\Scripts\python.exe scripts/evaluate_dialogues.py --dataset tests/course_acceptance.json --output docs/evaluations/20261118/course40.json
```

真实服务结果记录在 [acceptance.json](evaluations/20261118/acceptance.json)。脚本每题使用独立会话，最后只删除它自己创建的测试会话。题目包括原始句、连续问法、同义表达、否定问句、正常激活、连接故障、无依据问题和型号歧义，以及两模型实际路由和刷新后的结果一致性。

最终验证：193 项单元测试通过，2 项可选 integration 测试未运行；安装检查和 MiniMind 十个文件的离线完整性校验通过。真实 HTTP 专项验收 10/10 通过，两模型均实际完成原问题和激活题推理。连接故障题走明确标记的原文回退，不能算作模型成功选择。40 道课程回归 40/40 通过，其中 37 道使用本地模型、3 道按预期要求补充或拒答；详见 [course40.json](evaluations/20261118/course40.json)。这次课程回归响应中位数约 411 ms、95 分位约 714 ms，为本机 CUDA、模型已预热条件下的测量，不含首次启动。服务与验收代码散列一致：`0e91b56288de0a33d24ff3dd444fa7b11afc66c67d0adf366e5a8ffa56dedac3`。

浏览器实测包括 1440、768、390 像素宽度、短桌面窗口、模型选择刷新保留、只查手册模式、原页引用和长历史切换新对话。欢迎页与最终原问题回答截图保存在本目录的 `evaluations/20261118/` 中。

这些题已用于开发与修复，属于公开的回归验收，不能当作独立盲测准确率。自动来源匹配也不能证明任意问法都切题、所有 OCR 都准确或所有自动配图都已人工审阅。
