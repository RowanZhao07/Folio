# 操作步骤与局部配图

回答只关联实际采用的手册原文步骤。局部图在回答和依据栏展示，可放大并跳至 PDF 原页；参数、限制或没有可靠图文对应的问题保留原页入口。

智能回答采用改述时，通过核验的段落保留证据单元与原始块标识。配图依据这些实际采用的原文步骤关联，不再要求改述后的句子与图注逐字相同；仍限制为同一文件、页码及证据块。未获核验的草稿不能决定配图。

配图预览支持滚轮缩放（25%—800%）、围绕光标放大、拖动平移、加减按钮和“适应窗口”复位。双击预览可复位，切换配图会重置比例；滚轮操作只影响预览区域。

## 构建与维护

当前目录：`index/folio-v6/figures/catalog.json`。候选来自嵌入图片、矢量图和扫描页几何区域；扫描文字框用于查找相邻操作说明，整页扫描图不冒充局部图。

`data/figure_annotations.json` 保存人工核对区域，绑定源 PDF SHA256、PDF 页序、原始页坐标、操作原文和核对说明。已补充 G1 电池与遥控器充电、美的加水/蒸笼/保温/酸奶、ColorOS 亮度/联系人/简易模式；仍保留待核对页。候选不等于人工核对，当前统计应查看目录中的 `reviewed` 和 `review_pages`。

```powershell
# 无需重编码 BGE 或下载 Qwen；指定当前索引路径，避免重建期间误选旧目录
.\.venv\Scripts\python.exe scripts/build_figures.py --output index/folio-v6
# 可追加 --source 文件名.pdf 只更新一份
```

完成后重启服务。完整建库同时生成配图目录。OCR 文字校正保存在 `data/text_corrections.json`，只在源指纹和原 OCR 文本匹配时应用；原 PDF 保持不变。

## 关联规则

- 只有引用实际采用了对应操作文字才显示局部图，共享“连接”等泛词不足以匹配。
- 模型不生成文件路径、裁切坐标或配图 ID。程序通过手册 ID 与区域 ID 查找，拒绝跨手册取图。
- 渲染验证源指纹。稳定区域 ID 随手册修订和坐标生成，图片及原页缓存随源修订失效。
- 图文关联随 SQLite 会话保存。区域核对更新后保留同源历史区域的渲染能力，旧图不参与新回答关联。
- 每条来源最多显示四张最相关图；密集版式仍须抽检，未找到可靠对应不强行配图。
- 同一操作中重叠的按钮区域合并为完整示意，保留相邻控件和说明；没有实际控件的自动细长栅格条保留原页入口。人工核对区域优先，互不重叠的大图不会按此规则合并。
- 更新区域解析规则后需重建配图目录并重启服务。同源历史裁图 ID 继续可访问，旧对话不改写为新回答。

## 验证

```powershell
.\.venv\Scripts\python.exe -m pytest -q -m 'not integration'
.\.venv\Scripts\python.exe scripts/evaluate_figures.py --output runtime/figure-check.json
.\.venv\Scripts\python.exe scripts/evaluate_twenty.py --output runtime/twenty-check
```

真实服务检查同时验证回答范围、具体操作图片、PNG、原 PDF 一致性和会话恢复。以本轮 `Folio-软件完善-2026-10-24/release-check/` 原始记录为准。早期的报告文件保留历史，不代表当前版本结果。
