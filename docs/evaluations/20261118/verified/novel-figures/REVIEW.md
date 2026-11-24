# 发布版本图解复测

2026-11-18 在发布服务上重跑 4 道已有图解题，Qwen2.5-1.5B-Instruct 和 MiniMind2 各 4 题，**8/8 通过**。本地代码与测试前、测试后的服务 SHA256 均为 `2ef80e6509fce51cadc22f92f87188ea458344b2b2f7630c39b694d59c93e335`。

完整结果为 [release-review.json](release-review.json)，SHA256：`6f53f9a8600c71780379d1575d6cc3ad5e85c2c469e09744ae623f04998c7d34`。每题保存独立响应与实际 HTTP 返回 PNG；8 个测试会话均已删除，无清理错误。每题实际调用所选本地模型，输入和输出 token 均非零，持久化答案与返回答案一致。

| 问题 | PDF 页 | 两模型检查结果 |
| --- | --- | --- |
| DJI Mic2 防风毛套卡口安装 | 10 | 对准后嵌入并卡紧；对应安装图完整 |
| Osmo Pocket3 螺纹手柄取下 | 6 | 按解锁键向下拔出；按键、方向和箭头对应 |
| ThinkPad X1 Carbon Gen12 触摸屏切换桌面 | 33 | 四指向左或向右轻扫；非触控板手势图 |
| 奔图 P3300 双面打印单元未带出卡纸 | 109 | 打开纸盒从底部取纸；对应步骤图 |

8 条答案、来源、4 份原 PDF 指纹及 8 张实际返回 PNG 的字节，均与[原视觉审查记录](../../novel-figures/final_review.json)相同。本轮据此沿用该记录的原页与裁图视觉判断，未将哈希比较声称为重新打开图片的人工视觉检查。由于题目已参与开发修复，这属于指定回归，不是独立盲测准确率，也不表示全部手册图像区域均已核准。

可从项目根目录重现（需先启动本地服务）：

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_figure_delivery.py --output-dir docs/evaluations/20261118/verified/novel-figures --prefix release-rerun
```

每次选择新前缀或新输出目录；脚本拒绝覆盖同前缀的既有证据。可传 `--url` 和 `--reference-dir`，默认使用本地 7860 端口与本轮原视觉审查。源码/服务指纹不一致时，在任何模型推理前停止并记录原因。命令的安全前缀与既有记录保护有 8 项单测覆盖。
