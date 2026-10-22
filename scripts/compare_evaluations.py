"""Compare frozen dialogue runs without dropping failures or changing gold labels."""
import argparse
import json
import statistics
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent

def read(name):return json.loads((ROOT/'runtime'/name).read_text('utf8'))
def key(row):return row['scenario'],row['turn']
def seconds(value):return f'{value/1000:.3f}' if value is not None else '—'

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=ROOT/'docs/QUALITY_V04.md')
    args=parser.parse_args()
    pairs=[('扩展开发集',read('quality-v03-baseline.json'),read('quality-v04-dev.json')),
           ('独立保留集',read('quality-v03-holdout.json'),read('quality-v04-holdout.json'))]
    hashes={r['dataset_sha256'] for _,old,new in pairs for r in [old,new]}
    assert len(hashes)==1,'Datasets differ; do not compare as matched runs.'
    lines=['# Folio 0.4 质量与延迟验收（2026-10-22）','',
           '47 轮、17 个连续对话场景，来自现有手册的人工构造真实使用问题；不是线上用户日志，也不是第三方盲测。开发集 31 轮、保留集 16 轮在迭代前划分，保留集结果在冻结代码后才打开，未按其失败继续修改。原固定 8 例不计入本次成绩。','',
           '**结论：扩展集显著改善，保留集仅小幅改善。40/47 通过回归检查不等于 85.1% 的通用回答正确率；仍有 7 个失败。本版是本地候选版，尚不能据此宣称高可靠产品。**','',
           '## 质量','', '| 集合 | 优化前 v0.3 | 优化后 v0.4 |', '|---|---:|---:|']
    for label,old,new in pairs:
        assert 'completed' in old and 'completed' in new
        assert {(key(x),x['question']) for x in old['cases']}=={(key(x),x['question']) for x in new['cases']}
        lines.append(f"| {label} | {old['passed']}/{old['total']}（{old['passed']/old['total']:.1%}） | {new['passed']}/{new['total']}（{new['passed']/new['total']:.1%}） |")
    lines+=['','通过要求：状态正确、产品范围、所需证据页、必要事实、禁用表述、操作顺序、回答长度、合法引用、会话持久化均通过。关键词和页码断言只能检查指定要点，不是语义评审；例如夹带无关步骤仍可能通过。','',
            '| 集合 / 类别 | 优化前 | 优化后 |','|---|---:|---:|']
    for label,old,new in pairs:
        for cat,score in new['by_category'].items():
            before=old['by_category'][cat]
            lines.append(f"| {label} / {cat} | {before['passed']}/{before['total']} | {score['passed']}/{score['total']} |")
    lines+=['','## 响应延迟（秒）','',
            '同一台 RTX 4060 Laptop，Qwen2.5-1.5B-Instruct、本地混合检索、模型预热后顺序执行，无并发压力。下表只统计 status=generated 的回答，包含回答错误的轮次；澄清/无资料不混入答案延迟。每集单次完整测试，P95 为 nearest-rank，样本较少，不能当作稳定服务 SLA。','',
            '首字从 HTTP 请求开始计到第一条可见答案文字，检索状态事件不算首字。v0.3 输出模型摘录 token；v0.4 模型选出有效证据编号后提前显示对应原文，后续按选择更新。不是打字动画，也没有将模型内部编号算作首字。完整时间包括最终校验和会话读取。','',
            '| 集合 | 指标 | 优化前 | 优化后 |','|---|---|---:|---:|']
    for label,old,new in pairs:
        for field,title in [('first_answer_p50_ms','首字 P50'),('first_answer_p95_ms','首字 P95'),('answer_p50_ms','完整 P50'),('answer_p95_ms','完整 P95')]:
            lines.append(f'| {label} | {title} | {seconds(old[field])} | {seconds(new[field])} |')
    lines+=['','**保留集首字 P95 从 0.636 秒上升到 1.120 秒，尾部首字延迟尚未改善。** 更短的完整响应部分来自任务改为“选择编号 + 组装原文”，并不意味着自由生成能力提高。','',
            '| 相同且前后均返回答案的轮次 | 数量 | 首字 P50 前→后 | 完整 P50 前→后 |','|---|---:|---:|---:|']
    for label,old,new in pairs:
        om={key(x):x for x in old['cases']};matched=[(om[key(x)],x) for x in new['cases'] if x['result']['status']=='generated' and om[key(x)]['result']['status']=='generated']
        values=lambda field: ' → '.join(seconds(statistics.median([pair[n][field] for pair in matched if pair[n][field] is not None])) for n in [0,1])
        lines.append(f'| {label} | {len(matched)} | {values("first_answer_ms")} | {values("wall_ms")} |')
    lines+=['','## 剩余失败（完整清单）','',
            '以下为冻结版本的全部失败，未改预期答案、删题或将降级当作成功。特别是 BIOS 反向意图错误，必须先修复并用新保留集复验，才能扩大实际使用范围。','']
    reasons={('rice-reservation',1):'OCR 多栏文本交错，漏掉“精华饭”等必要流程，且混入蒸煮说明。',
             ('pura-collaboration',1):'漏掉 HarmonyOS NEXT 系统版本前提。版本条件在 PDF 49 和 52 页均有；即使放宽固定页码检查，本例仍因缺少关键事实失败。此例优化前通过、优化后失败。',
             ('m9-parking',1):'只回答章节标题，漏掉暂停/恢复/退出操作、3 分钟及 P 挡。',
             ('unsupported-context',3):'应说明知识库无依据，却返回扫地机安全说明，相关性拒答门槛不足。',
             ('unsupported-context',4):'将首次设置密码长度误检索成修改管理员密码流程，未回答 6～32 位。',
             ('cross-page-variant',1):'“双面走纸卡住”的口语变体召回了纸张尺寸设置，缺少清除卡纸与恢复打印。',
             ('cross-page-variant',2):'未理解“恢复自己保存过的配置，不是出厂默认值”，误给保存配置和 Load Factory Defaults，违反否定条件。'}
    for label,old,new in pairs:
        for row in new['cases']:
            if row['passed']:continue
            lines+=[f"### {label} · {row['scenario']} 第 {row['turn']} 轮",'',f"问题：{row['question']}",'',reasons.get(key(row),'检查未通过：'+str(row['checks'])), '']
    lines+=['## 验证与复现','',
            '- 37 项自动化回归通过，2 项可选模型集成测试未在 pytest 内运行；本报告的 47 轮 HTTP 测试全部实际调用已就绪服务。',
            '- 新版扩展集 27 条模型选择答案 + 4 条澄清；保留集 15 条模型选择答案 + 1 条无资料。两集均无模型异常原文降级。',
            '- 本轮浏览器自动化被 URL 安全策略拒绝，未计为界面端到端验收。Logo、HTML、JS 资源通过 HTTP 检查；PNG 有真实 alpha 通道。',
            '- 现有索引、16 份手册和测试题 SHA 保持一致；字体标题缓存根据源文件大小和修改时间失效。','',
            '```powershell',
            '.\\.venv\\Scripts\\python.exe -m pytest -q -m "not integration"',
            '.\\.venv\\Scripts\\python.exe scripts/evaluate_dialogues.py --dataset tests/dialogue_cases.json --split dev --output runtime/recheck-dev.json',
            '.\\.venv\\Scripts\\python.exe scripts/evaluate_dialogues.py --dataset tests/dialogue_cases.json --split holdout --output runtime/recheck-holdout.json',
            '.\\.venv\\Scripts\\python.exe scripts/compare_evaluations.py','```','',
            '保留集现已揭示，今后用其调参应当作回归集；下一次独立验收需补充新场景。','',
            '原始逐轮结果：[旧版扩展](../runtime/quality-v03-baseline.json)、[新版扩展](../runtime/quality-v04-dev.json)、[旧版保留](../runtime/quality-v03-holdout.json)、[新版保留](../runtime/quality-v04-holdout.json)。这些 runtime 文件保留在本机，不随 Git 提交。','',
            f'测试题 SHA256：`{next(iter(hashes))}`。',
            '冻结代码指纹见 [quality-v04-code.json](../runtime/quality-v04-code.json)。']
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text('\n'.join(lines)+'\n','utf8')
    print(args.output)

if __name__=='__main__':main()
