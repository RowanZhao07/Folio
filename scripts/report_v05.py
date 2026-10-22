"""Render the archived, paired v0.4/v0.5 runs; never run or alter the model."""
import json
import math
import statistics
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
ARCHIVE=ROOT/'docs/evaluations/v05'

def read(name):return json.loads((ARCHIVE/name).read_text('utf8'))
def key(row):return row['scenario'],row['turn']
def sec(value):return f'{value/1000:.3f}' if value is not None else '—'
def summary(rows,field,p=.5):
    values=sorted(r[field] for r in rows if r.get(field) is not None)
    if not values:return None
    return statistics.median(values) if p==.5 else values[max(0,math.ceil(len(values)*p)-1)]

def main():
    pairs=[('回归集',read('regression-v04.json'),read('regression-v05.json')),
           ('新独立保留集',read('holdout-v04.json'),read('holdout-v05.json'))]
    freeze=read('freeze.json');assessment=read('assessment.json')
    lines=['# Folio v0.5 质量与延迟对比（2026-10-22）','',
           '本次比较 v0.4 与 v0.5。旧开发集 31 轮和已揭示的旧保留集 16 轮全部转为 47 轮回归集。另从手册原文预先构造 10 个新场景、20 轮独立保留问题，先运行旧版并封存结果；新版代码冻结后才运行并打开新保留结果，没有按新保留失败继续调参。问题由同一开发代理编写，独立指未用于本轮调参，不是第三方盲测或线上用户日志。原固定 8 例不计入成绩。','',
           '回归集唯一标注修订：Pura 多屏协同的版本前提允许 PDF 49 或 52 页之一，事实要求保持不变。两个版本都按相同新标注重评分；旧版该例仍缺版本条件。原题及旧评分可从 v0.4 历史文件核对。','',
           '## 质量','', '| 集合 | v0.4 | v0.5 |','|---|---:|---:|']
    for label,old,new in pairs:
        assert old.get('completed') and new.get('completed')
        assert {(key(r),r['question']) for r in old['cases']}=={(key(r),r['question']) for r in new['cases']}
        assert old['dataset_sha256']==new['dataset_sha256']
        score=lambda report:f"{sum(r['passed'] for r in report['cases'])}/{len(report['cases'])}"
        lines.append(f'| {label} | {score(old)} | {score(new)} |')
    focused=[]
    for version,report in [('v04',pairs[1][1]),('v05',pairs[1][2])]:
        extras=assessment['additional_failures_'+version]
        assert all(any(f"{r['scenario']}:{r['turn']}"==name and r['passed'] for r in report['cases']) for name in extras)
        focused.append(sum(r['passed'] for r in report['cases'])-len(extras))
    lines += ['',f'补充人工查阅（断言通过且未夹带另一功能的操作）：新保留集 **{focused[0]}/20 → {focused[1]}/20**。这项聚焦标准为结果揭示后的探索性审阅，同一代理核对两版全部 20 轮，不修改原始断言成绩。','']
    lines+=['','通过要求：状态、产品范围、证据页、必要事实、禁用表述、顺序、长度、引用及会话持久化全部满足。关键词通过率只能作为指定要点的回归信号，不能当作通用正确率；相关性、冗余、版面误读仍需看原文。','',
            '| 集合 / 类别 | v0.4 | v0.5 |','|---|---:|---:|']
    for label,old,new in pairs:
        for cat in sorted({r['category'] for r in new['cases']}):
            score=lambda report:f"{sum(r['passed'] for r in report['cases'] if r['category']==cat)}/{sum(r['category']==cat for r in report['cases'])}"
            lines.append(f'| {label} / {cat} | {score(old)} | {score(new)} |')
    lines+=['','## 延迟（秒）','',
            '同一台 RTX 4060 Laptop、Qwen2.5-1.5B-Instruct、BGE 混合检索，服务预热后顺序执行，没有并发压力。v0.5 更新了 OCR 阅读顺序和索引，属于被测变更的一部分。回归开发中经过多轮检查，最终展示冻结运行；保留集前后各执行一次。它们不是稳定性压测或 SLA。','',
            '首字从 HTTP 请求开始计到第一条实际答案文字，状态事件不算首字；模型编号确定后显示对应原文，随后更新答案。完整耗时含最终校验和会话持久化读取。下表仅统计 generated，包含错误回答；拒答和澄清不混入首字。首字缺失的原文降级单列计数。','',
            '| 集合 | 指标 | v0.4 | v0.5 |','|---|---|---:|---:|']
    for label,old,new in pairs:
        for field,title,p in [('first_answer_ms','首字 P50',.5),('first_answer_ms','首字 P95',.95),('wall_ms','完整 P50',.5),('wall_ms','完整 P95',.95)]:
            vals=[sec(summary([r for r in report['cases'] if r.get('result',{}).get('status')=='generated'],field,p)) for report in (old,new)]
            lines.append(f'| {label} | {title} | {vals[0]} | {vals[1]} |')
    lines+=['','前后回答数量可能不同，下面只比较两版都生成答案的相同轮次，避免拒答比例变化造成误导：','',
            '| 集合 | 配对数量 | 首字 P50 前→后 | 完整 P50 前→后 |','|---|---:|---:|---:|']
    for label,old,new in pairs:
        before={key(r):r for r in old['cases']}
        matched=[(before[key(r)],r) for r in new['cases'] if r.get('result',{}).get('status')=='generated' and before[key(r)].get('result',{}).get('status')=='generated']
        values=lambda field:' → '.join(sec(summary([p[n] for p in matched],field)) for n in (0,1))
        lines.append(f'| {label} | {len(matched)} | {values("first_answer_ms")} | {values("wall_ms")} |')
    lines+=['','| 集合 / 版本 | generated | 模型后端 | 原文降级 | no_answer | clarification | generated 缺首字 |','|---|---:|---:|---:|---:|---:|---:|']
    for label,old,new in pairs:
        for version,report in [('v0.4',old),('v0.5',new)]:
            rows=report['cases'];count=lambda field,value:sum(r.get('result',{}).get(field)==value for r in rows)
            missing=sum(r.get('result',{}).get('status')=='generated' and r.get('first_answer_ms') is None for r in rows)
            lines.append(f'| {label} / {version} | {count("status","generated")} | {count("backend","local_model")} | {count("backend","evidence")} | {count("status","no_answer")} | {count("status","clarification")} | {missing} |')
    lines+=['','## 原 7 个失败的处理','', '| 问题 | v0.5 回归结果 |','|---|---|']
    before=pairs[0][1];after={key(r):r for r in pairs[0][2]['cases']}
    for r in before['cases']:
        if not r['passed']:
            now=after[key(r)];lines.append(f"| {r['scenario']}:{r['turn']} · {r['question']} | {'通过' if now['passed'] else '仍失败'} |")
    lines+=['','实现采用通用意图算子、字号/几何章节边界、跨页合并、条件补全和来源支持门槛。业务代码不读取测试集，不按题目 ID、整句问题或预期答案返回固定文本。ASCII 技术名词缺少来源支持时拒答，模型也可选择空数组。否定操作从检索目标分离，并过滤相冲突的证据；已保存配置作为加载对象，不误当成再次保存动作。','',
            '## 冻结后全部失败','']
    for label,old,new in pairs:
        failed=[r for r in new['cases'] if not r['passed']]
        if not failed:lines.append(f'{label}：无断言失败。');lines.append('');continue
        for r in failed:
            name=f"{r['scenario']}:{r['turn']}"
            lines += [f'### {label} · {name}','',r['question'],'',
                      '失败检查：'+', '.join(k for k,v in r['checks'].items() if not v)+'。','',
                      assessment['failures'].get(name,'详见逐轮原始结果。'),'']
    lines+=['## 断言通过但人工发现的问题','', '| 轮次 | 额外问题 |','|---|---|']
    for name,note in assessment['additional_failures_v05'].items():lines.append(f'| {name} | {note} |')
    lines+=['','## 人工核对与边界','']+['- '+s for s in assessment['limitations']]
    lines+=['','## 验证与复现','',
            '- 46 项 pytest 通过，2 项可选集成测试未在 pytest 内运行。最终回归 47 轮和保留 20 轮均为真实 HTTP/SSE 调用；不是模拟模型。',
            '- 16 份 PDF、1242 页、2306 个检索块。v5 全页文本另存 pages.json；横向 OCR 使用文字框空隙恢复顺序，仍保留原文及原页引用。',
            '- 浏览器自动化在此前被 URL 安全策略拒绝，本次没有宣称完成浏览器端到端验收。服务健康、SSE、持久化及静态资源使用接口验证。',
            '- 图标继续使用用户给定圆脸的透明 PNG，页面、favicon、回答头像及 README 共用。','',
            '```powershell',
            '.\\.venv\\Scripts\\python.exe -m pytest -q -m "not integration"',
            '.\\.venv\\Scripts\\python.exe scripts/evaluate_dialogues.py --dataset tests/regression_cases.json --output runtime/recheck-regression.json',
            '.\\.venv\\Scripts\\python.exe scripts/evaluate_dialogues.py --dataset tests/holdout_v05.json --output runtime/recheck-v05.json',
            '.\\.venv\\Scripts\\python.exe scripts/report_v05.py','```','',
            '新保留结果现已揭示，后续若用它改代码，也必须转为回归并再准备新保留集。最后一条命令只从提交的归档重新生成本报告，不重新测模型。','',
            '逐轮完整答案与检查：[回归 v0.4](evaluations/v05/regression-v04.json)、[回归 v0.5](evaluations/v05/regression-v05.json)、[保留 v0.4](evaluations/v05/holdout-v04.json)、[保留 v0.5](evaluations/v05/holdout-v05.json)。这些评测记录随 Git 提交，不包含日常会话数据库。','',
            f"冻结源码 SHA256：`{freeze['code_sha256']}`。",
            f"新保留题 SHA256：`{freeze['holdout_sha256']}`。",
            '各源文件、索引及数据集指纹见 [freeze.json](evaluations/v05/freeze.json)。历史结果见 [v0.4 报告](QUALITY_V04.md)。','']
    (ROOT/'docs/QUALITY_REPORT.md').write_text('\n'.join(lines),'utf8')
    print(ROOT/'docs/QUALITY_REPORT.md')

if __name__=='__main__':main()
