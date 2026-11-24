"""Build a source-grounded synthetic benchmark, independently of Agent output.

No evaluated answer or evaluation outcome is used to make labels. Page/heading
groups are indivisible across splits. Synthetic labels remain explicitly weak.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
PRODUCTS = {
    'OPPO': 'OPPO ColorOS', 'TP-LINK': 'TP-LINK WiFi6 路由器',
    '创想': 'Ender-3 V3 SE', '华为_Pura': '华为 Pura70 Ultra',
    '华为_WATCH': '华为 WATCH GT4', '大疆_DJI': 'DJI Mic2',
    '大疆_Mini': 'DJI Mini 4 Pro', '大疆_Osmo_Action': 'Osmo Action 5 Pro',
    '大疆_Osmo_Pocket': 'Osmo Pocket 3', '奔图': '奔图 P3300',
    '宇树': '宇树 G1', '石头': '石头 G10S Pro', '美的': '美的 MB-FB40E551',
    '联想': 'ThinkPad X1 Carbon Gen12', '问界': '问界 M9',
}


def norm(text):
    return re.sub(r'[^a-z0-9\u4e00-\u9fff]', '', text.lower())


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def product(source):
    return next((v for k, v in PRODUCTS.items() if source.startswith(k)), source[:-4])


def extract_topics(pages):
    """Independent PDF headings/paragraph segmentation; no Agent planner imports."""
    topics = []
    bad_title = re.compile(r'目录|版权|免责声明|法律|合规|商标|联系我们|变更记录|版本记录|Contents|Copyright|教学视频|文档资料|^图\s*\d', re.I)
    generic = {'方法','功能介绍','使用方法','操作方法','解决方案','驾驶员控制','飞行器具体表现为',
               '在控制中心开启','在控制中心关闭','在设置中开启','在设置中关闭','REC','提示','说明',
               '注意','警告','注意事项','使用说明','控制成功','开启功能','关闭功能','基本操作'}
    for page in pages:
        lines = [s.strip() for s in page['text'].splitlines() if s.strip()]
        headings = {norm(h) for h in page.get('headings', [])}
        if any(re.fullmatch(r'目\s*录', s) for s in lines):
            continue
        if sum(bool(re.fullmatch(r'\d{1,3}', s)) for s in lines) > 10:
            continue
        active = ''; body = []
        def flush():
            text = '\n'.join(body).strip()
            if not active or active in generic or len(re.findall(r'[\u4e00-\u9fff]',active)) < 2 or bad_title.search(active) or not 50 <= len(text) <= 1000:
                return
            if len(re.findall(r'[\u4e00-\u9fff]', text)) < 25:
                return
            if re.search(r'https?://|www\.|©', text) or text.count('……') > 1:
                return
            # Tables, orphaned labels and missing icon instructions need review.
            if len(re.findall(r'[。；！]', text)) < 1:
                return
            if re.search(r'(?:点击|长按|轻触|按下)\s*[。，；]', text):
                return
            topics.append(dict(source=page['source'], page=page['page_no'],
                               title=active, reference_answer=text))
        for i, line in enumerate(lines):
            key = norm(line)
            nxt = lines[i + 1] if i + 1 < len(lines) else ''
            numbered = bool(re.match(r'^(?:步骤)?\s*[1-9]\d*[.、) ]|^[①②③④⑤⑥⑦⑧⑨]', line))
            short = 3 <= len(key) <= 30 and not re.search(r'[。；，？！,;?！]|用户手册|用户指南|第.+章', line)
            heading = short and not numbered and (key in headings or
                (len(key) <= 18 and re.match(r'^(?:1[.、) ]|1$|当|如果|通过|可以|您|使用|进入|点击|长按|支持|不支持)', nxt)))
            if heading:
                flush(); active = line.rstrip('：:'); body = []
            elif active and not re.fullmatch(r'\d{1,3}', line) and not re.search(r'版权所有|Copyright|^©', line, re.I):
                body.append(line)
        flush()
    return topics


def make_question(topic, variant=0):
    title = re.sub(r'^\d+(?:\.\d+)*[.、 ]*', '', topic['title']).strip()
    text = topic['reference_answer']
    name = product(topic['source'])
    if re.search(r'故障|问题|失败|无法|不工作|不响应|异常|忘记', title):
        kind = 'troubleshooting'; question = f'{name}遇到“{title}”相关问题，手册要求怎样排查或处理？'
    elif re.search(r'注意|限制|条件|安全|须知|要求|局限', title):
        kind = 'constraint'; question = f'{name}关于“{title}”有哪些条件或注意事项？'
    elif re.search(r'^(?:开启|关闭|设置|连接|配对|安装|使用|启用|停用|添加|删除|清洁|清理|更换|调节|调整|配置|保存|加载|导出|升级|更新|进入|退出|取消|恢复|重置|切换|拆卸|查看|检查|测量|录制|拍摄|绑定)', title) or re.search(r'^\s*1[.、) ]', text, re.M):
        kind = 'procedure'; question = f'{name}怎样{title}？请说明手册中的操作和必要条件。'
    else:
        kind = 'feature'; question = f'{name}的“{title}”有什么作用或使用规则？'
    return question, kind


def keyword_groups(text, question):
    import jieba.analyse
    values = []
    # Numeric conditions are checked verbatim, not guessed by the evaluated LLM.
    for value in re.findall(r'\d+(?:\.\d+)?\s*(?:[-～~至]\s*\d+(?:\.\d+)?)?\s*(?:℃|°C|km/h|GHz|GB|MHz|小时|分钟|秒|毫秒|天|周|个月|%|字符|毫米|厘米|米|瓦|伏)', text, re.I):
        if norm(value) not in norm(question) and norm(value) not in {norm(v) for v in values}:
            values.append(value)
    for value in jieba.analyse.extract_tags(text, topK=14):
        if len(norm(value)) >= 2 and norm(value) not in norm(question) and value not in values:
            values.append(value)
        if len(values) >= 5:
            break
    return [[v] for v in values[:5]]


class UnionFind:
    def __init__(self, n): self.parent = list(range(n))
    def find(self, n):
        while self.parent[n] != n:
            self.parent[n] = self.parent[self.parent[n]]; n = self.parent[n]
        return n
    def join(self, a, b): self.parent[self.find(b)] = self.find(a)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--index', type=Path, default=ROOT/'index/folio-v6')
    parser.add_argument('--output', type=Path, default=ROOT/'data/benchmarks/folio-v1')
    parser.add_argument('--limit', type=int, default=1600)
    parser.add_argument('--seed', type=int, default=20261026)
    args = parser.parse_args()
    if (args.output/'manifest.json').exists():
        raise FileExistsError('Frozen benchmark exists; choose a new --output directory')
    pages = json.loads((args.index/'pages.json').read_text(encoding='utf-8'))
    pool = extract_topics(pages)
    unique = {}; questions = set()
    for t in pool:
        q, kind = make_question(t)
        if norm(q) in questions or norm(t['reference_answer']) in unique: continue
        groups = keyword_groups(t['reference_answer'], q)
        if len(groups) < 2: continue
        questions.add(norm(q)); unique[norm(t['reference_answer'])] = dict(t, question=q, category=kind, keywords=groups)
    pool = list(unique.values())
    # Balance by source before sampling, so large M9 manuals cannot dominate.
    buckets = defaultdict(list); rng = random.Random(args.seed)
    for row in pool: buckets[row['source']].append(row)
    for rows in buckets.values(): rng.shuffle(rows)
    selected = []
    while len(selected) < min(args.limit, len(pool)):
        for source in sorted(buckets):
            if buckets[source] and len(selected) < args.limit: selected.append(buckets[source].pop())
    uf = UnionFind(len(selected)); groups = {}; duplicate_clauses = {}
    for i, row in enumerate(selected):
        # Adjacent four-page blocks plus recurring headings and exact substantive
        # clauses form indivisible connected groups. No random per-question split.
        keys = [(row['source'], 'page_block', (row['page']-1)//4),
                (row['source'], 'heading', norm(row['title']))]
        for key in keys:
            if key in groups: uf.join(i, groups[key])
            else: groups[key] = i
        for clause in re.split(r'[。；！]', row['reference_answer']):
            key = norm(clause)
            if len(key) >= 35:
                if key in duplicate_clauses: uf.join(i, duplicate_clauses[key])
                else: duplicate_clauses[key] = i
    grouped = defaultdict(list)
    for i, row in enumerate(selected): grouped[uf.find(i)].append(row)
    by_source = defaultdict(list)
    for rows in grouped.values(): by_source[rows[0]['source']].append(rows)
    splits = dict(train=[], validation=[], test=[])
    for source, source_groups in sorted(by_source.items()):
        rng.shuffle(source_groups)
        total = sum(len(g) for g in source_groups); counts = Counter()
        for rows in sorted(source_groups, key=len, reverse=True):
            # Largest-deficit allocation to 70/15/15 within each source.
            split = max(splits, key=lambda s: {'train':.70,'validation':.15,'test':.15}[s]*total-counts[s])
            counts[split] += len(rows)
            group_id = digest('|'.join(sorted(f"{r['source']}:{r['page']}:{r['title']}" for r in rows)))[:16]
            for row in rows:
                row.update(id='syn-'+digest(row['source']+str(row['page'])+row['question'])[:16],
                           split=split, group_id=group_id, provenance='synthetic_heading_question_source_quote',
                           label_quality='silver_requires_human_review', expected_status='generated',
                           reference_pages=[row.pop('page')], answer_direction='依据所引原文解释该功能；保留步骤、条件、否定和数值。')
                splits[split].append(row)
    args.output.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, rows in splits.items():
        rows.sort(key=lambda r:r['id'])
        path = args.output/(name+'.jsonl')
        path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = dict(schema_version=1, seed=args.seed, created='2026-10-26',
        teammate_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        candidate_count=len(pool), total=sum(map(len,splits.values())), split_counts={s:len(r) for s,r in splits.items()},
        source_counts={s:dict(Counter(r['source'] for r in rows)) for s,rows in splits.items()},
        categories={s:dict(Counter(r['category'] for r in rows)) for s,rows in splits.items()},
        file_sha256=hashes, source_manifest=json.loads((args.index/'manifest.json').read_text(encoding='utf-8')),
        limitations=['Synthetic heading questions are not real user traffic or independently human-labelled gold.',
                    'Keyword coverage is a regression proxy, not semantic correctness.',
                    'Knowledge base contains all manuals at inference; only supervision is split.',
                    'Page blocks, repeated headings and exact long clauses are grouped; paraphrased cross-topic overlap may remain.'])
    dump(args.output/'manifest.json',manifest)
    print(json.dumps({k:manifest[k] for k in ('candidate_count','total','split_counts','categories')},ensure_ascii=False,indent=2))


if __name__ == '__main__': main()
