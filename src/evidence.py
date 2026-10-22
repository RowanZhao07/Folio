"""Page-aware section retrieval and bounded, verbatim answer units.

The original vector index remains the semantic candidate source. This second,
in-memory index recovers complete sections across chunk/page boundaries.
"""
from dataclasses import dataclass
import re
import hashlib
import json
from .chunker import Chunk
from .indexer import BM25Index
from .tokenizer import tokenize
from collections import Counter
from .intent import parse_intent,content_terms,topic_terms

def norm(text):return re.sub(r'\s+','',text).lower()

def title_key(text):
    return norm(re.sub(r'^\d+(?:\.\d+)*[.．、 ]*', '', text)).rstrip('：:')

STEP = r'^(?:步骤\s*)?\d+(?:[.．、)](?!\d)|\s)(?!\d)'

def layout_headings(data_dir, sources, cache_dir=None):
    """Use PDF typography for boundaries, never as answer content; OCR falls back to text."""
    result={}
    if data_dir is None:return result
    signature=repr([(s,(data_dir/s).stat().st_size,(data_dir/s).stat().st_mtime_ns) for s in sorted(sources) if (data_dir/s).is_file()])
    cache=cache_dir/('headings-'+hashlib.sha256(signature.encode()).hexdigest()[:16]+'.json') if cache_dir else None
    if cache and cache.is_file():
        try:return {(s,p):set(t) for s,p,t in json.loads(cache.read_text('utf8'))}
        except (ValueError,OSError):pass
    import pymupdf
    for source in sources:
        path=data_dir/source
        if not path.is_file():continue
        with pymupdf.open(path) as document:
            for page_no,page in enumerate(document,1):
                lines=[l for b in page.get_text('dict',flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES)['blocks'] for l in b.get('lines',[])]
                sizes=Counter()
                for line in lines:
                    for span in line['spans']:sizes[round(span['size'],1)]+=len(span['text'])
                if not sizes:continue
                body=sizes.most_common(1)[0][0]
                for line in lines:
                    text=''.join(s['text'] for s in line['spans']).strip()
                    size=max(s['size'] for s in line['spans'])
                    if 2<=len(text)<=45 and size>body*1.12 and not re.match(STEP,text) and not re.search(r'[。；，]',text):
                        result.setdefault((source,page_no),set()).add(norm(text))
    if cache:
        cache.parent.mkdir(parents=True,exist_ok=True)
        cache.write_text(json.dumps([(s,p,sorted(t)) for (s,p),t in result.items()],ensure_ascii=False),'utf8')
    return result

def is_heading(line,following=''):
    value=line.strip()
    if re.match(r'^[•●]',value):return False
    if not 2<=len(value)<=45 or re.search(r'[，。；,;!?？！]',value):return False
    if re.search(r'用户手册|用户指南|版权所有|Copyright|^第.+章',value,re.I):return False
    if re.fullmatch(r'[\d.\s]+',value):return False
    if value.rstrip('：:') in {'提示','注意','警告','方法','温馨提示','步骤','说明','注','注意事项','步骤如下','操作步骤','设置步骤为'}:return False
    if re.match(r'^\d+(?:\.\d+)+\.?\s*\D',value):return True
    if re.match(r'^\d+、',value) and len(value)<=22:return True
    if re.match(STEP,value):return False
    if len(value)<=12 and value.endswith('充电'):return True
    if value.endswith(('：',':')):return len(value)>=5
    if len(value)>3 and re.match(r'^[•●]',following.strip()) and not re.match(r'^[•●]',value):return True
    if re.match(STEP,following.strip()) and re.match(r'^(?:步骤\s*)?1(?:[.、 ]|$)',following.strip()):return True
    return bool(re.search(r'^(?:单次|连续|静息).*(?:测量|检测|心率)$|^(?:激活|充电|导出|存储|固件升级|收纳|相机界面)$|^(?:发射器|接收器).{0,15}(?:设备|录音)$|^(?:连接|进入|保存|加载|取消|预约|安装|更换|暂停|退出|开启|关闭|自定义|测量|如何).{2,22}$|注意事项$|App\s*主页$',value))

def join_overlaps(text,addition):
    if addition in text:return text
    for n in range(min(len(text),len(addition),250),9,-1):
        if text.endswith(addition[:n]):return text+addition[n:]
    return text+'\n'+addition if text else addition

@dataclass
class Section:
    id:str
    source:str
    title:str
    fragments:list
    ordinal:int

class EvidencePlanner:
    def __init__(self,index,data_dir=None,cache_dir=None):
        pages={}
        for c in index.chunks:
            key=(c.source,c.page_no);pages[key]=join_overlaps(pages.get(key,''),c.text)
        headings=layout_headings(data_dir,{c.source for c in index.chunks},cache_dir)
        page_cache=cache_dir/'pages.json' if cache_dir else None
        if page_cache and page_cache.is_file():
            for page in json.loads(page_cache.read_text('utf8')):
                key=(page['source'],page['page_no'])
                pages[key]=page['text']
                # Large two-character OCR labels are often illustrated buttons.
                # Real short section titles can still be inferred from step 1.
                headings.setdefault(key,set()).update(norm(h) for h in page.get('headings',[]) if len(h)>=3)
        self.sections=[];current=None
        def flush():
            nonlocal current
            if current and sum(len(t) for _,t in current.fragments)>=8:self.sections.append(current)
            current=None
        for (source,page),text in sorted(pages.items()):
            if current and current.source!=source:flush()
            lines=text.splitlines()
            if current and current.fragments[-1][0]!=page and re.match(r'\s*使用说明',text):flush()
            # Contents pages are navigation, not operational evidence.
            if re.search(r'^\s*目\s*录\s*$',text,re.M) or len(re.findall(r'^\s*\d{1,3}\s*$',text,re.M))>9:
                flush();continue
            for n,line in enumerate(lines):
                line=line.strip()
                if not line or re.fullmatch(r'\d{1,3}',line) or re.search(r'版权所有|Copyright|^©',line,re.I):continue
                if re.search(r'用户手册|系列用户指南',line) and len(line)<70:continue
                following=next((v for v in lines[n+1:n+4] if v.strip()),'')
                heading=is_heading(line,following) or (not re.match(r'^[•●\d]',line) and norm(line) in headings.get((source,page),set()))
                if heading:flush()
                if current is None:
                    current=Section(f'section:{len(self.sections)}',source,line if heading else '',[],len(self.sections))
                if current.fragments and current.fragments[-1][0]==page:
                    p,t=current.fragments[-1];current.fragments[-1]=(p,t+'\n'+line)
                else:current.fragments.append((page,line))
                if sum(len(t) for _,t in current.fragments)>2600:flush()
        flush()
        merged=[]
        for section in self.sections:
            if merged and section.title and section.source==merged[-1].source and title_key(section.title)==title_key(merged[-1].title) and section.fragments[0][0]==merged[-1].fragments[-1][0]+1:
                merged[-1].fragments.extend(section.fragments)
            else:merged.append(section)
        self.sections=merged
        for n,section in enumerate(self.sections):section.id=f'section:{n}';section.ordinal=n
        self.index=BM25Index();self.by_id={}
        for section in self.sections:
            text='\n'.join(t for _,t in section.fragments)
            c=Chunk(section.id,text,section.source,section.fragments[0][0],section.title)
            self.index.add(c);self.by_id[c.chunk_id]=section
        self.index.build()

    def plan(self,question,sources,raw_chunks,complex_query=False):
        # Normalize common wording; these are search synonyms, never answer text.
        intent=parse_intent(question);query=intent.query
        terms=set(tokenize(query));terms={t for t in terms if len(t)>1}
        latest=query.split('；追问：')[-1]
        actions=set(intent.actions)
        task_actions=actions-{'进入','取消','预约','暂停','恢复','退出'}
        topics=topic_terms(query)
        # Only corpus-known nouns constrain matching; unknown domain terms are
        # handled by the support gate, while paraphrases remain retrievable.
        topics={t for t in topics if t in self.index.idf}
        hits=self.index.search(query,24,sources=sources or None)
        seen={c.chunk_id for c,_ in hits}
        for c in self.index.chunks:
            key=title_key(c.section)
            if c.chunk_id not in seen and (not sources or c.source in sources) and len(key)>=4 and key in norm(query):
                hits.append((c,0))
        seeds={(c.source,c.page_no) for c in raw_chunks[:3]}
        ranked=[]
        for c,score in hits:
            if intent.conflicts(c.text):continue
            if task_actions and not any(a in c.text for a in task_actions):continue
            section=self.by_id[c.chunk_id];title=title_key(section.title)
            title_terms=set(tokenize(section.title));overlap=terms&title_terms
            exact=bool(len(title)>=4 and title in norm(query))
            title_strength=sum(self.index.idf.get(t,1) for t in overlap)
            action_matches=sum(a in title for a in actions)
            exact_boost=(30 if not actions or action_matches else 8) if exact else 0
            value=score+title_strength*1.7+exact_boost+action_matches*14+(2 if (c.source,c.page_no) in seeds else 0)
            if topics:
                matched=sum(t in norm(c.text) for t in topics)
                value*=.3+.7*matched/len(topics)
            for qualifier in intent.qualifiers:
                if qualifier in c.text:value+=12
                elif qualifier in {'第一次','单次','连续','独立'}:value*=.65
            if '目录' in c.text[:30] or c.text.count('...')>3:value*=.1
            ranked.append((value,section,c,exact))
        ranked.sort(key=lambda r:-r[0])
        if not ranked:return [c for c in raw_chunks if not intent.conflicts(c.text) and (not task_actions or any(a in c.text for a in task_actions))],[]
        primary=ranked[0];chosen=[primary]
        if not re.search(STEP,primary[2].text,re.M) and re.search(r'怎么|如何|步骤|完整|流程|顺序|准备|条件|前提|要求',query):
            title_terms=set(tokenize(primary[1].title))
            for following in self.sections[primary[1].ordinal+1:primary[1].ordinal+3]:
                if following.source!=primary[1].source:break
                text='\n'.join(t for _,t in following.fragments)
                if task_actions and not any(a in text for a in task_actions):continue
                shared={t for t in (title_terms|topics)&set(tokenize(following.title)) if len(t)>1}
                if shared and re.search(STEP,text,re.M) and not intent.conflicts(text):
                    chosen.append((0,following,self.index.chunks[following.ordinal],False));break
        covered=set(tokenize(primary[2].text))
        phases=set(re.findall(r'入水前|出水后|保存|加载|激活|升级',query))
        # Explicit section names (a specific jam location or measurement mode)
        # prevent adjacent, similarly named procedures from leaking into answers.
        anchored=primary[3] and len(title_key(primary[1].title))>=4 and (not actions or all(a in title_key(primary[1].title) for a in actions))
        if not anchored:
            for item in ranked[1:]:
                if len(chosen)>=3:break
                if item[1].id in {v[1].id for v in chosen}:continue
                new_phase=any(p in item[1].title and not any(p in c[1].title for c in chosen) for p in phases) and len(phases)>1
                if task_actions and not new_phase and not any(a in item[2].text for a in task_actions):continue
                if item[0]<primary[0]*.68 and not new_phase:continue
                if not complex_query and len(chosen)>=2:break
                title=item[1].title
                new_terms=(terms & set(tokenize(title)))-covered
                if not new_terms and not new_phase:continue
                if anchored and not complex_query:continue
                chosen.append(item)
        # Keep short prerequisites immediately preceding an operation. They often
        # live above a subheading, including on the previous PDF page.
        for item in list(chosen):
            n=item[1].ordinal
            if n:
                previous=self.sections[n-1]
                text='\n'.join(t for _,t in previous.fragments)
                shared={t for t in set(tokenize(previous.title))&set(tokenize(item[1].title)) if len(t)>1}
                short_intro=len(text)<180 and not re.search(STEP,text,re.M) and previous.fragments[-1][0]==item[1].fragments[0][0]
                if (shared or short_intro) and previous.source==item[1].source and len(text)<800 and re.search(r'仅支持|前提|使用.{0,8}前|版本.*以上|确保',text) and not intent.conflicts(text):
                    if previous.id not in {v[1].id for v in chosen}:
                        chosen.append((0,previous,self.index.chunks[n-1],False))
        # A continued procedure keeps original document order, never rank order.
        chosen.sort(key=lambda item:(item[1].source,item[1].ordinal))
        chunks=[];units=[];budget=5000 if complex_query else 2600
        for _,section,_,_ in chosen:
            for page,text in section.fragments:
                if len(text)>budget:continue
                budget-=len(text)
                c=Chunk(f'{section.id}:p{page}',text,section.source,page,section.title)
                chunks.append(c);citation=len(chunks)
                for unit in self._units(text):
                    if norm(unit) in {norm(section.title)+suffix for suffix in ('','方法','提示','说明')}:continue
                    if intent.conflicts(unit):continue
                    units.append({'id':len(units)+1,'text':unit,'citation':citation,'section':section.id,
                                  'title':section.title,'procedure':bool(re.match(STEP,unit))})
        return chunks,units[:48]

    def support(self,question,chunks):
        """Unknown query terms count as missing evidence instead of zero IDF."""
        query=parse_intent(question).query
        terms=content_terms(query);text=' '.join(c.text for c in chunks)
        compact=re.sub(r'[^a-z0-9\u4e00-\u9fff]','',text.lower())
        identifiers=compact+re.sub(r'[^a-z0-9]','', ' '.join(c.source.lower() for c in chunks))
        missing_ascii=[t for t in re.findall(r'\b[a-zA-Z][a-zA-Z0-9]{2,}\b',query) if t.lower() not in identifiers]
        # Menu names and technical identifiers require literal grounding. Pure
        # Chinese paraphrases can still pass through partial lexical coverage.
        supported={t for t in terms if re.sub(r'\W','',t) in compact}
        weights={t:max(self.index.idf.get(t,6),1) for t in terms}
        coverage=sum(weights[t] for t in supported)/max(sum(weights.values()),1)
        return {'ok':bool(chunks) and not missing_ascii and (not terms or coverage>=.25),
                'coverage':round(coverage,3),'missing_identifiers':missing_ascii}

    @staticmethod
    def _units(text):
        # Joining wrapped lines preserves the original text while avoiding partial
        # sentences. Ordered steps remain atomic (including their conditions).
        blocks=[];current=''
        for line in text.splitlines():
            start=bool(re.match(STEP+r'|^[•●①②③④⑤⑥⑦⑧⑨]|^[a-z][.、)]',line))
            if start and current:blocks.append(current.strip());current=''
            current+=(' ' if current else '')+line
        if current:blocks.append(current.strip())
        result=[]
        for block in blocks:
            if len(block)>360:
                parts=re.split(r'(?<=[。！？])\s*',block)
                result.extend(p for p in parts if len(p)>5)
            elif len(block)>5:result.append(block)
        return result

def render_units(units,selected,complete=False,include_notes=False):
    ids={i for i in selected if isinstance(i,int) and 1<=i<=len(units)}
    # A numbered procedure is indivisible. This is a visible completeness rule,
    # not a fabricated model claim: every added line comes from the same section.
    groups={u['section'] for u in units if u['id'] in ids and (u['procedure'] or complete or include_notes)}
    ids.update(u['id'] for u in units if u['section'] in groups and u['procedure'])
    if include_notes:
        ids.update(u['id'] for u in units if u['section'] in groups and re.match(r'^[•●]',u['text']))
    chosen=[u for u in units if u['id'] in ids]
    return '\n\n'.join(f"{u['text']} [{u['citation']}]" for u in chosen),sorted(ids)
