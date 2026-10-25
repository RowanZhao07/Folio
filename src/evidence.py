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
from .intent import parse_intent,content_terms,topic_terms,procedural_question,question_parts,requested_toggle,search_aliases

def norm(text):return re.sub(r'\s+','',text).lower()

def title_key(text):
    return norm(re.sub(r'^\d+(?:\.\d+)*[.．、 ]*', '', text)).rstrip('：:')

STEP = r'^(?:步骤\s*)?\d+(?:[.．、)](?!\d)|\s)(?!\d)'
PROCEDURE = STEP+r'|^[a-z][.、)]\s*|^[①②③④⑤⑥⑦⑧⑨]'


def has_action(action,text):
    alternatives={'保存':r'保存|存储|存放|储存','导出':r'导出|传输|拷贝','连接':r'连接|配对'}
    return bool(re.search(alternatives.get(action,re.escape(action)),text))


def credible_heading(line,following=''):
    # Short mixed-case OCR logo fragments must not split an ongoing procedure.
    return bool(re.search(r'[\u4e00-\u9fff]',line) or len(line)>12 or
                (re.match(r'此(?:时|模式)',following.strip()) and re.fullmatch(r'[A-Za-z][A-Za-z -]{1,12}',line)))


def join_wrapped_headings(lines):
    result=[];n=0
    while n<len(lines):
        text=lines[n].strip()
        if (n+2<len(lines) and 5<=len(text)<=44 and not re.search(r'[，。；,;!?？！]',text) and
                not re.match(PROCEDURE,text) and re.fullmatch(r'[\u4e00-\u9fff]',lines[n+1].strip()) and
                re.match(r'^[•●]',lines[n+2].strip())):
            result.append(text+lines[n+1].strip());n+=2
        else:
            result.append(text);n+=1
    return result

def layout_headings(data_dir, sources, cache_dir=None):
    """Use PDF typography for boundaries, never as answer content; OCR falls back to text."""
    result={}
    if data_dir is None:return result
    signature=repr([(s,(data_dir/s).stat().st_size,(data_dir/s).stat().st_mtime_ns) for s in sorted(sources) if (data_dir/s).is_file()])
    cache=cache_dir/('headings-v7-'+hashlib.sha256(signature.encode()).hexdigest()[:16]+'.json') if cache_dir else None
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
                sizes=Counter();fonts=Counter()
                for line in lines:
                    for span in line['spans']:
                        sizes[round(span['size'],1)]+=len(span['text'])
                        fonts[span['font']]+=len(span['text'])
                if not sizes:continue
                body=sizes.most_common(1)[0][0]
                body_font=fonts.most_common(1)[0][0]
                for line in lines:
                    text=''.join(s['text'] for s in line['spans']).strip()
                    size=max(s['size'] for s in line['spans'])
                    # Labels printed inside menu/remote diagrams are often much
                    # larger than body type. Short Latin labels are not sections.
                    total_chinese=sum(len(re.findall(r'[\u4e00-\u9fff]',s['text'])) for s in line['spans'])
                    emphasized_chinese=sum(len(re.findall(r'[\u4e00-\u9fff]',s['text'])) for s in line['spans'] if s['font']!=body_font)
                    contrasting_font=total_chinese>0 and emphasized_chinese/total_chinese>=.8
                    emphasized=size>body*1.12 or (size>=body*.95 and contrasting_font and len(text)<=20)
                    if credible_heading(text) and 2<=len(text)<=45 and emphasized and not re.match(PROCEDURE,text) and not re.search(r'[。；，]',text):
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
    if (len(value)<=18 and not re.search(r'[%/\\]|\d.*[VvAaHh]',value) and
            re.match(r'^(?:开启后|关闭后|点击后|此时|此模式|当|可|您|在|使用|支持|不支持|设置|本功能|相比|提供|唤醒|按|长按|短按|同时)',following.strip())):
        return credible_heading(value,following)
    if len(value)<=12 and value.endswith('充电'):return True
    if value.endswith(('：',':')):return len(value)>=5
    if value.startswith('一键') and len(value)<=25:return True
    if len(value)>3 and re.match(r'^[•●]',following.strip()) and not re.match(r'^[•●]',value):return True
    if re.match(STEP,following.strip()) and re.match(r'^(?:步骤\s*)?1(?:[.、 ]|$)',following.strip()):return True
    return bool(re.search(r'^(?:单次|连续|静息).*(?:测量|检测|心率)$|^(?:激活|充电|导出|存储|固件升级|收纳|相机界面)$|^(?:发射器|接收器).{0,15}(?:设备|录音)$|^(?:连接|进入|保存|加载|取消|预约|安装|更换|暂停|退出|开启|关闭|自定义|测量|如何|拨打|接听|录制|调节|切换|控制).{2,22}$|注意事项$|App\s*主页$',value))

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
            lines=join_wrapped_headings(text.splitlines())
            if current and current.fragments[-1][0]!=page and re.match(r'\s*使用说明',text):flush()
            # Contents pages are navigation, not operational evidence.
            if re.search(r'^\s*目\s*录\s*$',text,re.M) or len(re.findall(r'^\s*\d{1,3}\s*$',text,re.M))>9:
                flush();continue
            for n,line in enumerate(lines):
                line=line.strip()
                if not line or re.fullmatch(r'\d{1,3}',line) or re.search(r'版权所有|Copyright|^©',line,re.I):continue
                if re.search(r'用户手册|系列用户指南',line) and len(line)<70:continue
                following=next((v for v in lines[n+1:n+4] if v.strip()),'')
                heading=credible_heading(line,following) and (is_heading(line,following) or (not re.match(r'^[•●\d]',line) and norm(line) in headings.get((source,page),set())))
                previous=lines[n-1].strip() if n else ''
                if re.search(r'版权所有|Copyright|^©|用户手册|用户指南',previous,re.I) or re.fullmatch(r'\d{1,3}',previous):previous=''
                # Two-character OCR feature headings may precede a brief limit
                # before step 1. A diagram button inside a numbered sequence is
                # not enough; require a prose introduction and a fresh step 1.
                if (re.fullmatch(r'[\u4e00-\u9fff]{2,4}',line) and len(following)>15 and
                        any(re.match(r'^1(?:[.、 ]|$)',v.strip()) for v in lines[n+1:n+4])):heading=True
                wrapped=(len(previous)>=20 and not re.search(r'[。；？！:：]$',previous) and
                    not re.match(PROCEDURE,line) and not re.match(r'^[•●]',line))
                if wrapped:heading=False
                continuation=re.match(r'^(\d+)[.．、) ]|^([②③④⑤⑥⑦⑧⑨])',following.strip())
                if (heading and current and continuation and
                        (continuation[2] or int(continuation[1])>1) and
                        any(re.search(PROCEDURE,t,re.M) for _,t in current.fragments)):
                    heading=False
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
        # Atomic passages supply ranking signals, while sections still preserve
        # procedure order. Long mixed sections cannot swamp a direct fact.
        self.atomic_index=BM25Index();self.atomic_sections={};self.atomic_units={}
        for section in self.sections:
            for page,text in section.fragments:
                for unit in self._units(text):
                    key=f'atomic:{len(self.atomic_sections)}'
                    self.atomic_index.add(Chunk(key,section.title+'\n'+unit,section.source,page,section.title))
                    self.atomic_sections[key]=section.id
                    self.atomic_units[key]={'text':unit,'source':section.source,'page_no':page,'title':section.title,'section':section.id}
        self.atomic_index.build()

    def plan(self,question,sources,raw_chunks,complex_query=False):
        # Normalize common wording; these are search synonyms, never answer text.
        intent=parse_intent(question);query=intent.query
        latest=query.split('；追问：')[-1]
        terms=content_terms(latest)
        actions=set(intent.actions)
        task_actions=actions-{'进入','取消','预约','暂停','恢复','退出'}
        topics=topic_terms(latest)
        # Only corpus-known nouns constrain matching; unknown domain terms are
        # handled by the support gate, while paraphrases remain retrievable.
        topics={t for t in topics if t in self.index.idf}
        hits=self.index.search(query,48,sources=sources or None)
        atomic_scores={};facet_sections=[]
        for part in [query]+question_parts(question):
            found=self.atomic_index.search(part,12,sources=sources or None)
            for ch,value in found:
                section_id=self.atomic_sections[ch.chunk_id]
                atomic_scores[section_id]=max(atomic_scores.get(section_id,0),value)
            specific=content_terms(part)-{'多久','长度','时间','速度','状态','什么','哪些','多少','时长'}
            if part!=query and specific and found:
                facet_sections.append(self.atomic_sections[found[0][0].chunk_id])
        seen_sections={c.chunk_id for c,_ in hits}
        for section_id in atomic_scores:
            if section_id not in seen_sections:
                section=self.sections[int(section_id.split(':')[1])]
                hits.append((self.index.chunks[section.ordinal],0))
        seen={c.chunk_id for c,_ in hits}
        for c in self.index.chunks:
            key=title_key(c.section)
            if c.chunk_id not in seen and (not sources or c.source in sources) and len(key)>=2 and key in norm(latest):
                hits.append((c,0))
        seeds={(c.source,c.page_no) for c in raw_chunks[:3]}
        ranked=[]
        for c,score in hits:
            if intent.conflicts(c.section):continue
            if not any(not intent.conflicts(u) for u in self._units(c.text)):continue
            if task_actions and not any(has_action(a,c.text) for a in task_actions):continue
            section=self.by_id[c.chunk_id];title=title_key(section.title)
            exclusive={'保存','加载','重置'}
            target=actions&exclusive
            title_actions=set(parse_intent(section.title).actions)&exclusive
            if target and title_actions and not target&title_actions:continue
            title_terms=set(tokenize(section.title));overlap=terms&title_terms
            generic_title=title in {'飞行器','设备','产品','使用说明','操作使用','简介','功能','系统','说明'}
            exact=bool(len(title)>=2 and title in norm(latest) and not generic_title)
            title_strength=sum(self.index.idf.get(t,1) for t in overlap)
            action_matches=sum(a in title for a in actions)
            exact_boost=(55 if not actions or action_matches else 35) if exact else 0
            quantitative=bool(re.search(r'多久|多少|多长|时长|间隔|频率|几位',latest))
            if quantitative:exact_boost=0
            value=score*.55+atomic_scores.get(section.id,0)*1.8+title_strength*2+exact_boost+action_matches*5+(4 if (c.source,c.page_no) in seeds else 0)
            conditions=re.findall(r'忘记|遗失|损坏|无法|失败|没有响应',latest)
            if conditions:
                value+=sum(22 for condition in conditions if (re.search(r'无法|失败|异常',c.text) if condition in {'无法','失败'} else condition in c.text))
            if re.search(r'吗|能否|是否|还能',latest):
                context=content_terms(query)
                restrictions=[u for u in self._units(c.text) if re.search(r'不可用|无法|不支持|不能|不得',u)]
                if any(sum(t in search_aliases(norm(u)) for t in context)>=2 for u in restrictions):value+=42
            destination=re.search(r'(?:切换到|切换为|换成|改用|改为)([^，。；?？]{2,12})',latest)
            if destination:
                targets=content_terms(destination[1])
                if targets:
                    ratio=sum(t in norm(c.text) for t in targets)/len(targets)
                    value=value*(.25+.75*ratio)+40*ratio
            if re.search(r'吗|能否|是否|速度等级',latest) and '导出' in title and not re.search(r'导出|传输|拷贝|导入|下载',latest):value*=.5
            if requested_toggle(latest)=='off':
                if re.search(r'关闭|取消勾选|关掉',c.text):value+=40
                elif re.search(r'勾选|开启',c.text):value*=.3
            # A named app, protocol or data format is stronger evidence than a
            # shared generic verb such as printing or connecting.
            identifiers=re.findall(r'\b[a-zA-Z][a-zA-Z0-9-]{2,}\b',latest)
            if identifiers:
                identifier_key=re.sub(r'[^a-z0-9]','',c.text.lower())
                matches=sum(re.sub(r'[^a-z0-9]','',v.lower()) in identifier_key for v in identifiers)
                value=value*(.35+.65*matches/len(identifiers))+matches*12
            # Conditions such as elapsed time or a recording format distinguish
            # a specific instruction from a generic troubleshooting section.
            quantities=re.findall(r'\d+(?:\.\d+)?\s*(?:[×x*]\s*\d+|°|小时|分钟|秒|天|周|个月|刻度|ghz|gb|[- ]?bit)',latest,re.I)
            if quantities:
                text_key=norm(c.text)
                matches=sum(norm(value) in text_key for value in quantities)
                value=value*(.45+.55*matches/len(quantities))+matches*12
            if quantitative:
                factual=bool(re.search(r'\d',c.text))
                value+=25 if factual else -25
                # A short illustration label is not a maintenance interval or
                # a parameter. Require the requested data kind in the body.
                if re.search(r'多久|频率',latest) and re.search(r'每\s*\d|\d+\s*(?:小时|分钟|天|周|个月)',c.text):value+=25
                if re.search(r'\d+\s*(?:小时|分钟|天|周|个月|克|字符|%)|\d+\s*[-~～]\s*\d+',c.text):value+=35
            if topics:
                matched=sum(t in norm(c.text) for t in topics)
                value*=.55+.45*matched/len(topics)
            for qualifier in intent.qualifiers:
                if qualifier in c.text:value+=12
                elif qualifier in {'第一次','单次','连续','独立'}:value*=.65
            if '目录' in c.text[:30] or c.text.count('...')>3:value*=.1
            ranked.append((value,section,c,exact))
        ranked.sort(key=lambda r:-r[0])
        if not ranked:return [c for c in raw_chunks if not intent.conflicts(c.text) and (not task_actions or any(a in c.text for a in task_actions))],[]
        primary=ranked[0];chosen=[primary]
        # Named alternatives are separate requested subjects, not competing
        # candidates. A strong first title must not hide the other named modes.
        named=[item for item in ranked if item[3]]
        comparing=bool(re.search(r'区别|对比|比较|分别|[、].*(?:和|与)|有什么不同',latest))
        if comparing and len({title_key(item[1].title) for item in named})>1 and max(item[0] for item in named)>=primary[0]*.7:
            chosen=list({item[1].id:item for item in named[:6]}.values())
        for wanted in facet_sections:
            extra=next((item for item in ranked if item[1].id==wanted),None)
            if extra and extra[0]>=primary[0]*.45 and wanted not in {item[1].id for item in chosen} and len(chosen)<4:
                chosen.append(extra)
        if not re.search(STEP,primary[2].text,re.M) and re.search(r'怎么|如何|步骤|完整|流程|顺序|准备|条件|前提|要求',query):
            title_terms=set(tokenize(primary[1].title))
            for following in self.sections[primary[1].ordinal+1:primary[1].ordinal+3]:
                if following.source!=primary[1].source:break
                text='\n'.join(t for _,t in following.fragments)
                if task_actions and not any(has_action(a,text) for a in task_actions):continue
                shared={t for t in (title_terms|topics)&set(tokenize(following.title)) if len(t)>1}
                if shared and re.search(STEP,text,re.M) and not intent.conflicts(text):
                    chosen.append((0,following,self.index.chunks[following.ordinal],False));break
        covered=set(tokenize(primary[2].text))
        phases=set(re.findall(r'入水前|出水后|保存|加载|激活|升级',query))
        # Explicit section names (a specific jam location or measurement mode)
        # prevent adjacent, similarly named procedures from leaking into answers.
        anchored=primary[3] and len(title_key(primary[1].title))>=2
        if not anchored:
            for item in ranked[1:]:
                if len(chosen)>=3:break
                if item[1].id in {v[1].id for v in chosen}:continue
                new_phase=any(p in item[1].title and not any(p in c[1].title for c in chosen) for p in phases) and len(phases)>1
                if task_actions and not new_phase and not any(has_action(a,item[2].text) for a in task_actions):continue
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
                if (shared or short_intro) and previous.source==item[1].source and len(text)<800 and not re.search(STEP,text,re.M) and re.search(r'仅支持|前提|使用.{0,8}前|版本.*以上|确保',text) and not intent.conflicts(text):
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
                    title_only=norm(unit) in {norm(section.title)+suffix for suffix in ('','方法','提示','说明')}
                    # A declarative control heading supplies the relation for a
                    # short bullet such as "turn the steering wheel".
                    relation_header=title_only and bool(re.search(r'通过.{0,20}(?:退出|暂停|恢复|启用|关闭)',section.title))
                    if title_only and not relation_header:continue
                    if intent.conflicts(unit):continue
                    units.append({'id':len(units)+1,'text':unit,'citation':citation,'section':section.id,
                                  'title':section.title,'procedure':bool(re.match(PROCEDURE,unit)) and not bool(re.match(r'^\d{1,3}\s+\d{1,3}\b',unit))})
        units=self.focus_units(question,units)
        # Missing inline glyphs can leave "long-press [blank] key" in native
        # extraction. Recover the actual timing from the product's control
        # legend, rather than inventing a button name or a duration.
        if any(re.search(r'(?:长按|短按|按下|点击)\s*键',u['text']) for u in units):
            targets=content_terms(latest)
            for hit,_ in self.atomic_index.search(latest,16,sources=sources or None):
                record=self.atomic_units[hit.chunk_id];body=record['text']
                if not re.search(r'长按\s*\d+\s*(?:[sS]|秒)',body):continue
                if not any(word in norm(body) for word in targets if len(word)>=2):continue
                if any(norm(body)==norm(u['text']) for u in units):continue
                c=Chunk(f"control:{hit.chunk_id}",body,record['source'],record['page_no'],record['title'])
                chunks.append(c)
                units.append({'id':len(units)+1,'text':body,'citation':len(chunks),'section':record['section'],
                    'title':record['title'],'procedure':False,'focused':True,'required':True})
                break
        unique=[];seen={}
        for unit in units:
            key=norm(unit['text'])
            if key in seen:
                seen[key]['required']=bool(seen[key].get('required') or unit.get('required'))
                continue
            seen[key]=unit;unique.append(unit)
        return chunks,[{**u,'id':n} for n,u in enumerate(unique[:48],1)]

    def focus_units(self,question,units):
        """Bound model choices to the requested fact or operation, preserving steps."""
        if not units:return []
        current=parse_intent(question).query.split('；追问：')[-1]
        clauses=question_parts(question)
        if re.search(r'优先.{0,12}(?:哪个|哪种|哪一|使用)|默认优先',current):
            priority=[u for u in units if '优先' in u['text']]
            if priority:return [{**u,'id':n,'focused':True,'required':True} for n,u in enumerate(priority,1)]
        condition=re.search(r'(?:如果|若|当)([^，。；?？]{3,25})',current)
        if condition and re.search(r'还是|能否|是否',current) and not procedural_question(current):
            target=content_terms(condition[1]);matches=[]
            for u in units:
                if target and all(t in norm(u['text']) for t in target):matches.append(u)
            if matches:
                best=min(matches,key=lambda u:len(u['text']))
                headers=[u for u in units if u['section']==best['section'] and norm(u['text'])==norm(u['title'])]
                selected=headers+[best]
                return [{**u,'id':n,'focused':True,'required':True} for n,u in enumerate(selected,1)]
        if re.search(r'检查|解决|怎么办|处理',current) and any(u['procedure'] for u in units) and len({u['section'] for u in units})==1:
            return [{**u,'focused':True,'required':True} for u in units]
        if re.search(r'完成后',current) and not re.search(r'完整|依次|顺序|流程',current):
            remaining=current.split('完成后',1)[1]
            selected=set(self.fallback_units(remaining,units))
            if selected:
                return [{**u,'id':n,'focused':True,'required':True} for n,u in enumerate((u for u in units if u['id'] in selected),1)]
        if len(clauses)==1 and procedural_question(current) and not re.search(r'完整|依次|顺序|流程',current) and not any(u['procedure'] for u in units) and len({u['section'] for u in units})==1 and len(units)<=8:
            instructions=[u for u in units if re.search(r'点击|长按|短按|拖动|轻滑|下滑|上滑|左滑|右滑|打开|进入|选择|输入|按下|安装|扫描|根据.{0,12}提示',norm(u['text']))]
            if instructions:return [{**u,'id':n,'focused':True,'required':True} for n,u in enumerate(instructions,1)]
        # Explicit complete/multi-phase requests retain their planned sections.
        if re.search(r'完整|流程|顺序|依次|分别|怎么操作|入水前.*出水后|保存.*加载|激活.*升级',current):
            return units
        if re.search(r'区别|对比|比较|有什么不同',current):
            return [{**u,'focused':True,'required':True} for u in units]
        quantities=re.findall(r'\d+(?:\.\d+)?\s*(?:[×x*]\s*\d+|°|小时|分钟|秒|天|周|个月|刻度|ghz|gb|[- ]?bit)',current,re.I)
        # Once the planner has isolated a small coherent operation, answer every
        # subquestion, including limits above/below the numbered procedure.
        if len(clauses)>1 and not quantities and not re.search(r'地址|网址|网站',current) and len(units)<=12 and len({u['section'] for u in units})<=2:
            return [{**u,'focused':True,'required':True} for u in units]
        if len(clauses)>1 and not quantities and not re.search(r'地址|网址|网站',current):
            selected=set()
            for clause in clauses:selected.update(self.fallback_units(clause,units))
            if procedural_question(clauses[0]):
                groups={u['section'] for u in units if u['id'] in selected and u['procedure']}
                selected.update(u['id'] for u in units if u['section'] in groups and u['procedure'])
            if selected:
                chosen=[u for u in units if u['id'] in selected]
                return [{**u,'id':n,'focused':True,'required':True} for n,u in enumerate(chosen,1)]
        if len(clauses)>1 and not quantities and len(units)<=6 and len({u['section'] for u in units})==1 and not any(u['procedure'] for u in units):
            return [{**u,'focused':True} for u in units]
        selected=set(self.fallback_units(question,units))
        if not selected:return units
        clause_required=set()
        if len(clauses)>1:
            # A format/quantity subquestion must not erase a separately asked
            # operation. Pick its direct instruction independently, then retain
            # it alongside the numeric facts through model selection.
            for clause in clauses:
                if not procedural_question(clause):continue
                ids=set(self.fallback_units(clause,units))
                direct={u['id'] for u in units if u['id'] in ids and re.search(r'长按|短按|按下|点击|选择|打开|进入|开始|停止',u['text'])}
                clause_required.update(direct or ids)
        for alternative in re.split(r'或者|或是|以及',current):
            if alternative!=current:selected.update(self.fallback_units(alternative,units))
        actions=set(parse_intent(current).actions)
        if len(actions)>1:
            for action in actions:
                matching=[u for u in units if action in norm(u['text'])]
                selected.update(self.fallback_units(current,matching))
        if quantities:
            matching={u['id'] for u in units if any(norm(q) in norm(u['text']) for q in quantities)}
            if matching:
                selected.update(matching)
                kinds={re.sub(r'[\d.\s-]','',q.lower()) for q in quantities}
                for u in units:
                    other=re.findall(r'\d+(?:\.\d+)?\s*(?:[×x*]\s*\d+|°|小时|分钟|秒|天|周|个月|刻度|ghz|gb|[- ]?bit)',u['text'],re.I)
                    same_kind=any(re.sub(r'[\d.\s-]','',q.lower()) in kinds for q in other)
                    if same_kind and u['id'] not in matching:selected.discard(u['id'])
        selected.update(clause_required)
        if procedural_question(current) and not quantities:
            sections={u['section'] for u in units if u['id'] in selected}
            selected.update(u['id'] for u in units if u['section'] in sections and u['procedure'])
            selected_sections={u['section'] for u in units if u['id'] in selected}
            selected.update(u['id'] for u in units if u['section'] in selected_sections and re.search(r'请勿|禁止|警告|务必',u['text']))
        target=actions&{'保存','加载','重置'}
        action_sections={u['section'] for u in units if u['procedure'] and target and target.intersection(parse_intent(u.get('title','')).actions)}
        if action_sections:
            selected={u['id'] for u in units if u['section'] in action_sections and u['procedure']}
        if re.search(r'前提|条件|要求',current):
            selected.update(u['id'] for u in units if re.search(r'仅支持|必须|需要|确保|版本.{0,12}以上',u['text']))
        if re.search(r'限制|注意事项',current):
            sections={u['section'] for u in units if u['id'] in selected}
            selected.update(u['id'] for u in units if u['section'] in sections and re.search(r'不能|不得|建议|不超过|小于|时长|仅支持|请勿',u['text']))
        if re.search(r'仍|全部.{0,8}后',current) and not procedural_question(current):
            conditions={u['id'] for u in units if u['id'] in selected and not u['procedure'] and re.match(r'^[•●]?\s*(?:如果|若|当)',u['text'])}
            if conditions:selected=conditions
        if re.search(r'访问|登录|网址|网站',current) and re.search(r'地址|网址|网站',current):
            urls=[u for u in units if re.search(r'(?:https?://)?[a-z0-9-]+\.(?:[a-z0-9-]+\.)*[a-z]{2,}',u['text'],re.I)]
            if urls:
                selected.add(min(urls,key=lambda u:min(abs(u['id']-i) for i in selected))['id'])
        focused=[u for u in units if u['id'] in selected]
        return [{**u,'id':n,'focused':True,'required':u['id'] in clause_required or bool(quantities and any(norm(q) in norm(u['text']) for q in quantities))} for n,u in enumerate(focused,1)]

    def support(self,question,chunks):
        """Unknown query terms count as missing evidence instead of zero IDF."""
        query=parse_intent(question).query.split('；追问：')[-1]
        terms=content_terms(query);text=' '.join(c.text for c in chunks)
        compact=re.sub(r'[^a-z0-9\u4e00-\u9fff]','',text.lower())
        identifiers=compact+re.sub(r'[^a-z0-9]','', ' '.join(c.source.lower() for c in chunks))
        missing_ascii=[t for t in re.findall(r'\b[a-zA-Z][a-zA-Z0-9]{2,}\b',query) if t.lower() not in identifiers]
        # Menu names and technical identifiers require literal grounding. Pure
        # Chinese paraphrases can still pass through partial lexical coverage.
        supported={t for t in terms if re.sub(r'\W','',t) in compact}
        weights={t:max(self.index.idf.get(t,6),1) for t in terms}
        coverage=sum(weights[t] for t in supported)/max(sum(weights.values()),1)
        return {'ok':bool(chunks) and not missing_ascii and (not terms or coverage>=.22),
                'coverage':round(coverage,3),'missing_identifiers':missing_ascii}

    def fallback_units(self,question,units):
        """A failed selector may expose only directly matching evidence units."""
        query=parse_intent(question).query.split('；追问：')[-1]
        terms=content_terms(query)
        compact=lambda value:re.sub(r'[^a-z0-9\u4e00-\u9fff]','',search_aliases(value).lower())
        weights={t:max(self.index.idf.get(t,6),1) for t in terms}
        total=max(sum(weights.values()),1)
        ranked=[]
        for unit in units:
            text=compact(unit['text']);title=compact(unit.get('title',''))
            score=sum(w*(1 if compact(t) in text else .8) for t,w in weights.items() if compact(t) in text or compact(t) in title)/total
            if not any(compact(t) in text for t in weights) and len(text)<25 and not re.search(r'\d',text) and not unit.get('procedure'):
                score*=.2
            anchor=question.split('；追问：')[0] if '；追问：' in question else ''
            anchors=content_terms(anchor)
            if anchors:score+=.2*sum(compact(t) in text for t in anchors)/len(anchors)
            if re.search(r'多久|多少|多长|几[位张次秒小时]|频率|时长|长度|上限|比例',query) and re.search(r'\d|一|两|三|四|五|六|七|八|九|十',text):score+=.12
            ranked.append((score,unit['id']))
        best=max((score for score,_ in ranked),default=0)
        if best<.3:return []
        return sorted(i for score,i in sorted(ranked,reverse=True)[:4] if score>=max(.3,best*.75))

    @staticmethod
    def _units(text):
        # Joining wrapped lines preserves the original text while avoiding partial
        # sentences. Ordered steps remain atomic (including their conditions).
        lines=[line.strip() for line in text.splitlines() if line.strip()]
        # Maintenance tables often extract vertically: component, cleaning
        # period, replacement period. Preserve each contiguous row as an atomic
        # fact instead of attaching neighboring components to the answer.
        period=r'^(?:每\s*\d|按需(?:清理|清洁|更换))'
        if sum(bool(re.match(period,line)) for line in lines)>=3 and not any(re.match(PROCEDURE,line) for line in lines):
            rows=[];row=[]
            for n,line in enumerate(lines):
                start=(2<=len(line)<=20 and not re.match(period,line) and n+1<len(lines) and re.match(period,lines[n+1]))
                if start and row:rows.append(' '.join(row));row=[]
                row.append(line)
            if row:rows.append(' '.join(row))
            return [r for r in rows if len(r)>5]
        blocks=[];current=''
        for line in text.splitlines():
            if re.search(r'^第.+章|用户手册|用户指南',line.strip()) and len(line.strip())<70:
                continue
            if re.fullmatch(r'\d+\.\s*操作使用',line.strip()):continue
            start=bool(re.match(STEP+r'|^[•●①②③④⑤⑥⑦⑧⑨]|^[a-z][.、)]',line))
            if start and current:blocks.append(current.strip());current=''
            current+=(' ' if current else '')+line
        if current:blocks.append(current.strip())
        result=[]
        for block in blocks:
            numbered=bool(re.match(PROCEDURE+r'|^[•●]',block))
            # Keep a numbered action intact, including its conditions. Prose and
            # bullets become sentence-sized units so unrelated facts stay apart.
            if not numbered:
                parts=re.split(r'(?<=[。！？])\s*',block)
                result.extend(p for p in parts if len(p)>5 and not re.fullmatch(r'[\d\s.s秒]+',p))
            elif len(block)>5:result.append(block)
        return result

def render_units(units,selected,complete=None,include_notes=False):
    ids={i for i in selected if isinstance(i,int) and 1<=i<=len(units)}
    # A numbered procedure is indivisible. This is a visible completeness rule,
    # not a fabricated model claim: every added line comes from the same section.
    procedures={u['section'] for u in units if u['procedure']}
    groups={u['section'] for u in units if u['id'] in ids and
            ((u['procedure'] and complete is not False) or
             (complete and (u['section'] in procedures or re.match(r'^[•●]',u['text']))))}
    ids.update(u['id'] for u in units if u['section'] in groups and u['procedure'])
    if include_notes:
        ids.update(u['id'] for u in units if u['section'] in groups and re.match(r'^[•●]',u['text']))
    chosen=[u for u in units if u['id'] in ids]
    return '\n\n'.join(f"{u['text']} [{u['citation']}]" for u in chosen),sorted(ids)
