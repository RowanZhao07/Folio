"""Page-aware section retrieval and bounded, verbatim answer units.

The original vector index remains the semantic candidate source. This second,
in-memory index recovers complete sections across chunk/page boundaries.
"""
from dataclasses import dataclass
import re
import hashlib
import json
import pickle
from pathlib import Path
from tempfile import NamedTemporaryFile
from .chunker import Chunk
from .indexer import BM25Index
from .tokenizer import tokenize, restore_term_boundaries, clean_prose
from collections import Counter
from .intent import parse_intent,content_terms,topic_terms,procedural_question,question_parts,requested_toggle,search_aliases,requested_facets,overview_question,task_question
from .manual_overview import introductory_units, chapter_catalog, indexed_overviews
from .tables import PDFTableIndex
from .query_understanding import conditional_advice, DURATION, unused_state, MEASUREMENT

def norm(text):return re.sub(r'\s+','',text).lower()

def title_key(text):
    return norm(re.sub(r'^\d+(?:\.\d+)*[.．、 ]*', '', text)).rstrip('：:')

STEP = r'^(?:步骤\s*)?\d+(?:[.．、)](?!\d)|\s)(?!\d)'
PROCEDURE = STEP+r'|^[a-z][.、)]\s*|^[①②③④⑤⑥⑦⑧⑨]'
PAIRED_HEADING = re.compile(r'一?边([\u4e00-\u9fff]{1,7})[，,]\s*一?边([\u4e00-\u9fff]{1,7})')

# These describe the kind of answer requested, not new objects or technologies.
# A manual may provide "22:00–08:00" without literally using the noun "时段".
QUERY_ATTRIBUTES={
    '条件','前提','要求','限制','注意事项','区别','差异','不同点','相同点',
    '时间','时段','时长','间隔','周期','频率','长度','宽度','高度','尺寸','重量',
    '容量','数量','范围','上限','下限','单位','步骤','顺序','流程','方法','方式',
    '原因','作用','用途','效果','原理','位置','状态','情况','默认值','参数','规格',
    '故障','示例','例子','解释','颜色','档位','方向',
}

# A specific, grounded identifier may supply its explicitly named category.
# This does not equate every storage card to microSD or infer supported formats.
NAMED_CONCEPT_TYPES={
    '存储卡':r'(?<![a-z0-9])(?:microsd|sdhc|sdxc|sd|cfexpress|compactflash|tf)(?![a-z0-9])',
    '内存卡':r'(?<![a-z0-9])(?:microsd|sdhc|sdxc|sd|cfexpress|compactflash|tf)(?![a-z0-9])',
}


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
    # A small feature caption may introduce a paragraph with “X时，…”.
    # Match its explicit subject to distinguish the caption from wrapped prose.
    condition=re.match(r'^([\u4e00-\u9fff]{2,8})时[，,]', following.strip())
    if condition and condition[1] in value and 2 <= len(value) <= 20:
        if PAIRED_HEADING.fullmatch(value):
            return True
        if not re.search(r'[，。；：:,;!?？！]',value) and not re.match(PROCEDURE,value):
            return True
    if not 2<=len(value)<=45 or re.search(r'[，。；,;!?？！]',value):return False
    if re.search(r'用户手册|用户指南|版权所有|Copyright|^第.+章',value,re.I):return False
    if re.fullmatch(r'[\d.\s]+',value):return False
    if value.rstrip('：:') in {'提示','注意','警告','方法','温馨提示','步骤','说明','注','注意事项','步骤如下','操作步骤','设置步骤为'}:return False
    if re.match(r'^\d+(?:\.\d+)+\.?\s*\D',value):return True
    if re.match(r'^\d+、',value) and len(value)<=22:return True
    if re.match(STEP,value):return False
    if (len(value)<=18 and not re.search(r'[%/\\]|\d.*[VvAaHh]',value) and
            re.match(r'^(?:开启后|关闭后|点击|选择|轻触|滑动|此时|此模式|当|可|您|在|使用|支持|不支持|设置|本功能|相比|提供|唤醒|按|长按|短按|同时)',following.strip())):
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


def page_furniture(pages):
    """Find repeated page-edge labels and fragmented copyright watermarks.

    This is display metadata; original page/section text stays available for
    citation inspection. A repeated ordinary heading alone is not a footer.
    """
    labels={};candidates={};watermarks={}
    for key,text in pages.items():
        lines=[line.strip() for line in text.splitlines() if line.strip()]
        local=set()
        for n,line in enumerate(lines[-5:]):
            tail=lines[-5:]
            adjacent=(n>0 and re.fullmatch(r'\d{1,3}',tail[n-1])) or (n+1<len(tail) and re.fullmatch(r'\d{1,3}',tail[n+1]))
            if adjacent and re.fullmatch(r'[\u4e00-\u9fff]{2,12}',line):local.add(line)
        candidates[key]=local
        counts=labels.setdefault(key[0],Counter())
        counts.update(local)
        end=len(lines)
        while end and re.search(r'版权所有|Copyright|^©|^@\s*20\d\d$|^\d{1,3}$',lines[end-1],re.I):end-=1
        start=end
        while start and re.fullmatch(r'[A-Za-z ]{2,24}',lines[start-1]):start-=1
        fragments=lines[start:end]
        if end<len(lines) and len(fragments)>=3 and len(set(fragments))<len(fragments):
            watermarks[key]=set(lines[start:])
    return {key:{'labels':{t for t in values if labels[key[0]][t]>=3},'watermark':watermarks.get(key,set())}
            for key,values in candidates.items()}


def display_passage(text,furniture):
    """Remove only recognised trailing furniture from an answer excerpt."""
    lines=text.splitlines();removed_watermark=False
    labels=furniture.get('labels',set());watermark=furniture.get('watermark',set())
    while lines and lines[-1].strip() in labels|watermark:
        removed_watermark |= lines[-1].strip() in watermark
        lines.pop()
    if removed_watermark and lines and not re.search(r'[。！？!?；;]$',lines[-1].strip()):
        # An OCR watermark can interrupt the final purpose clause. Retain the
        # preceding complete action, never invent the missing word/punctuation.
        lines[-1]=re.sub(r'[，,](?:避免|以免)[^。！？!?]*$','',lines[-1])
    return '\n'.join(lines)

@dataclass
class Section:
    id:str
    source:str
    title:str
    fragments:list
    ordinal:int

class EvidencePlanner:
    def __init__(self,index,data_dir=None,cache_dir=None):
        # Reuse normalized pages and sections only for the same index build.
        cache = (cache_dir / 'planner-cache.pkl') if cache_dir else None
        cache_key = None
        if cache is not None:
            try:
                cache_key = json.loads((cache_dir / 'manifest.json').read_text('utf8')).get('built_at')
            except Exception:
                cache_key = None
            if cache_key and cache.exists():
                try:
                    payload = pickle.loads(cache.read_bytes())
                    if payload.get('key') == cache_key and payload.get('schema') == 2:
                        state = {k: v for k, v in payload['state'].items() if k != 'tables'}
                        self.__dict__.update(state)
                        self.tables = PDFTableIndex(data_dir, cache_dir)
                        return
                except Exception:
                    pass
        self.tables=PDFTableIndex(data_dir,cache_dir)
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
        # A generic hit such as "instant" must not hide an unknown requested
        # object or technology. Keep product-scoped text for that support check.
        source_parts={}
        for (source,_),text in pages.items():
            source_parts.setdefault(source,[]).append(re.sub(r'[^a-z0-9\u4e00-\u9fff]','',search_aliases(text).lower()))
        self.source_text={source:' '.join(parts) for source,parts in source_parts.items()}
        self.page_text = pages
        self.overview_index = indexed_overviews(data_dir, pages)
        self.page_furniture=page_furniture(pages)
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
        # Illustrated maintenance pages may place a component label between
        # steps 1 and 2. Restore the contiguous sequence on the same page.
        merged=[]
        for section in self.sections:
            body='\n'.join(t for _,t in section.fragments)
            previous=merged[-1] if merged else None
            prior='\n'.join(t for _,t in previous.fragments) if previous else ''
            numbers=re.findall(r'^\s*(\d+)[.．、)]\s',body,re.M)
            prior_numbers=re.findall(r'^\s*(\d+)[.．、)]\s',prior,re.M)
            if (previous and previous.source==section.source and previous.fragments[-1][0]==section.fragments[0][0]
                    and numbers and numbers[0]=='2' and prior_numbers==['1'] and len(prior)<220):
                previous.title=section.title or previous.title
                for page,text in section.fragments:
                    if previous.fragments[-1][0]==page:
                        pg,old=previous.fragments[-1];previous.fragments[-1]=(pg,old+'\n'+text)
                    else:previous.fragments.append((page,text))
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
                for unit in self._units(display_passage(text,self.page_furniture.get((section.source,page),{}))):
                    key=f'atomic:{len(self.atomic_sections)}'
                    self.atomic_index.add(Chunk(key,section.title+'\n'+unit,section.source,page,section.title))
                    self.atomic_sections[key]=section.id
                    self.atomic_units[key]={'text':unit,'source':section.source,'page_no':page,'title':section.title,'section':section.id}
        self.atomic_index.build()
        self.chapters = chapter_catalog(self.source_text, data_dir, self.sections)
        if cache is not None and cache_key:
            temporary = None
            try:
                state = {k: v for k, v in self.__dict__.items() if k != 'tables'}
                with NamedTemporaryFile(dir=cache.parent, delete=False) as stream:
                    temporary = Path(stream.name)
                    pickle.dump({'key': cache_key, 'schema': 2, 'state': state}, stream, protocol=5)
                temporary.replace(cache)
            except (OSError, pickle.PickleError, TypeError):
                pass
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)

    def plan(self,question,sources,raw_chunks,complex_query=False):
        question=task_question(question)
        if overview_question(question) and sources:
            return self.overview(sources)
        facets=requested_facets(question)
        if len(facets)==1:return self._plan_single(question,sources,raw_chunks,complex_query)
        chunks=[];units=[];positions={};seen_units={}
        for facet_id,facet in enumerate(facets,1):
            selected,items=self._plan_single(facet,sources,raw_chunks,True)
            if not items or not self.support(facet,selected)['ok']:continue
            mapping={}
            for old,c in enumerate(selected,1):
                identity=(c.chunk_id,c.text)
                if identity not in positions:
                    chunks.append(c);positions[identity]=len(chunks)
                mapping[old]=positions[identity]
            for u in items:
                identity=(norm(u['text']),mapping[u['citation']])
                if identity in seen_units:
                    seen_units[identity]['facet_ids'].append(facet_id)
                    continue
                unit={**u,'id':len(units)+1,'citation':mapping[u['citation']],
                    'section':f'facet:{facet_id}:'+u['section'],'facet_id':facet_id,'facet_question':facet,
                    'facet_ids':[facet_id],'show_scope':len(re.findall(r'[\u4e00-\u9fff]',u['title']))>=2 or bool(re.search(r'[a-zA-Z]{3}',u['title'])),
                    'focused':True,'required':True}
                units.append(unit);seen_units[identity]=unit
        return chunks,units

    def coverage(self,question,units,chunks=()):
        facets=requested_facets(question)
        missing_conditions=list(dict.fromkeys(condition for c in chunks if c.provenance
            for condition in c.provenance.get('unresolved_conditions',[])))
        if len(facets)==1 and not missing_conditions:return None
        covered={n for u in units for n in u.get('facet_ids',[u.get('facet_id')]) if n is not None}
        items=[{'question':q,'covered':bool(units) if len(facets)==1 else n in covered} for n,q in enumerate(facets,1)]
        items += [{'question':'表格中对应条件：'+condition,'covered':False} for condition in missing_conditions]
        return {'complete':all(f['covered'] for f in items),'facets':items}

    def overview(self,sources):
        """A product introduction draws on several descriptive sections."""
        if sources and all(source in self.overview_index for source in sources):
            chunks = [c for source in sources for c in self.overview_index[source]]
            return chunks, [
                dict(id=i, citation=i, section=c.chunk_id, title=c.section, text=c.text,
                     required=True, procedure=False, focused=True, introductory=True)
                for i, c in enumerate(chunks, 1)]
        intro_chunks, intro_units = introductory_units(self.page_text, sources)
        if len(intro_units) >= 2:
            return intro_chunks, intro_units
        candidates=[]
        for section in self.sections:
            if section.source not in sources:continue
            if re.search(r'故障|问题|警告|防水等级|潜水|声明|法律|保修',section.title):continue
            for page,text in section.fragments:
                for unit in self._units(display_passage(text,self.page_furniture.get((section.source,page),{}))):
                    for sentence in re.split(r'(?<=[。！？])\s*',unit):
                        title=section.title or text.splitlines()[0]
                        if sentence.startswith(title):sentence=sentence[len(title):].strip()
                        if not 20<=len(sentence)<=280 or re.match(PROCEDURE+r'|^[•●]',sentence):continue
                        if not re.search(r'支持|采用|具备|提供|用于',sentence):continue
                        if re.search(r'https?://|www\.|热线|服务号|技术支持|部分路由器|推荐使用|请购买|如果|仅|不支持|请勿|必须|故障|升级|配对失败|支持.{0,12}功能的|规定|工信部|声明',sentence):continue
                        direct=bool(re.match(r'^(?:本产品|该产品|本设备|设备|产品|手表|手机|相机)(?:支持|采用|具备|提供|配备|搭载|可)',sentence))
                        if not direct and (not re.search(r'支持|可用于|可帮助|能够',sentence) or
                                           re.search(r'点击|打开|进入|选择|登录|长按|短按|安装|卸载',sentence)):continue
                        # Introductory statements about another named model or
                        # platform revision are not product-wide capabilities.
                        identifiers=re.findall(r'\b[a-zA-Z]+\s*\d+[a-zA-Z0-9]*(?:\.\d+)*',sentence)
                        if any(norm(identifier) not in norm(section.source) for identifier in identifiers):continue
                        score=3*bool(re.search(r'概述|简介|介绍',title))+(2 if direct else 0)
                        candidates.append((score,section.ordinal,section,page,sentence,title))
        chosen=[];titles=set()
        for _,_,section,page,text,title in sorted(candidates,key=lambda r:(-r[0],r[1])):
            if title in titles:continue
            titles.add(title);chosen.append((section,page,text,title))
            if len(chosen)==6:break
        chunks, units = intro_chunks, intro_units
        for source in sources:
            if any(c.source == source for c in intro_chunks):
                continue
            cover=self.page_text.get((source,1),'').strip()
            # The cover supplies product identity (e.g. a printer versus a
            # robot). It need not contain a long "supports..." sentence.
            # Only accept short title-like covers, never first-page procedures.
            if (not cover or len(cover)>500 or re.search(r'[。！？]',cover) or
                    re.search(r'目录|目次|contents|法律声明|版权所有',norm(cover)) or
                    len(re.findall(r'^\s*\d+\s*$',cover,re.M))>4):continue
            cover=re.sub(r'用户(?:手册|指南)|使用说明书|User\s*(?:Manual|Guide)','',cover,flags=re.I)
            lines=[line.strip() for line in cover.splitlines() if line.strip() and not re.search(
                r'建议使用前|^v?\d+(?:[.\-/]\d+)+$',line,re.I)]
            if not lines or not any(re.search(r'[a-zA-Z\u4e00-\u9fff]',line) for line in lines):continue
            text='\n'.join(lines)
            c=Chunk(f'overview:cover:{source}',text,source,1,'产品封面')
            chunks.append(c)
            units.append({'id':len(units)+1,'text':text,'citation':len(chunks),'section':c.chunk_id,
                'title':c.section,'procedure':False,'show_scope':True,'required':True,'focused':True,'identity':True})
        for section,page,text,title in chosen:
            if any(norm(text) in norm(c.text) for c in chunks):
                continue
            if len(units) >= 4:
                break
            c=Chunk(f'overview:{section.id}:p{page}',text,section.source,page,title)
            chunks.append(c)
            units.append({'id':len(units)+1,'text':text,'citation':len(chunks),'section':section.id,
                'title':c.section,'procedure':False,'show_scope':True,'required':True,'focused':True})
        return chunks,units

    def _explicit_measurement(self, query, sources):
        """Resolve a standalone scalar question to a page stating that property and value."""
        if not sources or len(sources) != 1:
            return None
        match = re.fullmatch(r'(防水(?:深度)?|重量|净重|电池容量|额定功率|充电时长)'
                             r'(?:最大|最多|最深)?(?:能到|可达|能达|有|是|为)?'
                             r'(?:多少|几|多深|多重|多久)(米|克|千克|瓦|毫安时|小时|分钟)?', norm(query))
        if not match:
            return None
        label = '防水深度' if match[1] == '防水' else match[1]
        measures = {'防水深度':'米|m', '重量':'千克|公斤|克|kg|g', '净重':'千克|公斤|克|kg|g',
                    '电池容量':'毫安时|mAh', '额定功率':'瓦|W', '充电时长':'小时|分钟|h|min'}
        if match[2] and not re.fullmatch(measures[label], match[2], re.I):
            return None
        value = re.compile(re.escape(label) + r'\s*(?:最大|最小|约|大约|可达|可到|不超过|为|是|[：:])*\s*'
                           r'\d+(?:\.\d+)?\s*(?:' + measures[label] + r')(?![a-zA-Z])', re.I)
        pages = {}
        for key, u in self.atomic_units.items():
            if u['source'] != sources[0] or label not in u['text']:
                continue
            # Keep complete sentences with their subject and conditions. A
            # number in an accessory name or another spec is insufficient.
            for sentence in re.split(r'(?<=[。！？])', clean_prose(u['text'])):
                sentence = sentence.strip()
                # A section heading can be glued to the first sentence by PDF
                # wrapping. Remove it only when the actual property follows.
                if (re.fullmatch(r'(?:.{0,6}使用)?注意事项|技术参数|产品规格|规格参数', u['title'])
                        and sentence.startswith(u['title']) and label in sentence[len(u['title']):]):
                    sentence = sentence[len(u['title']):].strip()
                if value.search(sentence) and len(sentence) <= 220:
                    pages.setdefault((u['source'], u['page_no']), {})[sentence] = key
        if len(pages) != 1:
            return None
        sentences = next(iter(pages.values()))
        first_key = next(iter(sentences.values()))
        first = self.atomic_units[first_key]
        passage = ' '.join(sentences)
        chunk = Chunk(first_key, passage, first['source'], first['page_no'], first['title'])
        return [chunk], [dict(id=1, citation=1, text=passage, section=first['section'],
                              title=first['title'], required=True, focused=True, exact_measurement=True)]

    def _plan_single(self,question,sources,raw_chunks,complex_query=False):
        # Normalize common wording; these are search synonyms, never answer text.
        question=restore_term_boundaries(question,self.index.idf)
        intent=parse_intent(question);query=intent.query
        task = re.fullmatch(r'(?:怎么|怎样|如何)([\u4e00-\u9fff]{3,12})', norm(query))
        if task and sources and len(sources) == 1:
            # Unqualified “怎么做” can use one complete documented method.
            # Do not mix steps from alternative methods on the same page.
            methods = [s for s in self.sections if s.source == sources[0]
                       and re.fullmatch(r'使用.{1,8}' + re.escape(task[1]), title_key(s.title))]
            if len(methods) >= 2:
                choices = []
                for section in methods:
                    if len(section.fragments) != 1:
                        continue
                    page, raw = section.fragments[0]
                    sentence = clean_prose(' '.join(raw.removeprefix(section.title).split()))
                    if (re.fullmatch(r'[^。？！]{6,85}。', sentence) and task[1] in norm(sentence)
                            and re.search(r'按下|双击|点击|轻触', sentence)):
                        choices.append((len(sentence), section, page, sentence))
                if choices:
                    _, section, page, sentence = min(choices, key=lambda choice: choice[0])
                    chunk = Chunk(f'{section.id}:p{page}', sentence, section.source, page, section.title)
                    return [chunk], [dict(id=1, citation=1, section=section.id, title=section.title,
                                          text=sentence, required=True, focused=True, procedure=True)]
        # "怎么用 X" and the heading "使用 X 功能" are equivalent. Prefer
        # that page to an isolated warning whose heading repeats the feature.
        feature = re.fullmatch(r'(?:怎么用|如何使用|怎样使用|怎么使用)(.{2,18}?)(?:功能)?', norm(query))
        if feature and sources:
            matches = [s for s in self.sections if s.source in sources and
                       title_key(s.title) in {'使用'+feature[1], '使用'+feature[1]+'功能'}]
            if len(matches) == 1 and len(matches[0].fragments) == 1:
                section = matches[0]
                page, raw = section.fragments[0]
                body = raw.removeprefix(section.title).strip()
                if 12 <= len(body) <= 900 and re.search(r'点击|双击|选择|按下|轻触|打开|开启', body):
                    c = Chunk(f'{section.id}:p{page}', raw, section.source, page, section.title)
                    items = [dict(id=i, citation=1, text=part, section=section.id, title=section.title,
                                  procedure=True, required=True, focused=True)
                             for i, part in enumerate(self._units(body), 1)]
                    if items:
                        return [c], items
        table_pages=[(c.source,c.page_no) for c in raw_chunks[:4] if not sources or c.source in sources]
        table_pages += [(c.source,c.page_no) for c,_ in self.atomic_index.search(query,5,sources=sources or None)]
        rows=self.tables.lookup(query,table_pages)
        if rows:
            chunks=[];units=[]
            for n,row in enumerate(rows,1):
                c=Chunk(f'table:{row["source"]}:p{row["page_no"]}:{n}',row['text'],row['source'],row['page_no'],
                        row['title'],provenance=row['provenance'])
                chunks.append(c)
                if row['provenance']['kind']=='pdf_table':
                    units.append({'id':len(units)+1,'text':c.text,'citation':n,'section':c.chunk_id,'title':c.section,
                                  'procedure':False,'focused':True,'required':True,'table':True})
            return chunks,units
        measured = self._explicit_measurement(query, sources)
        if measured:
            return measured
        latest=query.split('；追问：')[-1]
        storage_advice=conditional_advice(latest) and unused_state(latest)
        terms=content_terms(latest)
        actions=set(intent.actions)
        task_actions=(actions-{'进入','取消','预约','暂停','恢复','退出'}) if procedural_question(latest) else set()
        topics=topic_terms(latest)
        # Only corpus-known nouns constrain matching; unknown domain terms are
        # handled by the support gate, while paraphrases remain retrievable.
        topics={t for t in topics if t in self.index.idf}
        anchor=query.split('；追问：')[0] if '；追问：' in query else ''
        # A previous full question is background, not a repeated current task.
        # Keep short feature anchors, but do not let a long earlier question
        # outvote a new, sufficiently specified follow-up operation.
        dependent=bool(re.search(r'它|这种|这个|那个|该(?:功能|模式|状态)|[这那](?:种|个|台)',latest))
        retrieval_query=latest if len(anchor)>24 and len(content_terms(latest))>=3 and not dependent else query
        post_failure=bool(re.search(r'(?:清理|处理|检查|完成|全部).{0,8}后.{0,8}(?:仍|还|依然)|(?:自行|自己).{0,8}(?:无法|不能|拿不出|取不出)|(?:无法|不能).{0,6}(?:自行|自己)',latest))
        if post_failure:
            retrieval_query=latest
            # "How to handle it" asks for escalation, not a literal handling
            # verb in the manual. Do not filter out contact/check instructions.
            task_actions=set()
        hits=self.index.search(retrieval_query,48,sources=sources or None)
        atomic_scores={};facet_sections=[]
        for part in [retrieval_query]+question_parts(question):
            found=self.atomic_index.search(part,12,sources=sources or None)
            for ch,value in found:
                section_id=self.atomic_sections[ch.chunk_id]
                atomic_scores[section_id]=max(atomic_scores.get(section_id,0),value)
            specific=content_terms(part)-{'多久','长度','时间','速度','状态','什么','哪些','多少','时长'}
            if part!=retrieval_query and specific and found:
                facet_sections.append(self.atomic_sections[found[0][0].chunk_id])
        seen_sections={c.chunk_id for c,_ in hits}
        for section_id in atomic_scores:
            if section_id not in seen_sections:
                section=self.sections[int(section_id.split(':')[1])]
                hits.append((self.index.chunks[section.ordinal],0))
        seen={c.chunk_id for c,_ in hits}
        for c in self.index.chunks:
            key=title_key(c.section)
            state_match=storage_advice and unused_state(c.text) and DURATION.search(c.text)
            if c.chunk_id not in seen and (not sources or c.source in sources) and ((len(key)>=2 and key in norm(latest)) or state_match):
                hits.append((c,0))
        seeds={(c.source,c.page_no) for c in raw_chunks[:3]}
        ranked=[]
        for c,score in hits:
            if storage_advice and not any(unused_state(u) and DURATION.search(u) for u in self._units(c.text)):continue
            if intent.conflicts(c.section):continue
            if not any(not intent.conflicts(u) for u in self._units(c.text)):continue
            if task_actions and not any(has_action(a,c.text) for a in task_actions):continue
            section=self.by_id[c.chunk_id];title=title_key(section.title)
            # A troubleshooting heading with no body is not an answer and must
            # not out-rank a substantive section explaining the same feature.
            if norm(c.text)==norm(section.title):continue
            exclusive={'保存','加载','重置'}
            target=actions&exclusive
            title_actions=set(parse_intent(section.title).actions)&exclusive
            if target and title_actions and not target&title_actions:continue
            title_terms=set(tokenize(section.title));overlap=terms&title_terms
            generic_title=title in {'飞行器','设备','产品','使用说明','操作使用','简介','功能','系统','说明'}
            subject_title=re.sub(r'^(?:使用|关于)','',title)
            product_terms=set(tokenize(c.source.removesuffix('.pdf').replace('_',' ')))
            paired=PAIRED_HEADING.fullmatch(section.title)
            heading_subjects='，'.join(paired.groups()) if paired else section.title
            heading_terms=content_terms(heading_subjects)-product_terms-{'使用','关于'}
            named_heading=len(heading_terms)>=2 and all(norm(search_aliases(t)) in norm(latest) for t in heading_terms)
            exact=bool(not generic_title and (len(subject_title)>=2 and (subject_title in norm(latest) or subject_title in norm(anchor)) or named_heading))
            title_strength=sum(self.index.idf.get(t,1) for t in overlap)
            action_matches=sum(a in title for a in actions)
            exact_boost=(55 if not actions or action_matches else 35) if exact else 0
            quantitative=bool(re.search(r'多久|多少|多长|时长|间隔|频率|几位',latest))
            if quantitative or (not procedural_question(latest) and re.search(r'\d+\s*(?:分钟|小时|秒|km/h)',latest,re.I)):exact_boost=0
            value=score*.55+atomic_scores.get(section.id,0)*1.8+title_strength*2+exact_boost+action_matches*5+(4 if (c.source,c.page_no) in seeds else 0)
            if '进入' in actions and '进入' in section.title:value+=35
            if post_failure:
                objects=topics-{'问题','情况','操作','功能','设备','打印机','方法','处理','步骤','无法','不能'}
                if objects and not any(norm(t) in norm(c.text) for t in objects):continue
                if objects and not any(
                    re.search(r'仍然|仍未|仍不|不能自行|无法自行|联系.{0,16}(?:维修|服务)|授权维修',u)
                    and (any(norm(t) in norm(u) for t in objects) or
                         re.search(r'联系.{0,16}(?:维修|服务)|授权维修',u))
                    for u in self._units(c.text)):continue
                escalation=bool(re.search(r'仍然|仍未|仍不|不能自行|无法自行|联系.{0,16}(?:维修|服务)|授权维修',c.text))
                value=value*.5+(90 if escalation else 0)
            # Preserve quantity/negation modifiers that Chinese tokenization
            # separates from a noun (e.g. zero energy versus lower energy).
            qualified=[prefix+t for t in terms for prefix in ('零','无','非') if prefix+t in norm(latest)]
            if qualified:
                value+=65*sum(t in norm(c.text) for t in qualified)/len(qualified)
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
                text_key=norm(search_aliases(c.text))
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
        if not ranked:
            if storage_advice:return [],[]
            return [c for c in raw_chunks if not intent.conflicts(c.text) and (not task_actions or any(a in c.text for a in task_actions))],[]
        primary=ranked[0];chosen=[primary]
        # Named alternatives are separate requested subjects, not competing
        # candidates. A strong first title must not hide the other named modes.
        named=[item for item in ranked if item[3]]
        comparing=bool(re.search(r'区别|对比|比较|分别|相同|各.*(?:怎么|如何)|[、].*(?:和|与)|[和与及、].{1,35}有什么不同',latest))
        if comparing and len({title_key(item[1].title) for item in named})>1 and max(item[0] for item in named)>=primary[0]*.7:
            chosen=list({item[1].id:item for item in named[:6]}.values())
        for wanted in facet_sections:
            extra=next((item for item in ranked if item[1].id==wanted),None)
            # A subjectless follow-up clause such as "will recording stop?"
            # must not add another section just because it shares a verb.
            if primary[3] and extra and not extra[3]:continue
            if extra and extra[0]>=primary[0]*.45 and wanted not in {item[1].id for item in chosen} and len(chosen)<4:
                chosen.append(extra)
        if not re.search(STEP,primary[2].text,re.M) and re.search(r'怎么|如何|步骤|完整|流程|顺序|准备|条件|前提|要求',query):
            title_terms=set(tokenize(primary[1].title))
            for following in self.sections[primary[1].ordinal+1:primary[1].ordinal+3]:
                if following.source!=primary[1].source:break
                text='\n'.join(t for _,t in following.fragments)
                if task_actions and not any(has_action(a,text) for a in task_actions):continue
                shared={t for t in (title_terms|topics)&set(tokenize(following.title)) if len(t)>1}
                if (len(shared)>=2 or title_key(following.title)==title_key(primary[1].title)) and re.search(STEP,text,re.M) and not intent.conflicts(text):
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
                if (shared or short_intro) and previous.source==item[1].source and len(text)<800 and not re.search(STEP,text,re.M) and re.search(r'仅支持|前提|使用.{0,8}前|版本.*以上|(?:请|必须|应|需)确保|(?:^|[。；：])\s*确保',text) and not intent.conflicts(text):
                    if previous.id not in {v[1].id for v in chosen}:
                        chosen.append((0,previous,self.index.chunks[n-1],False))
        # A continued procedure keeps original document order, never rank order.
        chosen.sort(key=lambda item:(item[1].source,item[1].ordinal))
        # A diagram's partial circled labels may duplicate a full explanatory
        # sequence on the same page. Prefer the complete sequence unless the
        # illustration alone contains a concept explicitly asked by the user.
        retained=[]
        for item in chosen:
            section=item[1];text=item[2].text
            short_diagram=len(text)<300 and bool(re.search(r'^[①②③④⑤⑥⑦⑧⑨]',text,re.M))
            redundant=False
            if short_diagram:
                for other in chosen:
                    if other is item:continue
                    if (other[1].source!=section.source or other[2].page_no!=item[2].page_no or
                            len(re.findall(STEP,other[2].text,re.M))<3):continue
                    shared=content_terms(section.title)&content_terms(other[1].title)
                    asked=(content_terms(latest)-QUERY_ATTRIBUTES)&content_terms(text)
                    if shared and not (asked-content_terms(other[2].text)):
                        redundant=True;break
            if not redundant:retained.append(item)
        chosen=retained or chosen
        chunks=[];units=[];budget=5000 if complex_query else 2600
        for _,section,_,_ in chosen:
            for page,text in section.fragments:
                # Repeated OCR function banners can sit inside a continuation
                # page. Stop at the next explicitly named function instead of
                # treating its numbered steps as part of the current operation.
                boundary=None
                for banner in re.finditer(r'(?:功能|操作)说明[（(][^）)\n]{0,70}[）)]\s*([^\n]{2,24})',text):
                    next_title=banner[1].strip()
                    if title_key(next_title) not in title_key(section.title) and title_key(section.title) not in title_key(next_title):
                        boundary=banner.start();break
                if boundary is not None:text=text[:boundary].rstrip()
                if not text.strip():break
                if len(text)>budget:continue
                budget-=len(text)
                c=Chunk(f'{section.id}:p{page}',text,section.source,page,section.title)
                chunks.append(c);citation=len(chunks)
                for unit in self._units(display_passage(text,self.page_furniture.get((section.source,page),{}))):
                    title_only=norm(unit) in {norm(section.title)+suffix for suffix in ('','方法','提示','说明')}
                    # A declarative control heading supplies the relation for a
                    # short bullet such as "turn the steering wheel".
                    relation_header=title_only and bool(re.search(r'通过.{0,20}(?:退出|暂停|恢复|启用|关闭)',section.title))
                    if title_only and not relation_header:continue
                    if intent.conflicts(unit):continue
                    units.append({'id':len(units)+1,'text':unit,'citation':citation,'section':section.id,
                                  'title':section.title,'procedure':bool(re.match(PROCEDURE,unit)) and not bool(re.match(r'^\d{1,3}\s+\d{1,3}\b|^\d+(?:\.\d+)?\s*(?:mAh|Wh|GHz|MHz|GB|W|V|A)\b',unit,re.I))})
                if boundary is not None:break
        units=self.scope_fault_branches(question,units)
        if intent.actions:
            units=[u for u in units if not (re.match(r'^如需(?:编辑|删除|重置|升级|卸载)',u['text'])
                   and not any(a in u['text'][:12] for a in intent.actions))]
            units=[{**u,'id':n} for n,u in enumerate(units,1)]
        units=self.focus_units(question,units)
        units=self.standalone_note(question,units)
        units=self.direct_fact_units(question,units)
        units=self.trim_ancillary_units(question,units)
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

    @staticmethod
    def scope_fault_branches(question,units):
        """Keep a conditional repair sequence attached to its failure trigger.

        Restarted numbering inside one PDF section is not necessarily the next
        phase of the normal operation. Only explicit failure introductions are
        handled here; normal prerequisites and safety notes are preserved.
        """
        fault=r'失败|无法|异常|没有响应|无反应|不成功|连不上'
        current=question.split('；追问：')[-1]
        if re.search(r'完整|全部|所有|分别|以及|并且',current):return units
        branches=[]
        for i,u in enumerate(units[:-1]):
            text=u['text'].lstrip('•● ')
            if (u.get('procedure') or not re.match(r'^(?:当|若|如果)',text) or not re.search(fault,text) or
                    not re.search(r'步骤|检查|操作',text) or not units[i+1].get('procedure') or
                    not re.match(r'^(?:步骤\s*)?1[.．、)\s]',units[i+1]['text'])):continue
            end=i+1
            while end<len(units) and units[end]['section']==u['section'] and units[end].get('procedure'):end+=1
            branches.append((i,end))
        if not branches:return units
        if re.search(fault,current):
            if len(branches)!=1:return units
            first,last=branches[0];chosen=units[first:last]
            return [{**u,'id':i,'focused':True,'required':True,'fault_branch':True} for i,u in enumerate(chosen,1)]
        if not procedural_question(current):return units
        excluded={i for first,last in branches for i in range(first,last)}
        return [{**u,'id':i} for i,u in enumerate((u for n,u in enumerate(units) if n not in excluded),1)]

    @staticmethod
    def standalone_note(question,units):
        """Extract a self-contained factual note embedded in a selected step."""
        if len(units)!=1 or not units[0].get('procedure'):
            return units
        current=question.split('；追问：')[-1]
        clauses=question_parts(current)
        alternatives=len(clauses)==2 and clauses[1].startswith('还是') and not re.search(r'[？?；;].+还是',current)
        if procedural_question(current) or (len(clauses)!=1 and not alternatives):
            return units
        parts=re.split(r'(?<=[。！？])\s*(?:温馨提示|注意事项|注)[：:]\s*[•●]?\s*',units[0]['text'],maxsplit=1)
        if len(parts)!=2:
            return units
        step,note=map(str.strip,parts)
        if (not note.endswith(('。','！','!')) or re.match(r'^(?:此|该|它|上述|这样|若|如果|仅|否则|但|其中|其)',note)
                or re.search(r'必须|仅|只可|请勿|确保|禁止|如果|之前|前提',step)):
            return units
        terms=content_terms(current)
        matched={t for t in terms if t in norm(search_aliases(note))}
        if len(matched-{t for t in terms if t in norm(search_aliases(step))})<2:
            return units
        return [{**units[0],'text':note,'procedure':False,'focused':True,'required':True}]

    @staticmethod
    def trim_ancillary_units(question,units):
        """Omit clearly ancillary prose/navigation from independent fact pools.

        Conditions and the actual operation remain verbatim. This only narrows
        the answer-unit pool; raw sections and citation payloads stay intact.
        """
        if len(units)<2:return units
        current=parse_intent(question).query.split('；追问：')[-1]
        if procedural_question(current) or re.search(r'作用|用途|目的|意义|优势|好处|为什么|原因|有什么用|介绍',current):return units
        constraint=r'仅|必须|需先|首先|之前|前提|确保|只有|才能|不可|不得|请勿|禁止|如果|除非'
        retained=[]
        for u in units:
            body=norm(u['text'])
            benefit=bool(re.match(r'^(?:此|本|该)(?:功能|操作|设置|方式|模式)',body)
                         and re.search(r'更好的?.{0,12}体验|更加便捷|更加方便|更为方便|轻松解决',body)
                         and not re.search(constraint+r'|\d',body))
            if re.search(r'改善|提升|提高|体验|便捷|便利|方便|减少|降低|省电|耗电',current):benefit=False
            promotional_question=bool(not u.get('procedure') and body.endswith(('？','?'))
                                      and re.search(r'一不小心|烦人|轻松解决|困扰',body)
                                      and not re.search(constraint,body))
            if not benefit and not promotional_question:retained.append(u)
        if not retained:return units
        # Navigating to a setting is not needed to answer its independent
        # effect. Require a strongly matching factual passage before omitting
        # weaker browser/login/menu steps, and honour explicit prerequisites.
        terms=content_terms(current)-QUERY_ATTRIBUTES
        coverage=lambda u:sum(norm(search_aliases(t)) in norm(search_aliases(u['text'])) for t in terms)/max(len(terms),1)
        if (len(terms)>=3 and not re.search(r'登录|密码|浏览器|访问|地址|网址|入口|菜单|路径|步骤|如何|怎么|操作',current)
                and any(coverage(u)>=.6 for u in retained)):
            narrowed=[]
            for u in retained:
                body=u['text']
                navigation=bool(u.get('procedure') and re.search(r'(?:打开|启动).{0,10}浏览器|登录|管理页面|(?:点击|进入|选择).{0,16}[>＞➙]',body))
                if navigation and coverage(u)<=.4 and not re.search(constraint,body):continue
                narrowed.append(u)
            if narrowed:retained=narrowed
        return [{**u,'id':n} for n,u in enumerate(retained,1)]

    @staticmethod
    def direct_fact_units(question,units):
        """Compress a literal yes/no fact without changing its conditions.

        A full noun/condition match must occur in the same source sentence. This
        is deliberately stricter than retrieval relevance, and is also the only
        evidence allowed to rescue an empty model selection. Numbered workflows
        and compound questions keep their existing completeness rules.
        """
        current=parse_intent(question).query.split('；追问：')[-1]
        # Predicate synonyms used only for matching a yes/no question. Limit
        # this to the sentence ending so terms such as 有效期/有效位数 stay intact.
        current=re.sub(r'(?:有效|起作用|管用)(?=(?:了|的|吗|呢|么|[？?。，,；;\s])*$)','生效',current)
        # A spoken condition followed by a yes/no predicate is one fact,
        # e.g. “用蓝牙连手机，还能开降噪吗”. Both sides must match the same sentence.
        conditional = re.fullmatch(r'[^，,？?；;]+[，,]\s*(?:还|仍)(?:能|可以|可不可以)[^，,？?；;]+', current)
        if (procedural_question(current) or (len(question_parts(current))!=1 and not conditional) or
                not re.search(r'吗|能否|是否|可否|是不是|还会|仍会',current)):
            return units
        terms=content_terms(current)-{'还会','仍会','仍然','依然','继续','正常','真的','到底','一直','还能'}
        if len(terms)<2:return units
        compact=lambda text:re.sub(r'[^a-z0-9\u4e00-\u9fff]','',search_aliases(text).lower())
        targets={compact(t) for t in terms}
        def negative_conditions(text):
            # The negation of the condition is separate from the polarity of
            # the answer. "not using an external microphone" cannot be rescued
            # with a statement that applies while using one.
            values=re.findall(r'(?:不|未|没有)(?:使用|连接|开启|打开|安装|接入|启用|插入)|断开|关闭|拔出',compact(text))
            return {re.sub(r'^(?:不|没有)','未',v) for v in values}
        query_conditions=negative_conditions(current)
        facts=[]
        for unit in units:
            if unit.get('procedure'):continue
            text=re.sub(r'^\s*[•●]\s*','',unit['text']).strip()
            text=re.sub(r'\s+\d+(?:\.\d+)+\s*$','',text)
            sentences=[s.strip() for s in re.split(r'(?<=[。！？])\s*',text) if s.strip()]
            for i,sentence in enumerate(sentences):
                if not all(t in compact(sentence) for t in targets):continue
                if not re.search(r'不|无|仅|只|可|支持|生效|有效|允许|能够',sentence):continue
                if negative_conditions(sentence)!=query_conditions:continue
                start=i;end=i+1
                # Keep antecedents and attached exceptions/remedies. Never turn
                # "this mode" or "otherwise" into a freestanding source claim.
                if i and re.match(r'^(?:此时|此模式|该功能|这种|上述|它|其)',sentence):start=i-1
                while end<len(sentences) and re.match(r'^(?:但|不过|仅|除|只有|否则|若|如果|如需|此时|该功能|上述|其中|请勿|注意)',sentences[end]):end+=1
                excerpt=' '.join(sentences[start:end])
                facts.append({**unit,'text':excerpt,'focused':True,'required':True,'direct_answer':True})
        # Several different passages may carry different scopes. Let the normal
        # selector handle those instead of declaring one the definitive fact.
        unique={norm(u['text']):u for u in facts}
        if len(unique)!=1:return units
        return [{**next(iter(unique.values())),'id':1}]

    def focus_units(self,question,units):
        """Bound model choices to the requested fact or operation, preserving steps."""
        if not units:return []
        current=parse_intent(question).query.split('；追问：')[-1]
        clauses=question_parts(question)
        post_failure=bool(re.search(r'(?:清理|处理|检查|完成|全部).{0,8}后.{0,8}(?:仍|还|依然)|(?:自行|自己).{0,8}(?:无法|不能|拿不出|取不出)|(?:无法|不能).{0,6}(?:自行|自己)',current))
        if post_failure:
            objects=topic_terms(current)-{'问题','情况','操作','功能','设备','打印机','方法','处理','步骤','无法','不能'}
            escalation=[u for u in units if re.search(r'仍然|仍未|仍不|不能自行|无法自行|联系.{0,16}(?:维修|服务)|授权维修',u['text'])
                and (not objects or any(norm(t) in norm(u['text']) for t in objects) or
                     re.search(r'联系.{0,16}(?:维修|服务)|授权维修',u['text']))]
            if escalation:return [{**u,'id':n,'focused':True,'required':True} for n,u in enumerate(escalation,1)]
        if len(clauses)==1 and not procedural_question(current) and re.search(r'多久|多长|时长',current):
            notes=[]
            for u in units:
                note=re.search(r'(?:温馨提示|注意事项|说明)[：:]\s*(.+)',u['text'])
                if not note:continue
                sentence=re.split(r'(?<=[。！？])\s*',note[1])[0]
                if re.search(r'\d+\s*(?:分钟|小时|秒|天|min(?![a-z])|h(?![a-z]))',sentence,re.I):
                    terms=content_terms(current)-QUERY_ATTRIBUTES
                    if sum(norm(search_aliases(t)) in norm(search_aliases(sentence)) for t in terms)>=max(1,len(terms)*.4):
                        notes.append({**u,'text':sentence,'procedure':False,'focused':True,'required':True})
            notes=list({norm(u['text']):u for u in notes}.values())
            if len(notes)==1:return [{**notes[0],'id':1}]
        # Colon-labelled facts are distinct operations, not one procedure.
        # Match the requested label before completing any neighbouring steps.
        labels=[]
        if len(requested_facets(question))==1 and not re.search(r'完整|全部|所有|分别|比较|区别|哪些',current):
            for u in units:
                label=re.match(r'^[•●]\s*([^：:]{3,22})[：:]',u['text'])
                if label and norm(search_aliases(label[1])) in norm(current):labels.append(u)
        if labels:return [{**u,'id':n,'focused':True,'required':True} for n,u in enumerate(labels,1)]
        # A scoped question can identify a single clause through its requested
        # dimension, failure trigger, or a prohibition attached to the preceding step.
        if len({u['section'] for u in units})==1:
            matches=[]
            limit=re.search(r'最多|最高|至少|最低',current)
            measures=re.findall(r'(?:多少|几个|几)(?:个)?\s*(倍|fps|次|台|张|秒|分钟|小时)|几(个)',current,re.I)
            dimensions=[(a or b).lower() for a,b in measures]
            if limit and dimensions:
                matches=[u for u in units if limit[0] in u['text'] and
                         all(re.search(r'\d\s*'+re.escape(d),u['text'],re.I) for d in dimensions)]
            triggers=re.findall(r'异常中断|意外中断|连接中断|传输中断|配对失败|连接失败',current)
            if triggers and len(clauses)==1 and not re.search(r'为什么|原因',current):
                matches=[u for u in units if any(t in norm(u['text']) for t in triggers)
                         and re.search(r'若|如果|当|如遇',u['text']) and re.search(r'重新|再次|重试',u['text'])]
            predicate=re.search(r'(?:还能|能否|可否|可以|能不能)([\u4e00-\u9fff]{2,8}?)(?:吗|么|[？?]|$)',current)
            if predicate and re.search(r'这时|此时|这时候|期间',current):
                matches=[u for i,u in enumerate(units) if i and re.match(r'^此时|^这时',u['text'])
                         and predicate[1] in norm(u['text']) and re.search(r'不能|无法|不可|可以',u['text'])
                         and len(content_terms(current)&content_terms(units[i-1]['text']))>=2]
            if len(matches)==1:
                return [{**matches[0],'id':1,'focused':True,'required':True}]
        matching_rows=[]
        for u in units:
            row=re.match(r'^([^\s]{2,18})\s{2,}\S',u['text'])
            if row and norm(search_aliases(row[1])) in norm(current):matching_rows.append(u)
        if matching_rows and not procedural_question(current):
            return [{**u,'id':n,'focused':True,'required':True} for n,u in enumerate(matching_rows,1)]
        gesture_pairs=[u for u in units if re.match(r'^.{2,16}。\s*用.{1,8}手指',u['text'])]
        matching_pairs=[u for u in gesture_pairs if norm(u['text'].split('。',1)[0]) in norm(current)]
        if matching_pairs:
            return [{**u,'id':n,'focused':True,'required':True} for n,u in enumerate(matching_pairs,1)]
        if not procedural_question(current) and re.search(r'未|没|无法|不成功',current):
            repairs=[u for u in units if re.match(r'^[•●\s]*(?:\d+[.．、)]\s*)?(?:如果|若|当)',u['text'])
                     and re.search(r'未|没|无法|不成功',u['text'])
                     and len(content_terms(current)&content_terms(u['text']))>=3]
            if len(repairs)==1:
                return [{**repairs[0],'id':1,'focused':True,'required':True}]
        if not procedural_question(current):
            options=[]
            for u in units:
                label=re.match(r'^[–—-]\s*([^：:]{1,8})[：:]',u['text'])
                if label and label[1] in current:options.append(u)
            if len(options)>=2:
                return [{**u,'id':n,'focused':True,'required':True} for n,u in enumerate(options,1)]
        if re.search(r'拆下|拆卸',current) and not re.search(r'安装|装上|装入',current):
            operation=[u for u in units if re.search(r'取下|拆下|拆卸|拔出',u['text']) and not re.search(r'不必|请勿|禁止',u['text'])]
            if operation:
                # The instruction has the action; a later fact about the
                # already-removed part is not another removal step.
                direct=[u for u in operation if not re.match(r'^(?:取下|拆下)\s*后',u['text'])]
                return [{**u,'id':n,'focused':True,'required':True} for n,u in enumerate(direct or operation,1)]
        quantities=re.findall(r'\d+(?:\.\d+)?\s*(?:[×x*]\s*\d+|°|小时|分钟|秒|天|周|个月|刻度|ghz|gb|[- ]?bit)',current,re.I)
        if quantities and not procedural_question(current):
            exact=[u for u in units if any(norm(q) in norm(search_aliases(u['text'])) for q in quantities)]
            if exact:
                return [{**u,'id':n,'focused':True,'required':True} for n,u in enumerate(exact,1)]
        # A list of exit/support conditions is a relation plus alternatives,
        # not a sequence of actions. Keep only the asked alternatives together
        # with the governing statement, so their polarity is never lost.
        if not procedural_question(current) and not re.search(r'哪些|全部|所有',current):
            for n,header in enumerate(units):
                if not re.search(r'(?:以下|下列).*?(?:情况|条件).*[:：]$',header['text']):continue
                alternatives=[]
                for u in units[n+1:]:
                    if u['section']!=header['section'] or not re.match(r'^[a-z][.、)]',u['text']):break
                    alternatives.append(u)
                chosen=[]
                for u in alternatives:
                    targets=content_terms(u['text'])-{'飞行器','时','情况'}
                    if len(targets)>=2 and sum(t in norm(current) for t in targets)/len(targets)>=.7:chosen.append(u)
                if chosen:
                    return [{**u,'id':i,'focused':True,'required':True} for i,u in enumerate([header]+chosen,1)]
        if conditional_advice(current):
            # A duration/state question does not request every setup instruction.
            candidates=[u for u in units if DURATION.search(u['text']) and
                        re.search(r'如果|若|当|超过|不使用|未使用|存放',u['text']) and
                        (not unused_state(current) or unused_state(u['text']))]
            if candidates:
                selected=set(self.fallback_units(current,candidates))
                focused=[u for u in candidates if u['id'] in selected] or candidates
                return [{**u,'id':n,'focused':True,'required':True,'show_scope':True} for n,u in enumerate(focused,1)]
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
        if procedural_question(current) and re.search(r'完整|流程|顺序|依次|分别|怎么操作|入水前.*出水后|保存.*加载|激活.*升级',current):
            return units
        if (re.search(r'区别|对比|比较|有什么不同',current) or
                (re.search(r'分别|各自',current) and not DURATION.search(current))):
            return [{**u,'focused':True,'required':True} for u in units]
        quantities=re.findall(r'\d+(?:\.\d+)?\s*(?:[×x*]\s*\d+|°|小时|分钟|秒|天|周|个月|刻度|ghz|gb|[- ]?bit)',current,re.I)
        # Once the planner has isolated a small coherent operation, answer every
        # subquestion, including limits above/below the numbered procedure.
        if len(clauses)>1 and not quantities and not re.search(r'地址|网址|网站',current):
            selected=set()
            for clause in clauses:
                matches=self.fallback_units(clause,units)
                if not matches:
                    # A paraphrased verb can outweigh both named actions in
                    # a short clause. The paired caption still identifies the
                    # requested operation and its own opening instruction.
                    for unit in units:
                        paired=PAIRED_HEADING.fullmatch(unit['title'])
                        if paired and all(action in clause for action in paired.groups()) and unit['text'].startswith(unit['title']):
                            matches.append(unit['id'])
                selected.update(matches)
            # Maximum and recommended durations are distinct numeric facts;
            # recommendation wording must not displace the hard duration.
            if re.search(r'多久|多长',current):
                selected.update(u['id'] for u in units if re.search(r'\d+\s*(?:小时|分钟|秒|天|h\b)',u['text'],re.I))
            if procedural_question(current):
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
            selected.update(u['id'] for u in units if u['section'] in sections and
                re.match(r'^[•●]?\s*(?:对于|如果|若|当|适用于|仅适用于)',u['text']))
            selected_sections={u['section'] for u in units if u['id'] in selected}
            selected.update(u['id'] for u in units if u['section'] in selected_sections and re.search(r'请勿|禁止|警告|务必',u['text']))
        target=actions&{'保存','加载','重置'}
        action_sections={u['section'] for u in units if u['procedure'] and target and target.intersection(parse_intent(u.get('title','')).actions)}
        if action_sections:
            selected={u['id'] for u in units if u['section'] in action_sections and u['procedure']}
        qualified=[prefix+t for t in content_terms(current) for prefix in ('零','无','非') if prefix+t in norm(current)]
        if re.search(r'前提|条件|要求',current) and not qualified:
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
        question=restore_term_boundaries(question,self.index.idf)
        query=parse_intent(question).query.split('；追问：')[-1]
        if chunks and all(c.provenance and c.provenance.get('kind')=='pdf_table_unresolved' for c in chunks):
            return {'ok':False,'coverage':0,'missing_identifiers':[],'missing_concepts':[],
                    'matched_state_condition':False,'table_condition_unresolved':True}
        if overview_question(query):
            return {'ok':bool(chunks),'coverage':1.0 if chunks else 0.0,'missing_identifiers':[],
                    'missing_concepts':[],'matched_state_condition':False}
        terms=content_terms(query)-QUERY_ATTRIBUTES;text=' '.join(c.text for c in chunks)
        compact=re.sub(r'[^a-z0-9\u4e00-\u9fff]','',search_aliases(text).lower())
        identifiers=compact+re.sub(r'[^a-z0-9]','', ' '.join(c.source.lower() for c in chunks))
        missing_ascii=[t for t in re.findall(r'\b[a-zA-Z][a-zA-Z0-9]{2,}\b',query) if t.lower() not in identifiers]
        scoped_text=norm(search_aliases(' '.join(self.source_text.get(source,'') for source in {c.source for c in chunks})))
        # POS alone can split technical vocabulary incorrectly (降风噪 -> 降风).
        # Only whole content tokens agreed on by both segmenters are concepts.
        # Unknown nouns are checked against the actual selected product corpus,
        # not other manuals or a blacklist of unsupported questions.
        concepts=topic_terms(query)&terms
        def named_type_supported(term):
            pattern=NAMED_CONCEPT_TYPES.get(term)
            return bool(pattern and any(identifier in compact for identifier in re.findall(pattern,query.lower())))
        missing_concepts=sorted(t for t in concepts if norm(search_aliases(t)) not in compact and
                                norm(search_aliases(t)) not in scoped_text and not named_type_supported(t))
        # Menu names and technical identifiers require literal grounding. Pure
        # Chinese paraphrases can still pass through partial lexical coverage.
        supported={t for t in terms if re.sub(r'\W','',t) in compact or named_type_supported(t)}
        weights={t:max(self.index.idf.get(t,6),1) for t in terms}
        coverage=sum(weights[t] for t in supported)/max(sum(weights.values()),1)
        substantive=any(norm(c.text)!=norm(c.section) for c in chunks)
        state_condition=conditional_advice(query) and unused_state(query) and any(
            unused_state(u) and DURATION.search(u) for c in chunks for u in self._units(c.text))
        return {'ok':bool(chunks) and substantive and not missing_ascii and not missing_concepts and (not terms or coverage>=.22 or state_condition),
                'coverage':round(coverage,3),'missing_identifiers':missing_ascii,'missing_concepts':missing_concepts,
                'matched_state_condition':bool(state_condition)}

    def fallback_units(self,question,units):
        """A failed selector may expose only directly matching evidence units."""
        query=parse_intent(question).query.split('；追问：')[-1]
        terms=content_terms(query)-{'步骤','流程','方法','顺序','原文','依据','出处','页码','引用','回答'}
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
            qualified=[prefix+t for t in terms for prefix in ('零','无','非') if prefix+t in norm(query)]
            if qualified:score+=.65*sum(t in text for t in qualified)/len(qualified)
            ranked.append((score,unit['id']))
        best=max((score for score,_ in ranked),default=0)
        if best<.3:return []
        return sorted(i for score,i in sorted(ranked,reverse=True)[:4] if score>=max(.3,best*.75))

    @staticmethod
    def _units(text):
        # Joining wrapped lines preserves the original text while avoiding partial
        # sentences. Ordered steps remain atomic (including their conditions).
        lines=[line.strip() for line in text.splitlines() if line.strip()]
        # Two-column gesture tables extract as alternating operation/instruction
        # lines. Preserve that relation rather than returning an orphan action.
        gesture=r'^(?:用[一二两三四五]根手指|用三根或四根手指|伸展两根|捏合两根|合拢两根|点击并按住|从[左右]侧扫入)'
        if sum(bool(re.match(gesture,line)) for line in lines)>=2:
            pairs=[]
            for n,line in enumerate(lines):
                if n and re.match(gesture,line) and not re.match(gesture,lines[n-1]):
                    pairs.append(lines[n-1]+' '+line)
            if pairs:return pairs
        # A native/OCR table already supplies paired label/value rows. Keep
        # those rows atomic instead of feeding the full specification table.
        table_rows=[line for line in lines if re.search(r'\S\s{2,}\S',line)]
        if len(table_rows)>=4 and len(table_rows)>=len(lines)*.65:
            return table_rows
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
        source_lines=text.splitlines()
        for line_no,line in enumerate(source_lines):
            if re.search(r'^第.+章|用户手册|用户指南',line.strip()) and len(line.strip())<70:
                continue
            if re.fullmatch(r'\d+\.\s*操作使用',line.strip()):continue
            start=bool(re.match(STEP+r'|^[•●①②③④⑤⑥⑦⑧⑨]|^[a-z][.、)]',line))
            # "60 米。" continues a wrapped parameter, not step 60. Keeping
            # its value with the preceding predicate also preserves table facts.
            measurement=MEASUREMENT.match(line.strip())
            measured=bool(measurement and not re.match(r'[a-zA-Z0-9]',line.strip()[measurement.end():]))
            if measured or re.match(r'^\d+(?:\.\d+)?\s*(?:Hz|kHz|fps|bit|次|个|倍|杯)(?:\b|[，。；\s]|$)',line,re.I):start=False
            next_line=next((s.strip() for s in source_lines[line_no+1:] if s.strip()),'')
            if (re.match(r'^\s*(?:当|若|如果)',line) and re.search(r'失败|无法|异常|没有响应|无反应|不成功',line) and
                    re.search(r'步骤|检查|操作',line) and re.match(r'^(?:步骤\s*)?1[.．、)\s]',next_line)):
                start=True
            # The next illustrated panel may begin immediately after a step.
            if (current.rstrip().endswith('。') and re.fullmatch(r'[a-zA-Z0-9.-]{1,10}[\u4e00-\u9fff]{2,8}设置',line.strip())):
                blocks.append(current.strip())
                current = ''
                continue
            if start and current:blocks.append(current.strip());current=''
            current += (' ' if current else '') + line.strip()
        if current:blocks.append(current.strip())
        result=[]
        for block in blocks:
            block = clean_prose(block)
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
    lines=[];titles=set()
    for u in chosen:
        if u.get('show_scope') and u.get('title') and u['title'] not in titles:
            lines.append('**适用章节：'+u['title']+'**');titles.add(u['title'])
        lines.append(f"{clean_prose(u['text'])} [{u['citation']}]")
    return '\n\n'.join(lines),sorted(ids)
