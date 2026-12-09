"""Product and turn resolution without carrying previous assistant claims forward."""
import re
from .query_understanding import conditional_advice
from .intent import task_question, overview_question

def compact(text):
    return re.sub(r'[^a-z0-9\u4e00-\u9fff]','',text.lower())

def alias_pattern(alias):
    return r'[\W_]*'.join(re.escape(c) for c in alias)


def substitute_anaphora(question, product):
    """把句首的“这/它/这个”替换成产品名；没有产品时原样返回。

    选定产品后，用户说“这是什么”，提示词里其实已经有型号了；这里把代词
    换掉，后续的意图判断、检索和生成才能落到这款产品的手册上。
    """
    if not product:
        return question
    return re.sub(
        r'^(?:这(?:个|款|台|部|些)?|那(?:个|款)?|它|该(?:产品|设备)?|此)'
        r'(?=\s*(?:是|有|能|可以|怎么|如何|的|在|支持|$))',
        product, question)

class DialogueResolver:
    def __init__(self,catalog):
        self.catalog=catalog;self.aliases={};self.groups={};self.brands={};self.brand_aliases={}
        manufacturer_names={'华为':{'huawei'},'大疆':{'dji'}}
        weak={'pro','ultra','se','gen12','中文用户手册','官方手册章节摘录'}
        hints={'石头':['扫地机器人','扫地机','roborock'],'WATCH':['手表','watch gt 4'],
               'Mini_4':['无人机','mini 4 pro'],'TP-LINK':['路由器','tplink'],
               '奔图':['打印机','p3300'],'美的':['电饭煲'],'ThinkPad':['笔记本','x1 carbon'],
               'Ender':['3d打印机','ender-3 v3 se'],'宇树':['宇树机器人','unitree g1']}
        for source in catalog:
            parts=source.removesuffix('.pdf').split('_');brand=compact(parts[0]);self.brands[source]=brand
            self.brand_aliases[source]={brand}|manufacturer_names.get(brand,set())
            clean=[p for p in parts[1:] if not any(w in p for w in ['中文','官方','指南','用户','手册','操作','驾驶','汇编'])]
            aliases={compact(p) for p in clean if (len(compact(p))>=3 or re.search(r'\d',p)) and compact(p) not in weak}
            aliases.update([compact(''.join(clean)),compact(''.join(parts[:2])),brand])
            aliases.add(compact(parts[0]+''.join(clean)))
            for name in self.brand_aliases[source]:
                aliases.update({name,compact(name+''.join(clean))})
            # Product families often omit the series prefix in conversation
            # ("Pocket 3", "Action 5 Pro"). Keep the generation with its noun.
            for i, part in enumerate(clean[:-1]):
                if re.fullmatch(r'[A-Za-z]{2,}', part) and clean[i+1].isdigit():
                    model = compact(''.join(clean[i:]))
                    aliases.add(model)
                    aliases.update(name + model for name in self.brand_aliases[source])
            for key,values in hints.items():
                if key in source:aliases.update(compact(v) for v in values)
            aliases.update(brand + a for a in tuple(aliases) if a and a != brand and not a.startswith(brand))
            self.aliases[source]={a for a in aliases if len(a)>=2}
            self.groups[source]=compact(''.join(parts[:2])) if brand=='问界' else source

    def matches(self,question):
        q=compact(question);scores={}
        for source,aliases in self.aliases.items():
            found=[a for a in aliases if a in q]
            if found:scores[source]=max(len(a) for a in found)
        return scores

    def infer(self,question):
        scores=self.matches(question)
        if not scores:return []
        best=max(scores.values())
        return [s for s,v in scores.items() if v==best]

    def strip_products(self,text,sources):
        for source in sources:
            for alias in sorted(self.aliases.get(source,()),key=len,reverse=True):
                pattern=alias_pattern(alias)
                if alias in self.brand_aliases.get(source,set()):
                    # A later brand may be part of the requested application
                    # name. Strip only a leading manufacturer, not every mention.
                    pattern=r'^\s*'+pattern
                text=re.sub(pattern,' ',text,flags=re.I)
            # A manual's descriptive name is bibliographic context, not the
            # requested operation (e.g. a guide for seniors).
            for part in source.removesuffix('.pdf').split('_'):
                if part.lower() in {'ultra','pro','se'}:text=re.sub(r'\b'+re.escape(part)+r'\b',' ',text,flags=re.I)
                if len(part)>=4 and re.search(r'指南|手册|汇编|摘录',part):
                    text=text.replace(part,' ')
        return re.sub(r'\s+',' ',text).strip(' ，。？?')

    def resolve(self,question,selected,active,context,history):
        question=task_question(question)
        scores=self.matches(question);mentioned=self.infer(question)
        switch=re.search(r'(?:换成|换到|换回|改问|回到|换个设备[，,]?|再换回)\s*(.+)',question)
        if switch:
            target=self.infer(re.split(r'[，,。？?]',switch[1])[0])
            if target:mentioned=target
        elif active and len({self.groups[s] for s in scores})>1:
            # Mentioning an attached microphone is not a request to switch away
            # from the current camera. Explicit switching above remains decisive.
            retained=[s for s in active if scores.get(s,0)>len(self.brands.get(s,''))]
            if retained:mentioned=retained
        if selected is not None:
            scope=list(selected)
            if mentioned and not set(scope).intersection(mentioned):
                return {'status':'clarification','answer':'问题中的产品与当前选择的手册不同。请切换产品范围后重试。','active_sources':scope,'dialogue_context':context}
        else:scope=mentioned or active
        # A named but unavailable model must not inherit the available sibling's manual.
        for source in mentioned:
            model_tokens=re.findall(r'[a-z]+\d+[a-z\d]*',compact(source))
            parts=source.removesuffix('.pdf').split('_')
            for i,part in enumerate(parts):
                model_tokens.extend(re.findall(r'[a-z]+\d+[a-z\d]*',compact(part)))
                if i+1<len(parts) and re.fullmatch(r'\d+',parts[i+1]) and re.fullmatch(r'[a-zA-Z]+',part):
                    model_tokens.append(compact(part+parts[i+1]))
            for prefix in {re.match(r'[a-z]+',t)[0] for t in model_tokens}:
                for match in re.finditer(r'(?<![a-z])'+re.escape(prefix)+r'\s*\d+[a-z\d]*',question.lower()):
                    # A measured accessory name (e.g. Action 60 米防水壳)
                    # is not a request for a different camera model.
                    if re.match(r'\s*(?:米|毫米|厘米|分钟|秒|伏|瓦)',question[match.end():]):continue
                    token=compact(match[0])
                    if not any(token in known for known in model_tokens) and prefix not in {'f','wifi'}:
                        return {'status':'clarification','answer':'当前知识库没有这个型号的手册。请核对具体型号，或在产品范围中选择已有手册。','active_sources':[],
                                'dialogue_context':{'pending_question':question}}
        if len({self.groups.get(s,s) for s in scope})>1:
            return {'status':'clarification','answer':'找到多个产品，请选择具体型号后再提问：\n\n'+'\n'.join('- '+s.removesuffix('.pdf').replace('_',' ') for s in scope),
                    'active_sources':[], 'dialogue_context':{'pending_question':question}}
        if not scope and re.search(r'这(?:玩意儿|东西|货|款|个|台|部|相机|设备|机器)|它|该产品|这款产品',question):
            # 模糊指代且没有可继承的产品：直接把可选范围摆出来，比让用户重说一遍更友好。
            names=[s.removesuffix('.pdf').replace('_',' ') for s in sorted(self.catalog)[:8]]
            return {'status':'clarification','active_sources':[],
                    'answer':'你想了解哪款产品？当前手册库里有：\n\n'+'\n'.join('- '+name for name in names)+
                             '\n\n告诉我具体型号，或在“产品范围”里选择手册即可。',
                    'dialogue_context':{'pending_question':question}}
        if not scope and (overview_question(question) or conditional_advice(question) or re.search(r'连接|配网|开机|充电|重置|恢复出厂|没声音|怎么用|上网|清洁|清理|安装|设置|配对|调节|导出|测量',question)):
            return {'status':'clarification','answer':'请先告诉我产品名称或型号，也可以在“产品范围”中选择手册。','active_sources':[],
                    'dialogue_context':{'pending_question':question}}
        changed=bool(scope and active and set(scope)!=set(active))
        task=re.sub(r'^(?:换个设备|再换回|换成|换到|换回|改问|换问(?:同车的)?|回到)[，, ]*','',question).strip()
        task=self.strip_products(task,scope)
        prior=context.get('topic','') if not changed else ''
        if not prior and history and not changed:
            prior=next((self.strip_products(m['content'],scope) for m in reversed(history) if m['role']=='user'), '')
        pending=context.get('pending_question','')
        if mentioned and len(compact(task))<=4 and pending:
            task=self.strip_products(pending,scope)
        # Carry a compact task anchor only for actual anaphora/ellipsis. A new,
        # fully named Wi-Fi question does not inherit the old APP installation.
        unresolved=bool(re.search(r'这种|这个|那次|这次|它|之后.*数据|测完|找到以后|找到后|以后.*加载|先关哪个|还能|同步到手机|^那(?:只有|我|要|能)|等了.{0,18}(?:还没|怎么办)|^换成\s*[\d×x*]|^\d+[×x*]\d+.*模式|不需要.{0,12}了',task))
        if overview_question(task):
            unresolved=False
        anchor=context.get('evidence_topic') or prior
        if context.get('evidence_topic'):
            from .intent import content_terms
            if not any(word in anchor for word in content_terms(prior)):
                anchor=prior
        # The follow-up owns any new numeric setting; the old number must not
        # constrain a comparison such as switching from one panorama to another.
        if re.search(r'\d',task):
            anchor=re.sub(r'\d+(?:\.\d+)?(?:\s*[×x*]\s*\d+)?\s*(?:°|小时|分钟|秒|GHz|bit)?','',anchor,flags=re.I)
        resolved=f'{anchor}；追问：{task}' if unresolved and anchor else task
        return {'status':'prepared','query':resolved or question,'resolved_question':resolved or question,
                'active_sources':scope,'product_changed':changed,'history':[],
                'dialogue_context':{'topic':prior if unresolved and prior else task,'sources':scope}}
