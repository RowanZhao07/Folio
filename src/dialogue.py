"""Product and turn resolution without carrying previous assistant claims forward."""
import re

def compact(text):
    return re.sub(r'[^a-z0-9\u4e00-\u9fff]','',text.lower())

def alias_pattern(alias):
    return r'[\W_]*'.join(re.escape(c) for c in alias)

class DialogueResolver:
    def __init__(self,catalog):
        self.catalog=catalog;self.aliases={};self.groups={};self.brands={}
        weak={'pro','ultra','se','gen12','中文用户手册','官方手册章节摘录'}
        hints={'石头':['扫地机器人','扫地机','roborock'],'WATCH':['手表','watch gt 4'],
               'Mini_4':['无人机','mini 4 pro'],'TP-LINK':['路由器','tplink'],
               '奔图':['打印机','p3300'],'美的':['电饭煲'],'ThinkPad':['笔记本','x1 carbon'],
               'Ender':['3d打印机','ender-3 v3 se'],'宇树':['宇树机器人','unitree g1']}
        for source in catalog:
            parts=source.removesuffix('.pdf').split('_');brand=compact(parts[0]);self.brands[source]=brand
            clean=[p for p in parts[1:] if not any(w in p for w in ['中文','官方','指南','用户','手册','操作','驾驶','汇编'])]
            aliases={compact(p) for p in clean if (len(compact(p))>=3 or re.search(r'\d',p)) and compact(p) not in weak}
            aliases.update([compact(''.join(clean)),compact(''.join(parts[:2])),brand])
            if brand=='大疆':aliases.add('dji')
            for key,values in hints.items():
                if key in source:aliases.update(compact(v) for v in values)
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
                text=re.sub(alias_pattern(alias),' ',text,flags=re.I)
        return re.sub(r'\s+',' ',text).strip(' ，。？?')

    def resolve(self,question,selected,active,context,history):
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
            for prefix in {re.match(r'[a-z]+',t)[0] for t in model_tokens}:
                for token in re.findall(r'(?<![a-z])'+re.escape(prefix)+r'\s*\d+[a-z\d]*',question.lower()):
                    token=compact(token)
                    if not any(token in known for known in model_tokens) and prefix not in {'f','wifi'}:
                        return {'status':'clarification','answer':'当前知识库没有这个型号的手册。请核对具体型号，或在产品范围中选择已有手册。','active_sources':[],
                                'dialogue_context':{'pending_question':question}}
        if len({self.groups.get(s,s) for s in scope})>1:
            return {'status':'clarification','answer':'找到多个产品，请选择具体型号后再提问：\n\n'+'\n'.join('- '+s.removesuffix('.pdf').replace('_',' ') for s in scope),
                    'active_sources':[], 'dialogue_context':{'pending_question':question}}
        if not scope and re.search(r'连接|配网|开机|充电|重置|恢复出厂|没声音|怎么用|上网',question):
            return {'status':'clarification','answer':'请先告诉我产品名称或型号，也可以在“产品范围”中选择手册。','active_sources':[],
                    'dialogue_context':{'pending_question':question}}
        changed=bool(scope and active and set(scope)!=set(active))
        task=self.strip_products(question,scope)
        task=re.sub(r'^(?:换个设备|再换回|换成|换到|换回|改问|回到)[，, ]*','',task).strip()
        prior=context.get('topic','') if not changed else ''
        if not prior and history and not changed:
            prior=next((self.strip_products(m['content'],scope) for m in reversed(history) if m['role']=='user'), '')
        pending=context.get('pending_question','')
        if mentioned and len(compact(task))<=4 and pending:
            task=self.strip_products(pending,scope)
        # Carry a compact task anchor only for actual anaphora/ellipsis. A new,
        # fully named Wi-Fi question does not inherit the old APP installation.
        unresolved=bool(re.search(r'这种|这个|那次|这次|它|之后.*数据|测完|以后.*加载|先关哪个|还能|同步到手机',task))
        resolved=f'{prior}；追问：{task}' if unresolved and prior else task
        return {'status':'prepared','query':resolved or question,'resolved_question':resolved or question,
                'active_sources':scope,'product_changed':changed,'history':[],
                'dialogue_context':{'topic':prior if unresolved and prior else task,'sources':scope}}
