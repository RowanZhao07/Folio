"""Product-independent question operators, not answers or case-specific routes."""
from dataclasses import dataclass
import re
from .tokenizer import tokenize

CONCEPTS={
    'factory':r'出厂(?:默认值|设置)?|factory\s*(?:defaults?|reset)',
    'custom':r'自定义|custom\s*defaults?',
}
SYNONYMS=[(r'首次|初次','第一次'),(r'卡住|卡着|夹纸|堵纸','卡纸'),
          (r'下水','入水'),(r'刹车','制动踏板'),(r'不粘','不沾'),(r'Bluetooth','蓝牙')]

@dataclass
class Intent:
    query:str
    positive:str
    excluded:tuple
    actions:tuple
    qualifiers:tuple

    def conflicts(self,text):
        compact=re.sub(r'\s+','',text).lower()
        for phrase in self.excluded:
            concepts=[k for k,pattern in CONCEPTS.items() if re.search(pattern,phrase,re.I)]
            if concepts:
                if any(re.search(CONCEPTS[k],text,re.I) for k in concepts):return True
            elif len(phrase)>=3 and re.sub(r'\s+','',phrase).lower() in compact:return True
        return False

def parse_intent(question):
    # A negated question ("不能…吗") is a question, not an exclusion.
    # Only explicit contrast / don't-do requests are removed from the target.
    excluded=[]
    def remove(match):
        value=match[1].strip(' ，。；、 ')
        if value:excluded.append(value)
        return ' '
    positive=re.sub(r'(?:不是|不要|不想|无需|不用)([^，。；？！,;?]+?)(?=而是|只要|我要|[，。；？！,;?]|$)',remove,question)
    positive=re.sub(r'^(?:而是|只要|我要)','',positive).strip()
    query=positive
    for pattern,replacement in SYNONYMS:
        # Keep compound phases intact; only ambiguous segmenter boundaries need spaces.
        value=' '+replacement+' ' if replacement in {'卡纸','第一次'} else replacement
        query=re.sub(pattern,value,query,flags=re.I)
    # "saved before" describes an object, not a new save operation.
    if re.search(r'恢复|还原|加载',query) and re.search(r'保存过|保存的|存过|备份',query):
        query=re.sub(r'恢复|还原','加载',query)
        query=re.sub(r'保存过|保存的|存过','已存',query)
        query+=' 自定义'
    current=query.split('；追问：')[-1]
    words=set(tokenize(current))
    actions=tuple(dict.fromkeys(a for a in re.findall(r'进入|保存|加载|重置|取消|激活|升级|充电|连接|暂停|恢复|退出|预约|入水前|出水后',current)
                              if a in words or a in {'入水前','出水后'}))
    qualifiers=tuple(q for q in ['第一次','单次','连续','独立','自动'] if q in current)
    return Intent(query,positive,tuple(excluded),actions,qualifiers)

def content_terms(query):
    low={'这台','这个','那个','进行','应该','可以','需要','运行','使用','支持','操作','具体','地方','还有','多少','现在','以后','能够','一直'}
    return {t for t in tokenize(query) if len(t)>1 and t not in low and not t.isdigit()}

def topic_terms(query):
    import jieba.posseg
    generic={'步骤','方法','过程','工作','前提','要求','地方','问题','情况','操作','系统','设备','功能','配置','默认值','时长'}
    return {word.lower() for word,tag in jieba.posseg.cut(query) if tag.startswith('n') and len(word)>1 and word not in generic}
