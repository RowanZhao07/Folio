"""Product-independent question operators, not answers or case-specific routes."""
from dataclasses import dataclass
import re
from .tokenizer import tokenize
from .query_understanding import conditional_advice, DURATION, unused_state

CONCEPTS={
    'factory':r'出厂(?:默认值|设置)?|factory\s*(?:defaults?|reset)',
    'custom':r'自定义|custom\s*defaults?',
}
SYNONYMS=[(r'首次|初次','第一次'),(r'卡住|卡着|夹纸|堵纸','卡纸'),
          (r'下水','入水'),(r'刹车','制动踏板'),(r'不粘','不沾'),(r'Bluetooth','蓝牙'),
          (r'还没连(?!接)','还没连接'),(r'一个多小时','超过1小时'),
          (r'一(?:个)?小时','1小时'),(r'两(?:个)?小时','2小时'),
          (r'自己','自行'),(r'取不出|拿不出','无法取出'),(r'充不了电','无法充电'),(r'忘了','忘记'),
          (r'\biPhone\b','iOS'),(r'已经接着','已连接'),
          (r'屏幕太暗|屏幕太亮|调亮|调暗','屏幕亮度'),
          (r'电话号码','号码'),(r'存成联系人|储存联系人','添加联系人'),
          (r'机内','机身内置'),(r'飞机','飞行器'),(r'内录','独立录音'),(r'外置麦克风','外接麦克风'),
          (r'用按键(?=.{0,12}录屏)','使用组合键'),(r'速度等级','Speed Grade')]
SYNONYMS.extend([(r'喷头直径','喷嘴直径'),(r'\b(\d+(?:\.\d+)?)\s*min\b',r'\1分钟'),
                 (r'拿出来|拿出','取出'),(r'没有跟着出来','未取出'),(r'取下|拔出','拆下')])

def search_aliases(text):
    """Normalize wording for matching only; never modify quoted source text."""
    for pattern,replacement in SYNONYMS:text=re.sub(pattern,replacement,text,flags=re.I)
    return text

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
        # "是不是…" and "不是…吗" ask about truth; they do not exclude
        # the feature. Keep the negation for retrieval and answer grounding.
        if (match.start()>0 and question[match.start()-1]=='是') or value.endswith(('吗','么')):
            return match[0]
        if value:excluded.append(value)
        return ' '
    positive=re.sub(r'(?:不是|不要|不想)([^，。；？！,;?]+?)(?=而是|只要|我要|[，。；？！,;?]|$)',remove,question)
    # "十天不用" is a state; "不用无线，而是用数据线" excludes a method.
    positive=re.sub(r'(?:无需|不用)([^，。；？！,;?]+?)(?=[，,]?\s*(?:而是|改用|只用|想用))',remove,positive)
    positive=re.sub(r'^(?:而是|只要|我要)','',positive).strip()
    query=positive
    for pattern,replacement in SYNONYMS:
        # Keep compound phases intact; only ambiguous segmenter boundaries need spaces.
        value=' '+replacement+' ' if replacement in {'卡纸','第一次'} else replacement
        query=re.sub(pattern,value,query,flags=re.I)
    query=re.sub(r'(取出|拆下|安装|放入|打开|关闭)后(?=\S)',r'\1后 ',query)
    query=re.sub(r'(?:请|并请)配(?:对应|相关)?(?:安装|拆卸|手势|示意)?图[。！]?','',query)
    # A duration plus non-use describes storage, even if the user says "没碰".
    # Add retrieval concepts only; never alter the user's duration or source text.
    if conditional_advice(query) and unused_state(query):
        query=query.replace('保存','存放')+' 不使用 存放'
    # "saved before" describes an object, not a new save operation.
    if re.search(r'恢复|还原|加载',query) and re.search(r'保存过|保存的|存过|备份',query):
        query=re.sub(r'恢复|还原','加载',query)
        query=re.sub(r'保存过|保存的|存过','已存',query)
        query+=' 自定义'
    current=query.split('；追问：')[-1]
    words=set(tokenize(current))
    actions=tuple(dict.fromkeys(a for a in re.findall(r'进入|保存|加载|重置|取消|激活|升级|充电|连接|暂停|恢复|退出|预约|导入|导出|切片|入水前|出水后',current)
                              if a in words or a in {'入水前','出水后'}))
    qualifiers=tuple(q for q in ['第一次','单次','连续','独立','自动','已连接','未连接'] if q in current)
    return Intent(query,positive,tuple(excluded),actions,qualifiers)

def content_terms(query):
    low={'这台','这个','那个','进行','应该','可以','需要','运行','使用','支持','操作','具体','地方','还有','多少','现在','以后','能够','一直',
         '根据','按照','手册','产品','说明书','资料','告诉','请问','帮我','教我','介绍','回答','问题','提供','一下','这种','第一次','首次',
         '指南','长辈','玩机','本机','开启','关闭','怎样','如何','完整','流程','结果','推荐','规格','大约','直接','分别','检查','处理','解决','应先','建议','一键','设置','持续'}
    return {t for t in tokenize(query) if len(t)>1 and t not in low and not t.isdigit()}

def topic_terms(query):
    import jieba.posseg
    generic={'步骤','方法','过程','工作','前提','要求','地方','问题','情况','操作','系统','设备','功能','配置','默认值','时长','产品','手册','说明书','资料'}
    return {word.lower() for word,tag in jieba.posseg.cut(query) if tag.startswith('n') and len(word)>1 and word not in generic}


def procedural_question(question):
    current=question.split('；追问：')[-1]
    if conditional_advice(current):return False
    if re.search(r'(?:完整.{0,8}(?:周期|时长)|(?:怎么|如何|怎样)(?:变化|解释))',current):return False
    if re.search(r'各(?:自|应该)?(?:怎么|如何|怎样)',current):return True
    if re.search(r'完整|步骤|流程|依次|顺序|前.*后|怎么操作|怎样操作|一键设置',current):
        return True
    if re.search(r'仍|还是|全部.{0,8}后',current) and not re.search(r'怎么|如何|怎样',current):
        return False
    if re.search(r'忘记|遗失|不需要|无法|失效|不支持',current):
        return False
    factual=re.search(r'吗|能否|是否|多久|多少|多长|时长|长度|哪个地址|什么地址|哪个频段|什么格式|有何限制|有什么限制',current)
    # A first procedural subquestion remains procedural when followed by a
    # factual limit, without turning the latter into an entire extra workflow.
    first=re.split(r'[？?；;]',current)[0]
    if re.search(r'怎么|怎样|如何|在哪里|在哪|哪儿',first) and not re.search(r'吗|能否|是否',first):
        return True
    return not factual and bool(re.search(r'怎么|怎样|如何|在哪里|在哪|哪儿|检查|注意|怎么办',current))


def question_parts(question):
    """Current-turn subquestions, never test IDs or product-specific answers."""
    current=parse_intent(question).query.split('；追问：')[-1]
    pieces=[p.strip(' ，。') for p in re.split(r'[？?；;]',current) if p.strip(' ，。')]
    result=[]
    for piece in pieces:
        result.extend(p.strip() for p in re.split(r'[，,]?(?:或者|或是)|[，,](?=(?:还|再|能|要|需|建议|应该|最多|最少|多久|多少|什么|哪|会|有|密码))',piece) if p.strip())
    return result or [current]


def requested_toggle(question):
    current=question.split('；追问：')[-1]
    if re.search(r'不需要.{0,16}了|恢复正常|(?:怎么|如何|怎样)(?:关闭|关掉)|关闭.{0,12}(?:功能|模式|开关)',current):
        if not re.search(r'开启.{0,4}(?:和|与|/).{0,2}关闭',current):return 'off'
    return None
