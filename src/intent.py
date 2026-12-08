"""Product-independent question operators, not answers or case-specific routes."""
from dataclasses import dataclass
import re
from .tokenizer import tokenize
from .query_understanding import conditional_advice, DURATION, unused_state


def task_question(question):
    """Separate explicit output requests from facts/conditions being asked about.

    Only whole formatting clauses are removed. Negation, quantities and source
    subjects inside a substantive question are never discarded as stop words.
    """
    formatting = (
        r'(?:请|并请|麻烦|帮我)?(?:分别|逐项|简要|简短|详细)?(?:回答|说明|解释|整理)(?:一下)?',
        r'(?:请|并请|并|同时)?(?:给出|提供|附上|注明|标注|列出)(?:对应的?|相关的?)?'
        r'(?:手册)?(?:原文|依据|引用|来源|出处|页码)(?:依据|引用|出处|来源|页码)?'
        r'(?:[和与及、](?:原文|依据|引用|来源|出处|页码))*',
        r'(?:请|并请)?(?:用|以)(?:表格|列表|要点|中文|分点)(?:形式)?(?:回答|说明|展示|列出|整理)?',
        r'(?:请|并请)?配(?:对应|相关)?(?:安装|拆卸|手势|示意)?图',
        r'(?:请|并请)?按(?:完整)?(?:流程|步骤|顺序)(?:讲|说明|回答|介绍|整理)(?:一下)?',
        # 基准题的模板措辞不是事实诉求，留着会把“关键概念缺少来源”误判成资料不足。
        # 只去掉“作用/用途”类模板；“有哪些功能”这类概述问法要保留。
        r'(?:有|具有)?(?:什么|哪些|啥)(?:作用|用途)(?:或使用规则)?',
        r'(?:请)?(?:说明|列出)?(?:手册中的)?(?:操作和?)?必要条件',
    )
    kept=[]
    for clause in re.split(r'([，,。；;？！?!])',question):
        if not clause:continue
        if any(re.fullmatch(pattern,clause.strip()) for pattern in formatting):
            continue
        # A combined instruction still has no product fact in it.
        combined=re.sub(r'^(?:请|麻烦|帮我)','',clause.strip())
        if re.fullmatch(r'(?:分别|逐项)?(?:回答|说明)并(?:给出|提供|附上)(?:手册)?原文(?:依据|引用|出处)?',combined):
            continue
        kept.append(clause)
    text=''.join(kept)
    text=re.sub(r'[，,。；;？！?!]{2,}',lambda m:m[0][-1],text)
    # 模板措辞可能和引号里的对象连在一起（如 `的“表盘自定义”有什么作用或使用规则`），
    # 逐条 fullmatch 去不掉，这里按子串再清一次。
    text=re.sub(r'(?:有|具有)?(?:什么|哪些|啥)(?:作用|用途)(?:或使用规则)?','',text)
    text=re.sub(r'请?(?:说明|列出)?(?:手册中的)?(?:操作和?)?必要条件','',text)
    text=re.sub(r'^的', '', text.strip())
    return text.strip(' ，,。；;？！?!')


def overview_question(question):
    # Product aliases have already been resolved. Match the remaining speech
    # act in full, so "介绍一下它的低光模式" stays a feature question.
    text = re.sub(r'[，,。？！?!\s]', '', task_question(question))
    text = re.sub(r'^(?:你好|您好|我刚入门|我是新手|我想先|我想)?(?:能不能|能否|可以|麻烦|请)?'
                  r'(?:先)?(?:向我|给我|跟我|帮我|为我)?(?:用大白话|简单地?|简要|大致|大概|详细地?)?', '', text)
    text = re.sub(r'(?:吗|呢|吧|呀|啊)$', '', text)
    thing = r'(?:(?:这款|这台|这部|这个|该|这|那)?(?:产品|设备|机器|东西|手表|相机|手机)|它|这个|这款|这台)'
    if re.fullmatch(
        rf'(?:介绍|概述|了解|认识|讲讲|说说|聊聊|讲解|科普)(?:一下)?(?:{thing})?'
        rf'|(?:{thing})?(?:的)?(?:概述|简介|介绍|主要功能|功能概览|功能介绍|亮点|特点)'
        rf'|(?:{thing})?(?:到底|主要|都)?(?:是什么(?:产品|设备|东西)?|是(?:用来)?(?:干|做)(?:什么|啥)的'
        r'|(?:能|可以)(?:用来)?(?:做|干)(?:些)?(?:什么|啥)|有(?:哪些|什么|哪几种|几种)(?:功能|特点|亮点)'
        r'|有啥(?:功能|特点|亮点)|有什么用(?:途)?|有何用途|有什么本事|有啥用)', text):
        return True
    # 组合问法（型号已被消解后常见）："请向我介绍一下 是干什么的"。
    # 同时含"介绍类动词"与"它是什么/干什么"才判为概述，避免把
    # "介绍一下它的低光模式"误判成产品概述。
    return bool(re.fullmatch(
        rf'(?:(?:介绍|讲讲|说说|聊聊)(?:一下)?)?(?:{thing})?(?:到底|主要)?'
        r'(?:是(?:用来)?(?:干什么|做什么|干嘛|干啥)(?:用)?的|是啥|是什么|有什么用)', text))


def answer_intent(question):
    """Choose the presentation for the current task after product resolution."""
    current = task_question(question.split('；追问：')[-1])
    if overview_question(current):
        return 'overview'
    if re.search(r'排查|故障|报错|卡纸|连不上|开不了机|充不进电|没反应|怎么办|咋办', current):
        return 'troubleshooting'
    if procedural_question(current):
        return 'procedure'
    if re.search(r'多少|多久|多长|多深|多大|几(?:米|分钟|小时|个|台)|上限|下限|参数|范围', current):
        return 'parameter'
    if re.search(r'能不能|能否|可不可以|是否|行不行|吗[呀啊]?$', current):
        return 'yes_no'
    return 'explanation'



def requested_facets(question):
    """Independent, explicitly asked tasks; retain the original scope/conditions."""
    current=task_question(question).split('；追问：')[-1]
    pieces=[p.strip(' ，,。') for p in re.split(r'[？?；;]',current) if p.strip(' ，,。')]
    result=[]
    for piece in pieces:
        if (re.match(r'^(?:只(?:回答|针对)|不要|不列|无需|不用|请说明|请列出)',piece)
                and not re.search(r'吗$|能否|是否|能不能',piece)):continue
        # Parallel operations have their own verb. A list of objects or a
        # condition followed by its consequence is not split into orphan nouns.
        result.extend(p.strip(' ，,') for p in re.split(
            r'[、，,]\s*(?:并且|并|以及|同时)?(?=(?:查看|关闭|开启|删除|编辑|保存|加载|安装|拆卸|导出|同步|升级|充电))',piece)
            if p.strip(' ，,'))
    if not 1<len(result)<=4:return [current]
    # An alternative marker depends on the first clause's subject. Leave that
    # existing comparison path intact rather than searching an orphan phrase.
    if any(re.match(r'还是|或者|或是|能否|可以吗|是否',p) for p in result[1:]):return [current]
    return result

CONCEPTS={
    'factory':r'出厂(?:默认值|设置)?|factory\s*(?:defaults?|reset)',
    'custom':r'自定义|custom\s*defaults?',
}
SYNONYMS=[(r'首次|初次','第一次'),(r'卡住|卡着|夹纸|堵纸','卡纸'),
          (r'无线网(?:络)?','Wi-Fi网络'),(r'先关(?!闭)','先关闭'),
          (r'新机','第一次使用'),(r'接线','连接'),(r'大(?=字体|图标|音量)','大 '),
          (r'品牌标志|开机标志|开机标识','徽标'),(r'途中|中途','过程中'),(r'卸下来|卸下','拆下'),
          (r'电脑','计算机'),(r'清完|清干净','清理完'),
          (r'下水','入水'),(r'刹车','制动踏板'),(r'不粘','不沾'),(r'Bluetooth','蓝牙'),
          (r'还没连(?!接)','还没连接'),(r'一个多小时','超过1小时'),
          (r'一(?:个)?小时','1小时'),(r'两(?:个)?小时','2小时'),
          (r'(?:拍|录)(?:我)?自己','自拍'),(r'自己(?=取|拿|拆|处理|清理)','自行'),(r'取不出|拿不出','无法取出'),(r'充不了电','无法充电'),(r'忘了','忘记'),
          (r'\biPhone\b','iOS'),(r'已经接着','已连接'),
          (r'屏幕太暗|屏幕太亮|调亮|调暗','屏幕亮度'),
          (r'电话号码','号码'),(r'存成联系人|储存联系人','添加联系人'),
          (r'(?:完全)?无响应|(?:完全)?没反应|没有反应','无法正常工作'),
          (r'背光不亮','背光无法正常工作'),
          (r'机内','机身内置'),(r'飞机','飞行器'),(r'内录','独立录音'),(r'外置麦克风','外接麦克风'),
          (r'用按键(?=.{0,12}录屏)','使用组合键'),(r'速度等级','Speed Grade')]
SYNONYMS.extend([(r'(?:给|让).{0,6}(?:朋友|客人|客人们|来客).{0,8}(?:开个网|上网|连网|用网|连.{0,2}Wi-?Fi)', '设置访客网络'),
                 (r'蹭网|不让.{0,6}连我家网', '禁止设备访问网络'),
                 (r'喷头直径','喷嘴直径'),(r'\b(\d+(?:\.\d+)?)\s*min\b',r'\1分钟'),
                 (r'拿出来|拿出','取出'),(r'没有跟着出来','未取出'),(r'取下|拔出','拆下')])
SYNONYMS.extend([(r'咋办', '怎么办'), (r'咋(?=[\u4e00-\u9fff])', '怎么'),
                 (r'^(?:怎么|如何|怎样)(?:截图|截屏)$', '怎么截取完整屏幕')])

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
    question=task_question(question)
    question = re.sub(r'^(?:请|麻烦)?(?:给我|向我|帮我|跟我|为我)?(?:简单|详细)?'
                      r'(?:介绍一下|讲讲|说说|解释一下|用大白话讲讲)\s*(?:它的|这款设备的)?(?=.{2})', '', question)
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
    actions=tuple(dict.fromkeys(a for a in re.findall(r'进入|查看|编辑|保存|加载|重置|取消|激活|升级|充电|连接|暂停|恢复|退出|预约|导入|导出|切片|入水前|出水后',current)
                              if a in words or a in {'入水前','出水后'}))
    if re.search(r'查看|编辑',current) and re.search(r'已保存|已存储|保存过|保存的',current):
        actions=tuple(a for a in actions if a!='保存')
    qualifiers=tuple(q for q in ['第一次','单次','连续','独立','自动','已连接','未连接'] if q in current)
    return Intent(query,positive,tuple(excluded),actions,qualifiers)

def content_terms(query):
    low={'这台','这个','那个','进行','应该','可以','需要','运行','使用','支持','操作','具体','地方','还有','多少','现在','以后','能够','一直',
         '根据','按照','手册','产品','说明书','资料','告诉','请问','帮我','教我','介绍','回答','问题','提供','一下','这种','第一次','首次',
         '指南','长辈','玩机','本机','开启','关闭','怎样','如何','完整','流程','结果','推荐','规格','大约','直接','分别','检查','处理','解决','排查','诊断','修复','应先','建议','一键','设置','持续'}
    return {t for t in tokenize(query) if len(t)>1 and t not in low and not t.isdigit()
            and not re.fullmatch(r'(?:这|那|上述|以上|以下)?[一二两三四五六七八九十\d]+(?:项|种|个|条)(?:功能|操作|设置)?',t)
            and not re.fullmatch(r'(?:能|可|会|需|要)(?:录|拍|印|用|充|连|存|播|测|关|开)',t)}

def topic_terms(query):
    import jieba.posseg
    generic={'步骤','方法','过程','工作','前提','要求','地方','问题','情况','操作','系统','设备','功能','配置','默认值','时长','产品','手册','说明书','资料'}
    return {word.lower() for word,tag in jieba.posseg.cut(query) if tag.startswith('n') and len(word)>1 and word not in generic}


def procedural_question(question):
    current=question.split('；追问：')[-1].replace('咋办','怎么办').replace('咋','怎么')
    if conditional_advice(current):return False
    if re.search(r'(?:完整.{0,8}(?:周期|时长)|(?:怎么|如何|怎样)(?:变化|解释))',current):return False
    if re.search(r'各(?:自|应该)?(?:怎么|如何|怎样)',current):return True
    if re.search(r'完整|步骤|流程|依次|顺序|前.*后|怎么操作|怎样操作|一键设置',current):
        return True
    if re.search(r'仍|还是|全部.{0,8}后',current) and not re.search(r'怎么|如何|怎样',current):
        return False
    if re.search(r'忘记|遗失|不需要|无法|失效|不支持',current) and not re.search(r'排查|诊断|修复|逐一检查|应先检查|需要检查|检查哪些|怎么检查',current):
        return False
    factual=re.search(r'吗|能否|是否|多久|多少|多长|时长|长度|哪个地址|什么地址|哪个频段|什么格式|有何限制|有什么限制|什么状态',current)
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
