"""Bounded query reformulation. A rewrite is a search query, never evidence."""
from collections import Counter
import re

REWRITE_SYSTEM = '''把用户口语问题改成书面中文检索问题。不要回答，不改变数量、单位、否定、比较方向和事实，不添加产品型号。
例：用户说“设备不亮了咋弄”，改为“设备无法开机，应该如何处理？”
例：用户说“放了两天没动它，要咋办”，改为“两天未使用，该如何处理？”
只输出改写后的一句问题，不输出解释。'''

NUMBER = r'(?:\d+(?:\.\d+)?|[零〇一二两三四五六七八九十百千万半]+)(?:多|来|几)?'
DURATION = re.compile(NUMBER+r'\s*(?:个)?(?:小时|分钟|秒|天|周|星期|礼拜|月|年)',re.I)
MEASUREMENT = re.compile(r'(\d+(?:\.\d+)?)\s*(毫安时|毫升|毫米|厘米|km/h|GHz|MHz|mAh|Wh|GB|W|V|A|%|℃|°C|度|米)',re.I)


def numeral(text):
    if re.fullmatch(r'\d+(?:\.\d+)?',text):return str(float(text))
    digits=dict(zip('零〇一二两三四五六七八九','001223456789'))
    if text=='半':return '0.5'
    if '十' in text and not any(x in text for x in '百千万'):
        a,b=text.split('十',1)
        if (not a or a in digits) and (not b or b in digits):return str(float(int(digits.get(a,'1'))*10+int(digits.get(b,'0'))))
    return str(float(digits[text])) if text in digits else text


def duration_signature(text):
    values=[]
    for m in DURATION.finditer(text):
        s=re.sub(r'\s+|个','',m[0]);unit=re.search(r'小时|分钟|秒|天|周|星期|礼拜|月|年',s)[0]
        amount=s[:-len(unit)];approx=bool(re.search(r'多|来|几',amount))
        amount=re.sub(r'多|来|几','',amount)
        values.append((numeral(amount),'周' if unit in {'星期','礼拜'} else unit,approx))
    return Counter(values)


def unused_state(text):
    return bool(re.search(r'(?:未|不|没有|没)\s*(?:使用|用过?|动过?|碰过?|接触)|闲置|搁置',text))


def valid_rewrite(original,rewritten):
    """Reject obvious factual mutations; retrieval/source checks still follow."""
    if not rewritten or len(rewritten)>240 or len(rewritten.splitlines())>1:return False
    if duration_signature(original)!=duration_signature(rewritten):return False
    identifiers=re.findall(r'(?<![a-zA-Z0-9_])[a-zA-Z][a-zA-Z0-9_-]{2,}',original)
    if any(value.lower() not in rewritten.lower() for value in identifiers):return False
    strip=lambda s:DURATION.sub('',s)
    if Counter(re.findall(r'\d+(?:\.\d+)?',strip(original)))!=Counter(re.findall(r'\d+(?:\.\d+)?',strip(rewritten))):return False
    measures=lambda s:Counter((str(float(n)),u.lower()) for n,u in MEASUREMENT.findall(s))
    if measures(original)!=measures(rewritten):return False
    if unused_state(original) and not unused_state(rewritten):return False
    for excluded in re.findall(r'(?:不是(?:问|要)?|不要|不想)([^，。；？！,;?]+)',original):
        actions=re.findall(r'安装|拆卸|开启|关闭|导入|导出|重置',excluded)
        if any(a in rewritten for a in actions) and not re.search(r'不是|不要|不想|不询问',rewritten):return False
    for pattern in (r'超过|大于|多于',r'小于|少于|不到',r'至少|不低于',r'最多|不超过'):
        if re.search(pattern,original) and not re.search(pattern,rewritten):return False
    # "能不能/可不可以" is a yes/no question operator, not a negative
    # operating condition. Any real negation after that operator still stays.
    negative_source=re.sub(r'能不能|可不可以|是不是|会不会|有没有','是否',original)
    if re.search(r'不支持|不能|无法|没有|没|不要|不想|不使用|不用|无需',negative_source) and not re.search(r'不|没|未|无|故障|失败',rewritten):return False
    return True


def conditional_advice(question):
    current=question.split('；追问：')[-1]
    current=re.sub(r'(?:不是|不要|不想)[^，。；,;]+[，,;；]','',current)
    if re.search(r'完整|全部步骤|依次|顺序|流程|如何安装|怎么安装',current):return False
    if re.search(r'开机|无法充电|充不进|没反应|发热|发烫|故障|连接失败|拍摄|录制',current):return False
    asks=re.search(r'怎么办|咋(?:办|整|弄)|咋处理|(?:怎么|如何|怎样)(?:处理|保存|存放|保养)|要做什么|该做什么',current)
    return bool(asks and DURATION.search(current) and re.search(r'超过|大于|未|没|不用|不使用|放|闲置|搁',current))


def needs_rewrite(question):
    # Clear unsupported factual requests do not benefit from paraphrasing.
    # Recovery targets informal wording, failed operations and condition ellipsis.
    return conditional_advice(question) or informal_query(question) or bool(re.search(
        r'新机|先关(?!闭)|接线|无线网|大(?:字体|图标|音量)|一键|怎么进|怎样进|如何进|还是不|仍不|自己.{0,6}(?:取不出|拿不出)',question))


def informal_query(question):
    return bool(re.search(r'咋|啥|玩意|搁|吃灰|摁|没碰|没动静|没反应|不进去|不进电|用不了|打不开|点不动|不灵|搞不定|怎么弄|怎么搞|怎么回事|不行了',question.split('；追问：')[-1]))
