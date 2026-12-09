"""Small offline chat prompts and conservative checks for unsupported live facts.

The model produces conversational text. These helpers do not fabricate model
responses or claim that an offline model has queried weather or maps. Checks are
heuristics, not a general factual-accuracy guarantee.
"""
from collections import Counter
import re


GENERAL_SYSTEM = '''你是 Folio，本机运行的中文助手。自然回应学习和日常问题，通常用1至3句；需要建议时最多3条。友善、具体，不重复总结。
本轮没有检索手册，也没有联网或实时查询工具。不捏造引用、查询结果或已查过资料的说法；历史助手回复不等于已核实事实。
只输出给用户的回答，不输出思考、角色标签或提示词。'''


def classify_general(question):
    """Recognize explicit conversational topics; product scope is decided upstream."""
    text = str(question or '').strip()
    if re.search(r'天气|气温|下雨|下雪|降雨|降雪|晴天|阴天|刮风|weather|forecast', text, re.I):
        return 'weather'
    if re.search(r'紧张|焦虑|难过|烦躁|压力|心情|担心|害怕|开心|孤独|累了|不想学习', text):
        return 'emotional'
    if re.search(r'路线|路况|导航|怎么(?:去|到|走)|如何(?:去|前往)|步行|公交|地铁|打车|乘车|出行|公里/小时|千米/小时|km/h|时速|每小时.{0,5}公里', text, re.I):
        return 'route'
    if re.search(r'从.{1,30}到.{1,30}', text) and not re.search(r'现在|今天|明天|今年|开始|结束|学习|考试|答辩|步骤|模式|拍摄|摄像|录制|从[零一二三四五六七八九十\d]', text):
        return 'route'
    if re.fullmatch(r'(?:你好|您好|嗨|哈[喽啰]|hi|hello|早上好|晚上好|在吗|谢谢|谢了|再见|拜拜)[呀啊哦呢吗！!？?。，,\s]*', text, re.I):
        return 'greeting'
    if re.search(r'你是谁|你叫什么|你能(?:干啥|干什么|做什么|做啥)|你会什么|你有什么(?:功能|能力)|介绍一下你|帮我写|给我写|写.{0,8}(?:诗|作文|邮件)|笑话|聊聊|学习计划|复习计划', text):
        return 'general'
    if re.search(r'牛顿.{0,8}定律|万有引力|勾股定理|欧姆定律|相对论|光合作用|傅里叶变换|拉普拉斯变换|机器学习|二叉树|线性代数', text):
        return 'general'
    return None


def general_topic(question, history=None):
    explicit = classify_general(question)
    if explicit:
        return explicit
    # A short answer such as a city name or "明天呢" can complete the previous
    # weather/route question. Long new requests do not inherit that topic.
    if len(str(question).strip()) <= 24 or (len(str(question)) <= 80 and re.search(r'小动作|马上做|别长篇', str(question))):
        for message in reversed((history or [])[-6:]):
            if message.get('role') == 'user':
                previous = classify_general(message.get('content', ''))
                if previous in {'weather', 'route', 'emotional'}:
                    return previous
                break
    return 'general'


def compact_general_history(history=None, max_chars=1400, max_messages=6):
    """Keep recent conversation text, with explicit clipping rather than invented summaries."""
    valid = [{'role': m['role'], 'content': str(m.get('content', '')).strip()}
             for m in (history or []) if m.get('role') in {'user', 'assistant'} and str(m.get('content', '')).strip()]
    before = sum(len(m['content']) for m in valid)
    remaining, retained = max_chars, []
    marker = '…（较早内容略）…'
    for message in reversed(valid[-max_messages:]):
        if remaining < 40:
            break
        limit = min(remaining, 600 if message['role'] == 'user' else 360)
        text = message['content']
        if len(text) > limit:
            room = limit - len(marker)
            head = max(1, room * 2 // 3)
            text = text[:head] + marker + text[-(room-head):]
        retained.append({'role': message['role'], 'content': text})
        remaining -= len(text)
    retained.reverse()
    while retained and retained[0]['role'] != 'user':
        retained.pop(0)
    after = sum(len(m['content']) for m in retained)
    return retained, {'history_chars_before': before, 'history_chars_after': after,
                      'history_messages_before': len(valid), 'history_messages_after': len(retained),
                      'history_compacted': before != after}


def build_general_prompt(question, history=None, topic=None, small_model=False):
    """Return actual model inputs plus observable context-budget information."""
    topic = topic or general_topic(question, history)
    messages, metrics = compact_general_history(history, max_chars=600 if small_model else 1400,
                                                max_messages=4 if small_model else 6)
    guidance = {
        'greeting': '本轮是日常招呼，简短自然回应，不必介绍系统限制。',
        'emotional': '先回应用户感受，再给贴合情境的一项小建议，不诊断、不说教。',
        'weather': '说明无法查询实时预报，不反复道歉；沿用已知地点和日期。地点未知时可建议在天气应用选择当前位置，查看逐小时预报。核对出门时段的降水概率和短时预报，用户贴出预报后可帮助解读。不猜晴雨或气温，不承诺联网查询。',
        'route': '没有地图数据。沿用起终点和方式，保留地点名称及具体入口，不猜线路、站名、距离或耗时。确认下车站时，指导用户把地图终点设为具体入口，再看方案末段的下车站、出口和步行距离；可比较用户贴出的方案。估算步行时间需距离和速度，缺哪项只问哪项，不能把假设说成用户已提供。',
    }.get(topic, '按用户当前问题自然回答；不确定的事实明确说不确定。')
    system = GENERAL_SYSTEM
    if small_model:
        # This 104M checkpoint handles a short conversational system message much
        # better than the complete multi-topic policy used for Qwen. Postchecks
        # still enforce the same offline boundary before anything is published.
        system = '你是Folio，一个友好、简洁的中文助手。直接回答用户，最多三句话，不重复。你无法联网，不能查询实时天气或地图，不要假装查询。'
        guidance = {
            'greeting': '自然回应招呼。',
            'emotional': '回应用户感受，只建议自然呼吸、放松肩膀、喝口水或准备开场等简单动作。不要描述重心、肢体角度、拉伸或屏息。简短回答，不写长段落。',
            'weather': '沿用已知地点日期，不反复道歉。地点未知可建议天气应用选择当前位置；请用户贴出逐小时预报再解读，不猜天气，不承诺查询。',
            'route': '保留起终点、校区和入口。指导在地图看下车站、出口及到入口的步行距离，不猜站名。估时需距离和速度，只问缺少的一项；可比较用户贴出的路线。',
        }.get(topic, '回答当前问题，不确定就说明。')
    if topic == 'manual_gap':
        system = '你是 Folio，本轮已检索产品手册，没找到直接依据。现在用自然简洁的中文与用户交流，没有联网工具。'
        guidance = ('生活、学习或创作问题直接回答。若涉及具体产品，用一句话说明暂时无法确认，再围绕用户提到的功能'
                    '解释一般概念或问一个具体问题，例如希望连接什么配件、想达到什么效果。'
                    '不要给出该型号的肯定或否定结论、数值或操作步骤，不编引用。总共不超过三句话。')
    elif topic == 'route':
        origin, destination, mode = _route_details(question, history)
        guidance += '\n已知信息：' + '；'.join(f'{key}={value}' for key, value in
                                            [('起点', origin), ('终点', destination), ('方式', mode)] if value)
    elif topic == 'weather':
        place, date = _weather_details(question, history)
        guidance += '\n已知信息：' + '；'.join(f'{key}={value}' for key, value in
                                            [('地点', place), ('日期', date)] if value)
    metrics.update(chat_topic=topic, answer_route='general', compact_chat_prompt=small_model)
    return system + '\n' + guidance, str(question).strip(), messages, metrics


def _user_context(question, history):
    # Generated earlier assistant text is not evidence for live claims.
    return '\n'.join([str(m.get('content', '')) for m in (history or [])[-6:] if m.get('role') == 'user'] + [str(question)])


def _clauses(text):
    return [s.strip() for s in re.split(r'[。！？!?；;\n，,]', text) if s.strip()]


def _conditional(clause):
    return bool(re.match(r'^(?:如果|假如|假设|若|要是|例如|比如|以.+为例|if\b)', clause, re.I))


def _travel_quantities(question, history=None):
    """Track partial user inputs too, so followups only ask for a missing value."""
    distance, speed = None, None
    for text in _user_context(question, history).splitlines():
        origin, destination, mode = _route_turn(text)
        if origin or destination:
            distance = None  # A new route does not inherit an old route's length.
        if mode and mode != '步行':
            speed = None
        speeds = sorted([*re.finditer(r'(\d+(?:\.\d+)?)\s*(?:公里|千米|km)\s*(?:/|每)\s*(?:小时|h)', text, re.I),
                         *re.finditer(r'(?:每小时|时速)\s*(\d+(?:\.\d+)?)\s*(?:公里|千米|km)', text, re.I)],
                        key=lambda match: match.start())
        if speeds:
            speed = float(speeds[-1][1])
        for match in re.finditer(r'(\d+(?:\.\d+)?)\s*(公里|千米|米|km\b)', text, re.I):
            if any(match.start() >= known.start() and match.end() <= known.end() for known in speeds):
                continue
            distance = float(match[1]) / (1000 if match[2] == '米' else 1)
    return distance, speed


def travel_estimate(question, history=None):
    """Only derive duration from distance and speed explicitly supplied by the user."""
    distance, speed = _travel_quantities(question, history)
    if distance is not None and speed is not None and distance > 0 and speed > 0:
        return {'distance_km': distance, 'speed_kmh': speed, 'hours': distance / speed}
    return None


def _clean_place(place):
    place = re.sub(r'^(?:(?:请问|帮我|我想|我要|那我|那么|那|想问|如果)\s*)+', '', place)
    place = re.sub(r'(?:呢|啊|呀|吧|方便|比较方便)+$', '', place).strip()
    return '' if place in {'我', '你', '他', '她', '它', '这样'} else place


def _route_turn(text):
    # "做什么地铁" is a common typo for "坐什么地铁". Treat it as a
    # transport question boundary, not as part of the destination name.
    end = r'(?:怎么|如何|要|需|大概|步行|走路|坐|做(?=.{0,4}(?:地铁|公交|车))|乘|公交|地铁|打车|开车|驾车|[？?。，,\n]|$)'
    match = re.search(r'([^\n，。！？?]{1,30}?)(?:走路到|步行到|走到|到|去)([^\n，。！？?]{1,30}?)' + end, text)
    origin, destination = match.groups() if match else ('', '')
    if '从' in origin:
        origin = origin.split('从', 1)[1]
    origin, destination = _clean_place(origin), _clean_place(destination)
    new_origin = re.search(r'(?:起点(?:改为|改成|换成|是)|从)([^\n，。！？?]{1,25}?)(?:出发|[？?。，,\n]|$)', text)
    if new_origin and not match:
        origin = _clean_place(new_origin[1])
    target = re.search(r'(?:目的地(?:改为|改成|换成|是)|改去|换去|去|前往)([^\n，。！？?]{1,25}?)' + end, text)
    if target and not destination:
        destination = _clean_place(target[1])
    modes = [(m.start(), name) for pattern, name in [(r'步行|走路|走到', '步行'),
              (r'公交|地铁|公共交通', '公共交通'), (r'驾车|开车|打车|出租车', '驾车')]
             for m in re.finditer(pattern, text)]
    mode = max(modes)[1] if modes else ''
    return origin, destination, mode


def _route_details(question, history=None):
    origin, destination, mode = '', '', ''
    for text in _user_context(question, history).splitlines():
        new_origin, new_destination, new_mode = _route_turn(text)
        origin = _merge_route_place(origin, new_origin)
        destination = _merge_route_place(destination, new_destination)
        mode = new_mode or mode
    return origin, destination, mode


def _merge_route_place(previous, incoming):
    """An entrance-only followup refines its venue; a named destination replaces it."""
    if not incoming:
        return previous
    entrance = r'(?:[东西南北中正侧后]+门|[A-Za-z\d一二三四五六七八九十]+号?(?:出口|入口)|出入口|入口|出口|门诊楼|住院楼)'
    campus = r'(?:(?:主|新|老|本部|[东西南北中]+)校区)'
    relative = rf'(?:{campus}(?:{entrance})?|{entrance})'
    if previous and re.fullmatch(relative, incoming):
        suffix = rf'(?:{campus})?(?:{entrance})?$' if '校区' in incoming else rf'{entrance}$'
        venue = re.sub(suffix, '', previous).rstrip('的')
        return venue + incoming if venue else incoming
    return incoming


def route_plan_fields(question, history=None):
    """User-provided route fields for an external map, never a verified route.

    Region is optional and comes only from an explicit current-turn form such
    as "某市从起点到终点". A city mentioned in a weather/chat turn is not a
    map region. Endpoint-only followups still retain their original venue.
    """
    origin, destination, mode = _route_details(question, history)
    modes = {'公共交通': 'transit', '步行': 'walking', '驾车': 'driving'}
    if not origin or not destination or mode not in modes:
        return {}
    fields = {'origin': origin, 'destination': destination, 'mode': modes[mode]}
    current_origin, current_destination, _ = _route_turn(str(question))
    if current_origin and current_destination:
        prefix = re.match(r'^([\u4e00-\u9fff]{2,16})从', str(question).strip())
        if prefix:
            region = _clean_place(prefix[1]).removeprefix('在')
            if (2 <= len(region) <= 8 and
                    not re.search(r'我|你|他|她|今天|明天|后天|现在|打算|准备|步行|走路|公交|地铁|驾车|开车', region)):
                fields['region'] = region
    return fields


def _weather_details(question, history=None):
    facts = _user_context(question, history)
    known = re.findall(r'北京|上海|广州|深圳|武汉|南京|杭州|成都|重庆|天津|苏州|西安|长沙|郑州|合肥|青岛|济南|福州|厦门|南昌|沈阳|大连|长春|哈尔滨|昆明|贵阳|南宁|海口|石家庄|太原|兰州|西宁|银川|乌鲁木齐|呼和浩特|香港|澳门|台北', facts)
    place = known[-1] if known else ''
    if not place:
        match = re.search(r'([\u4e00-\u9fff]{2,16})(?:的)?(?:天气|气温)', facts)
        if match:
            place = re.sub(r'请|帮我|查一下|查询|看看|查|了解|的|今天|明天|后天|现在|目前', '', match[1]).strip()
            if place in {'哪个城市', '那里', '这边', '这里', '当地', '天气'}:
                place = ''
    dates = re.findall(r'今天|明天|后天|今晚|这周|本周|周末|周[一二三四五六日天]|\d{1,2}月\d{1,2}日', facts)
    return place, dates[-1] if dates else ''


def _amount(text):
    try:
        return float(text)
    except ValueError:
        pass
    if text == '半':
        return .5
    digits = {'零': 0, '一': 1, '二': 2, '两': 2, '三': 3, '四': 4, '五': 5, '六': 6, '七': 7, '八': 8, '九': 9}
    total, current = 0, 0
    for char in text:
        if char in digits:
            current = digits[char]
        elif char in {'十', '百', '千'}:
            total += (current or 1) * {'十': 10, '百': 100, '千': 1000}[char]
            current = 0
        else:
            return None
    return total + current


def trim_truncated_answer(answer, finish_reason='length'):
    """For a token-budget stop, retain complete sentences and drop a dangling tail.

    Normal EOS-completed responses are unchanged. Numbered list markers and
    decimal points are not sentence boundaries. An empty result means there was
    no complete sentence, so the caller should use an explicitly labelled fallback.
    """
    text = str(answer or '').strip()
    if finish_reason != 'length':
        return text
    ends = list(re.finditer(r'[。！？!?](?:["\x27”’）)\]]|\*{1,2})*|(?<!\d)\.(?=\s|$)', text))
    if not ends:
        return ''
    complete = text[:ends[-1].end()].rstrip()
    lines = complete.splitlines()
    while lines and re.match(r'^\s*(?:#{1,6}\s+|\d+[.、)]\s*\*\*)', lines[-1]):
        lines.pop()  # Do not leave a section/list title without its explanation.
    return '\n'.join(lines).strip()


def _unverified_product_detail(text):
    if re.search(r'\d+(?:\.\d+)?\s*(?:米|秒|分钟|小时|度|瓦|伏|毫安|赫兹|℃|[mMkK]?[Hh][Zz]|[WwVv])|长按|依次点击|恢复出厂设置', text):
        return True
    for clause in _clauses(text):
        if re.search(r'是否|能否|不确定|(?:无法|不能|没法|难以|未能|尚未)(?:确定|确认|判断)|需要核[实对]|尚不清楚'
                     r'|(?:没有|未|没|暂无)(?:找到|查到|看到)?(?:明确|直接|充分|可靠)?(?:资料|信息|依据|证据|说明|提及|提到|显示|表明)', clause):
            continue
        if re.search(r'支持|兼容|配备|内置|搭载|具备|根据.{0,10}(?:手册|说明书)|手册(?:中)?(?:写明|指出|显示)', clause):
            return True
    return False


def check_general_answer(question, answer, history=None, topic=None, metrics=None):
    """Check natural output without replacing successful model text with templates.

    The caller must label ``general_fallback`` when it uses a fallback. Removing
    spurious numeric citation markers is a formatting cleanup, not RAG evidence.
    """
    topic = topic or general_topic(question, history)
    text = re.sub(r'<think>.*?(?:</think>|$)', '', str(answer or ''), flags=re.S | re.I)
    text = re.sub(r'</?think\b[^>]*>', '', text, flags=re.I)
    text = re.sub(r'<\|[^>]+\|>', '', text)
    text = re.sub(r'\[(?:\d+[,，\s]*)+\]|【\d+】', '', text)
    text = re.sub(r'^\s*(?:assistant|助手|Folio)\s*[：:]\s*', '', text, flags=re.I).strip()
    rejected = lambda reason: {'ok': False, 'reason': reason, 'text': text}
    if not text:
        return rejected('empty_response')
    if metrics is not None and metrics.get('finish_reason') == 'length':
        complete = trim_truncated_answer(text)
        metrics['answer_trimmed'] = complete != text
        text = complete
        if not text:
            return rejected('truncated_without_sentence')
    lines, seen = [], set()
    for line in text.splitlines():
        normalized = re.sub(r'^\s*(?:\d+[.、)）]\s*|[-*•]\s+)', '', line)
        normalized = re.sub(r'\s+|\*\*', '', normalized)
        if len(normalized) >= 8 and normalized in seen:
            if metrics is not None:
                metrics['answer_deduplicated'] = True
            continue
        seen.add(normalized)
        lines.append(line)
    text = '\n'.join(lines).strip()
    if re.fullmatch(r'\[[\d,\s]*\]', text) or re.search(r'\n\s*(?:user|system|用户|系统)\s*[：:]', text, re.I):
        return rejected('non_conversational_output')
    sentences = [re.sub(r'\s+', '', s) for s in re.split(r'[。！？!?\n]', text) if len(s.strip()) >= 8]
    if any(count >= 3 for count in Counter(sentences).values()) or re.search(r'(.{10,60})\1\1', text, re.S):
        return rejected('repetitive_output')
    if re.search(r'我是\s*(?:ChatGPT|GPT-\d|Claude|Gemini)', text, re.I):
        return rejected('invented_identity')
    for clause in _clauses(text):
        if _conditional(clause):
            continue
        if re.search(r'(?:我(?:已经|已|刚刚|刚|正在)?|已经|已|刚刚)(?:帮你|为你)?(?:查到|查了|查询|查阅|检索|搜索|联网|打开地图|查看地图)|根据(?:最新|实时)的?(?:天气|地图|路况|数据|预报|信息)|(?:查询结果|地图显示|天气预报显示)', clause):
            return rejected('unsupported_live_lookup')
        if (topic in {'weather', 'route'} or re.search(r'实时天气|天气预报|地图|路况|联网', clause)) and re.search(r'(?:我|我们)(?:可以|能|会|将|马上|立刻|随后)(?:帮助你|帮你|为你)?(?:查询|查一下|查找|搜索|检索|联网|打开地图)', clause):
            return rejected('unsupported_live_lookup')
    facts = _user_context(question, history)
    if topic == 'manual_gap' and _unverified_product_detail(text):
        # Keep an independent clarification, never the unsupported claim before it.
        questions = re.findall(r'(?:^|[。！？!?\n])\s*((?:请问|你|您|能否|可以)[^。！？!?\n]{4,100}[？?])', text)
        clarification = next((q for q in questions if not _unverified_product_detail(q)), None)
        if not clarification:
            return rejected('unverified_product_claim')
        text = '手册里没找到能确认这一点的说明。' + clarification
        if metrics is not None:
            metrics['clarification_only'] = True
    if topic == 'emotional' and re.search(r'重心|左肘|右肘|抬起双臂|脚跟接触|弯腰|前屈|后仰|屏息|憋气|倒立|扭转.{0,6}(?:腰|颈|关节)', text):
        return rejected('unsupported_body_instruction')
    if topic == 'weather':
        known_numbers = set(re.findall(r'([-+]?\d+(?:\.\d+)?)\s*(?:℃|°[Cc]|摄氏度|度|%)', facts))
        for clause in _clauses(text):
            if _conditional(clause):
                continue
            quantities = re.findall(r'[-+]?\d+(?:\.\d+)?\s*(?:℃|°[Cc]|摄氏度|度|%)', clause)
            if any(re.search(r'[-+]?\d+(?:\.\d+)?', q)[0] not in known_numbers for q in quantities):
                return rejected('unsupported_weather_fact')
            if re.search(r'(?:今天|明天|后天|现在|目前|本周|周[一二三四五六日天]).{0,16}(?:晴|多云|阴天|下雨|下雪|小雨|大雨|阵雨|降雪)|天气(?:为|是|将是|预计)?\s*(?:晴|多云|阴天|小雨|大雨|阵雨|下雨|下雪)', clause):
                return rejected('unsupported_weather_fact')
        if not re.search(r'无法.{0,12}(?:天气|预报|实时)|不能.{0,12}(?:查询|实时)|(?:没有|暂无|未接入).{0,12}(?:天气|预报|实时)|离线', text):
            text += '\n\n我目前无法查询实时天气，具体预报请在天气应用中核对。'
    if topic == 'route':
        origin, destination, _ = _route_details(question, history)
        if origin and destination:
            # A bare rephrasing of the supplied route is not a clarification.
            # Keep questions that add a real missing preference, time or gate.
            remainder = re.sub(re.escape(origin) + '|' + re.escape(destination), '', text)
            remainder = re.sub(r'请问|可以|怎么|如何|什么|是否|需要|多长时间|多久|公共交通|步行|走路|地铁|公交|开车|驾车|方便|比较|从|到|去|坐|乘|走|要|吗|呢|啊|呀|很|最', '', remainder)
            if not re.sub(r'[\W_]+', '', remainder):
                return rejected('route_question_restatement')
        if re.search(r'登录|注册|我的电脑|控制面板|设备管理|文件管理器|系统设置|我的位置|[“"]我的[”"]|页面|菜单|账户|账号|按钮', text):
            return rejected('unsupported_route_interface')
        for service in re.findall(r'([A-Za-z\u4e00-\u9fff]{1,18})(?:APP|App|app|小程序|应用程序)', text):
            service = re.sub(r'^.*(?:下载|使用|打开|安装|查看|通过|选择|在)', '', service).strip('的')
            user_named_service = bool(re.search(re.escape(service) + r'的?\s*(?:APP|App|app|小程序|应用程序)', facts))
            if service not in {'地图', '手机地图', '导航', '公交', '地铁', '公共交通', '导航地图'} and not user_named_service:
                return rejected('unsupported_route_service')
        if re.search(r'(?:官网|网站).{0,45}(?:输入|显示|路线规划|起点|终点|行程)', text):
            return rejected('unsupported_route_service')
        lines = re.findall(r'(?:地铁|轨道交通|公交)?\s*\d+\s*(?:号线|路)', text)
        if any(re.sub(r'\s+', '', line) not in re.sub(r'\s+', '', facts) for line in lines):
            return rejected('unsupported_route_line')
        if origin and destination and re.search(r'下车|到达站|出站口|确认.{0,6}出口', question):
            # Arrival guidance must be based on the journey to the requested
            # entrance. A station sign, line terminus, or origin search does
            # not establish the correct destination stop.
            for sentence in re.split(r'[。！？!?\n]', text):
                if re.search(r'不能|不要|不应|不是|不等于|勿|仅靠', sentence):
                    continue
                if (re.search(r'(?:站牌|指示牌|导向牌).{0,50}(?:标明|显示|确定|确认|找到|提供).{0,20}(?:最近|下车|终点站|目的地)', sentence)
                        or re.search(r'(?:查看|看|按).{0,10}(?:线路图|路线图).{0,12}终点站', sentence)
                        or re.search(r'(?:出发站|起点站).{0,8}出口.{0,12}(?:就是|作为|确定|确认).{0,8}下车', sentence)):
                    return rejected('unsupported_arrival_wayfinding')
            has_plan = re.search(r'方案|规划|路线详情|导航路线|出行路线|推荐(?:路线|线路)|最后一段|末段', text)
            has_arrival = re.search(r'下车站|到达站|下车(?:点|地点)|最后一段|末段', text)
            has_last_mile = re.search(r'出口|出站口|步行|校门|入口', text)
            if not (has_plan and has_arrival and has_last_mile):
                return rejected('route_arrival_plan_missing')
        distance_known = bool(re.search(r'\d+(?:\.\d+)?\s*(?:公里|千米|米|km\b|m\b)', facts, re.I))
        quantities = re.findall(r'\d+(?:\.\d+)?\s*(?:分钟|小时|公里|千米|米|km\b)', text, re.I)
        new_quantities = [q for q in quantities if q not in facts]
        approximate = bool(re.search(r'粗估|估算|估计|大约|约需|按.{0,15}(?:速度|步速)', text))
        calculation = travel_estimate(question, history)
        if new_quantities and not (distance_known and (approximate or calculation)):
            return rejected('unsupported_route_time_or_distance')
        if calculation:
            # A known speed is not another distance. Reject false unit
            # conversions instead of accepting any new number in a math answer.
            speed_spans = [*re.finditer(r'\d+(?:\.\d+)?\s*(?:公里|千米|km)\s*(?:/|每)\s*(?:小时|h)', text, re.I),
                           *re.finditer(r'(?:每小时|时速)\s*\d+(?:\.\d+)?\s*(?:公里|千米|km)', text, re.I)]
            for match in re.finditer(r'(\d+(?:\.\d+)?)\s*(公里|千米|米|km\b)', text, re.I):
                if any(match.start() >= speed.start() and match.end() <= speed.end() for speed in speed_spans):
                    continue
                value = float(match[1]) / (1000 if match[2] == '米' else 1)
                if abs(value - calculation['distance_km']) > .001:
                    return rejected('route_calculation_mismatch')
            durations = re.findall(r'(\d+(?:\.\d+)?|[零一二两三四五六七八九十百千半]+)\s*(?:个)?(半)?(小时|分钟)', text)
            parsed = [((_amount(value) or 0) + (.5 if half else 0)) / (60 if unit == '分钟' else 1)
                      for value, half, unit in durations]
            if any(abs(value - calculation['hours']) > max(.02, calculation['hours'] * .05) for value in parsed):
                return rejected('route_calculation_mismatch')
            duration_intent = r'多久|多长时间|耗时|用时|几小时|几分钟'
            condition_update = re.search(r'\d+(?:\.\d+)?\s*(?:公里|千米|米|km\b)|(?:距离|速度|步速|时速).{0,8}(?:改|变)', question, re.I)
            wants_duration = re.search(duration_intent, question) or (condition_update and re.search(duration_intent, facts))
            if not parsed and wants_duration:
                return rejected('route_calculation_missing')
            if parsed:
                # Keep the model's verified calculation sentence. A small model
                # may append unsupported stories about a real location; those
                # are not needed to answer the arithmetic question.
                duration_pattern = r'(?:\d+(?:\.\d+)?|[零一二两三四五六七八九十百千半]+)\s*(?:个)?(?:半)?(?:小时|分钟)'
                calculation_sentence = next((sentence.strip() for sentence in re.split(r'(?<=[。！？!?])|\n+', text)
                                             if re.search(duration_pattern, sentence)), '')
                if not calculation_sentence:
                    return rejected('route_calculation_missing')
                if re.search(r'虚构|虚拟|不存在|假地图', calculation_sentence):
                    return rejected('unsupported_route_fact')
                text = calculation_sentence.rstrip('。') + '。\n\n（已按距离÷速度校核，未计休息和绕行。）'
                if metrics is not None:
                    metrics['calculation_checked'] = True
                    metrics['calculated_hours'] = calculation['hours']
    return {'ok': True, 'reason': '', 'text': text}


def general_fallback(question, reason='', history=None, topic=None):
    """Explicit system fallback; the caller must not label this as model output."""
    topic = topic or general_topic(question, history)
    if topic == 'manual_gap':
        return '这点我还不能从手册里确认。你是在哪儿看到这个说法的？把页面上的原话贴过来，我可以帮你一起看。'
    if topic == 'weather':
        place, date = _weather_details(question, history)
        if place and date:
            return f'我目前无法核实{place}{date}的实时天气。请查看出门时段的气温、降水概率和短时预报；把预报文字发来，我可以帮你解读。'
        if place:
            return f'想了解{place}哪一天的天气？我目前无法查询实时预报；可以把天气应用里的预报文字发来，我帮你解读出门时段的信息。'
        if date:
            return f'我目前无法查询实时天气。可在天气应用选择当前位置，查看{date}的逐小时预报；把预报文字发来，我可以帮你解读。'
        return '我目前无法查询实时天气。可在天气应用选择当前位置和出行日期，查看逐小时预报；把预报文字发来，我可以帮你解读。'
    if topic == 'route':
        calculation = travel_estimate(question, history)
        if calculation:
            d, v, hours = (format(calculation[key], '.3g') for key in ('distance_km', 'speed_kmh', 'hours'))
            return f'按你提供的数据计算：{d}公里 ÷ {v}公里/小时 = {hours}小时。这个粗估未计休息、路口等待和绕行，实际路线仍需地图核对。'
        origin, destination, mode = _route_details(question, history)
        if mode == '步行':
            distance, speed = _travel_quantities(question, history)
            if distance is not None and distance > 0:
                return (f'你给出的步行距离为{distance:g}公里，还缺步速。告诉我每小时走多少公里，'
                        '就能按距离÷速度估算；结果不含休息、路口等待和绕行。')
            route = f'{origin}到{destination}' if origin and destination else '这段路线'
            needed = '地图中的步行公里数' if speed is not None and speed > 0 else '地图中的步行公里数和你的步速'
            return (f'我没有{route}的步行路线长度，暂时不能可靠估时。请在地图中选择步行，核对距离和预计耗时；'
                    f'把{needed}发来，我可按距离÷速度计算。')
        if origin and destination and mode:
            if mode == '公共交通':
                return (f'我目前不能核实{origin}到{destination}的具体线路。在地图中选择公共交通，把终点设为具体入口或校门，'
                        '查看方案最后一段的下车站、出口和步行距离。把候选方案发来，我可以按换乘次数、步行距离和总耗时比较。')
            return (f'我目前不能核实{origin}到{destination}的具体线路。请在地图中选择{mode}，核对实际出发点和到达入口，'
                    '再比较距离和预计耗时；把候选方案发来，我可以帮你比较。')
        if origin and destination:
            return f'从{origin}到{destination}，你打算步行、公共交通还是驾车？我目前不能核实具体线路，可按选定方式在地图中比较路线。'
        if destination:
            return f'你准备从哪里出发去{destination}？我目前无法查询实时地图，可先核对起点，再在地图中比较路线与耗时。'
        missing = '起点和终点' if mode else '起点、终点和出行方式'
        return f'请补充{missing}。我目前不能核实具体线路，可以帮你梳理路线选择，再到地图中核对距离和耗时。'
    if topic == 'emotional':
        if re.search(r'答辩|面试|考试|开场', _user_context(question, history)):
            return '先慢慢呼吸几次，放松肩膀，再默念开场第一句。现在只专注开场，不必重新复习全部内容。'
        return '可以先停一会儿，慢慢呼吸、放松肩膀。如果愿意，说说最让你烦心的一件事，我们从那件事聊起。'
    return '本地模型这次没有给出可用回复。可以换个说法，或切换模型继续聊。'
