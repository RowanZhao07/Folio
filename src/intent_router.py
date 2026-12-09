"""口语鲁棒的意图路由：正则快路径 + 向量原型匹配 + 本地模型兜底。

A 方案：复用已加载的 bge-small-zh（dense 检索同一个编码器），把用户问题与
各意图的“口语原型句”做余弦相似度匹配。对同义改写、口语词（整啥/唠唠/这货）
比正则稳健得多，且无需训练。

B 方案：当向量匹配的置信度不足（低于阈值或与第二名差距过小）时，调用当前
已加载的本地模型输出一个 JSON 意图，作为兜底。

正则只保留“高置信、零成本”的快路径；匹配不到就交给向量/模型，而不是像
原来的 `answer_intent` 那样直接落到 explanation。
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import re
import threading
from zipfile import BadZipFile
from dataclasses import dataclass, field

INTENTS = ('overview', 'procedure', 'parameter', 'troubleshooting', 'yes_no', 'explanation')

CLASSIFIER_PATH = Path(__file__).resolve().parents[1] / 'models' / 'intent-classifier.pt'
CLASSIFIER_HIDDEN = (256, 128, 64, 32, 16)


def load_classifier_weights(path):
    """Load the matching NumPy export or read a newly trained PyTorch checkpoint."""
    import numpy as np
    export = path.with_suffix('.npz')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if export.exists():
        try:
            with np.load(export, allow_pickle=False) as data:
                if data['checkpoint_sha256'].item() == digest:
                    layers = [(data[key], data[key.replace('weight', 'bias')])
                              for key in data.files if key.endswith('.weight')]
                    return layers, tuple(data['labels'].tolist())
        except (ValueError, OSError, KeyError, BadZipFile, EOFError):
            pass
    import torch
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    weights = checkpoint['state_dict']
    layers = [(weights[key].numpy(), weights[key.replace('weight', 'bias')].numpy())
              for key in weights if key.endswith('.weight')]
    return layers, tuple(checkpoint.get('labels') or INTENTS)


def classifier_probabilities(vector, layers):
    """Evaluate Linear/GELU layers with dropout disabled, as in model.eval()."""
    import numpy as np
    values = np.asarray(vector, dtype=np.float32).reshape(-1)
    for weight, bias in layers[:-1]:
        values = weight @ values + bias
        erf = np.fromiter((math.erf(x / math.sqrt(2)) for x in values), dtype=np.float32)
        values = .5 * values * (1 + erf)
    weight, bias = layers[-1]
    logits = weight @ values + bias
    exp = np.exp(logits - logits.max())
    return exp / exp.sum()


def build_classifier(input_dim=512, hidden=CLASSIFIER_HIDDEN, labels=INTENTS):
    """6 层 MLP 分类头（5 个隐藏层 + 输出层），输入是 bge 向量。"""
    import torch
    from torch import nn
    layers = []
    previous = input_dim
    for size in hidden:
        layers += [nn.Linear(previous, size), nn.GELU(), nn.Dropout(0.1)]
        previous = size
    layers.append(nn.Linear(previous, len(labels)))
    return nn.Sequential(*layers)

# 每个意图 20~30 条口语原型。原型写得越“像用户说话”，向量匹配越稳。
PROTOTYPES = {
    'overview': [
        '介绍一下这个产品', '这个产品是什么', '它是干什么用的', '这玩意儿是干嘛的',
        '这东西有什么用', '能整啥', '有啥功能', '主要特点是什么', '给我讲讲这个设备',
        '我想了解一下这款产品', '这货是干啥的', '它到底能干什么', '有什么本事',
        '简单说说这是什么', '这个设备是做什么的', '产品定位是什么', '它是一款什么产品',
        '给我科普一下', '这机器是干嘛的', '介绍一下这个牌子', '这个有什么亮点',
        '能用来做什么', '主要用途是什么', '它适合干什么', '给我唠唠这个产品',
        '给我讲讲这货', '这相机是干嘛的', '这玩意儿到底能整点啥',
    ],
    'procedure': [
        '怎么开机', '如何连接手机', '怎样设置管理员密码', '开机步骤', '怎么操作',
        '咋用', '怎么弄', '如何安装', '怎么连接app', '操作流程是什么',
        '具体步骤', '第一步做什么', '教我一下怎么用', '咋整', '怎么调',
        '怎么配对', '怎么充电', '如何拆卸', '怎么设置', '步骤是什么',
        '怎样开机', '怎么连接', '如何操作', '怎么用', '操作步骤',
    ],
    'parameter': [
        '电池能用多久', '续航多长时间', '支持多少瓦', '重量是多少', '尺寸多大',
        '能飞多高', '最大速度', '参数是什么', '规格是多少', '限制是多少',
        '最多几个人', '容量多大', '分辨率是多少', '充电多久', '工作温度范围',
        '最大承重', '多少米', '多少分钟', '功率是多少', '尺寸和重量',
        '量程是多少', '精度多少', '能存多少', '最大多少',
    ],
    'troubleshooting': [
        '连不上怎么办', '开不了机', '充不进电', '报错了', '卡住了', '没反应',
        '故障怎么排查', '连不上手机咋办', '不工作', '出问题了', '提示错误',
        '卡纸了', '连不上网', '无法开机', '黑屏了', '死机了',
        '一直连不上', '充不上电', '没声音', '画面卡顿', '怎么排查', '故障处理',
        '不充电', '连不上蓝牙', '无法连接',
    ],
    'yes_no': [
        '能不能防水', '支持不支持4K', '是否可以', '行不行', '有没有', '是不是',
        '能吗', '可以吗', '支不支持', '需不需要', '会不会', '能不能用',
        '可不可以', '是否支持', '有没有这个功能', '能不能连手机',
    ],
    'explanation': [
        '为什么', '是什么原理', '有什么区别', '什么意思', '解释一下',
        '这个功能是做什么的', '为什么会这样', '这是为什么', '原理是什么',
        '什么情况下会这样', '原因是什么', '这两个有什么区别', '怎么理解',
        '为什么会提示', '这个提示什么意思',
    ],
}

LLM_SYSTEM = (
    '你是意图分类器。把用户问题归为以下之一：\n'
    'overview（介绍/是什么/干什么用的）、procedure（怎么操作/步骤）、'
    'parameter（参数/数值/续航/尺寸）、troubleshooting（故障/连不上/报错）、'
    'yes_no（能否/是否/可不可以）、explanation（为什么/原理/区别/含义）。\n'
    '只输出一行 JSON，例如 {"intent":"overview","confidence":0.9}，不要解释。'
)


@dataclass
class IntentResult:
    intent: str = 'explanation'
    confidence: float = 0.0
    source: str = 'default'          # regex | embedding | llm | default
    scores: dict = field(default_factory=dict)

    def as_dict(self):
        return {'intent': self.intent, 'confidence': round(self.confidence, 3),
                'source': self.source, 'scores': {k: round(v, 3) for k, v in self.scores.items()}}


def _regex_intent(question):
    """高置信规则；匹配不到返回 None，交给向量/模型。"""
    from .intent import overview_question, procedural_question, task_question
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
    return None


class IntentRouter:
    def __init__(self, embed=None, embed_provider=None, llm=None,
                 threshold=0.50, margin=0.04):
        self.embed = embed                  # callable(texts, is_query) -> vectors
        self.embed_provider = embed_provider
        self.llm = llm
        self.threshold = threshold
        self.margin = margin
        self._prototype_vectors = None
        self._classifier_bundle = None
        self._lock = threading.Lock()

    # ---------- A：向量原型 ----------
    def _embed_fn(self):
        """返回 callable(texts, is_query)。provider 可能给的是 DenseRetriever 对象。"""
        if self.embed is None and self.embed_provider is not None:
            candidate = self.embed_provider()
            if candidate is not None and not callable(candidate):
                candidate = getattr(candidate, 'embed', None)
            self.embed = candidate
        return self.embed

    def _encode(self, texts, is_query):
        fn = self._embed_fn()
        if fn is None:
            return None
        return fn(texts, is_query)

    def _vectors(self):
        if self._prototype_vectors is not None:
            return self._prototype_vectors
        if self._embed_fn() is None:
            return None
        with self._lock:
            if self._prototype_vectors is not None:
                return self._prototype_vectors
            texts = [text for intent in INTENTS for text in PROTOTYPES[intent]]
            matrix = self._encode(texts, False)
            grouped = {}
            offset = 0
            for intent in INTENTS:
                count = len(PROTOTYPES[intent])
                grouped[intent] = matrix[offset:offset + count]
                offset += count
            self._prototype_vectors = grouped
            return grouped

    def _embed_classify(self, question):
        vectors = self._vectors()
        if vectors is None:
            return None
        query = self._encode([question], True)[0]
        scores = {intent: float((matrix @ query).max()) for intent, matrix in vectors.items()}
        ranked = sorted(scores.items(), key=lambda item: -item[1])
        top, second = ranked[0], ranked[1]
        if top[1] < self.threshold or top[1] - second[1] < self.margin:
            return None, scores
        return IntentResult(top[0], top[1], 'embedding', scores), scores

    # ---------- B：本地模型兜底 ----------
    def _llm_classify(self, question, cancel=None):
        if self.llm is None or not hasattr(self.llm, '_stream'):
            return None
        try:
            text = ''.join(self.llm._stream(LLM_SYSTEM, question, [], cancel, max_new_tokens=48)).strip()
        except Exception:
            return None
        match = re.search(r'"intent"\s*:\s*"(\w+)"', text)
        if match and match.group(1) in INTENTS:
            confidence = 0.6
            found = re.search(r'"confidence"\s*:\s*([0-9.]+)', text)
            if found:
                try:
                    confidence = float(found.group(1))
                except ValueError:
                    pass
            return IntentResult(match.group(1), confidence, 'llm')
        for intent in INTENTS:
            if intent in text:
                return IntentResult(intent, 0.5, 'llm')
        return None

    # ---------- C：蒸馏小分类头 ----------
    def _classifier(self):
        if self._classifier_bundle is False:
            return None
        if self._classifier_bundle is not None:
            return self._classifier_bundle
        path = CLASSIFIER_PATH
        if not path.exists():
            self._classifier_bundle = False
            return None
        try:
            self._classifier_bundle = load_classifier_weights(path)
        except Exception:
            self._classifier_bundle = False
            return None
        return self._classifier_bundle

    def _model_classify(self, question):
        bundle = self._classifier()
        if bundle is None:
            return None
        layers, labels = bundle
        try:
            vector = self._encode([question], True)
            if vector is None:
                return None
            probabilities = classifier_probabilities(vector, layers)
            confidence, index = float(probabilities.max()), int(probabilities.argmax())
        except Exception:
            return None
        if confidence < 0.45:
            return None
        return IntentResult(labels[index], confidence, 'classifier')

    # ---------- 对外 ----------
    def classify(self, question, cancel=None, record_low=True):
        rule = _regex_intent(question)
        if rule:
            return IntentResult(rule, 1.0, 'regex')
        try:
            embedded, scores = self._embed_classify(question)
        except Exception:
            embedded, scores = None, {}
        classified = self._model_classify(question)
        # 分类头只在"与原型路由一致"时用来提高置信度。单独放它先判会把
        # "Pocket 3 能整啥" 这类误判成 procedure（基准模板的过拟合），
        # 所以不一致时以原型路由为准。
        if classified is not None and embedded is not None and classified.intent == embedded.intent:
            classified.scores = scores
            self._record(question, classified, record_low)
            return classified
        if embedded is not None:
            self._record(question, embedded, record_low)
            return embedded
        if classified is not None:
            self._record(question, classified, record_low)
            return classified
        llm = self._llm_classify(question, cancel)
        if llm is not None:
            if scores:
                llm.scores = scores
            self._record(question, llm, record_low)
            return llm
        # 都不可用时退化为规则默认值，保持与原行为兼容。
        result = IntentResult('explanation', 0.3, 'default', scores)
        self._record(question, result, record_low)
        return result

    @staticmethod
    def _record(question, result, enabled):
        """低置信样本回流，供人工纠正后蒸馏（方案 C）。"""
        if not enabled or result.confidence >= 0.65:
            return
        try:
            from .intent_feedback import record
            record(question, result)
        except Exception:
            pass
