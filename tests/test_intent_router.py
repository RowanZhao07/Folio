# -*- coding: utf-8 -*-
"""意图路由：正则快路径、向量原型、LLM 兜底。"""
import pytest

from src.intent_router import IntentRouter


class FakeLLM:
    supports_general_chat = False

    def __init__(self, text):
        self.text = text
        self.calls = 0

    def _stream(self, system, user, history, cancel=None, max_new_tokens=None, **kwargs):
        self.calls += 1
        yield self.text


def test_regex_fast_path_is_high_confidence():
    router = IntentRouter(llm=None)
    assert router.classify('怎么开机').intent == 'procedure'
    assert router.classify('介绍一下这个产品').intent == 'overview'
    assert router.classify('电池能用多久').intent == 'parameter'
    assert router.classify('连不上怎么办').intent == 'troubleshooting'
    result = router.classify('怎么开机')
    assert result.source == 'regex' and result.confidence == 1.0


def test_shipped_numpy_head_matches_checkpoint():
    import hashlib
    import numpy as np
    from src.intent_router import CLASSIFIER_PATH, INTENTS, classifier_probabilities, load_classifier_weights
    with np.load(CLASSIFIER_PATH.with_suffix('.npz'), allow_pickle=False) as export:
        assert export['checkpoint_sha256'].item() == hashlib.sha256(CLASSIFIER_PATH.read_bytes()).hexdigest()
    layers, labels = load_classifier_weights(CLASSIFIER_PATH)
    assert labels == INTENTS and len(layers) == 6
    vector = np.random.default_rng(42).normal(size=512).astype(np.float32)
    probs = classifier_probabilities(vector / np.linalg.norm(vector), layers)
    assert probs.shape == (len(labels),) and np.isclose(probs.sum(), 1)


def test_unreadable_classifier_falls_back_on_first_query(monkeypatch):
    from src import intent_router
    def broken(path):
        raise ValueError('bad checkpoint')
    monkeypatch.setattr(intent_router, 'load_classifier_weights', broken)
    router = IntentRouter(llm=None)
    assert router._model_classify('这个怎么用') is None


def test_low_confidence_falls_back_to_llm():
    llm = FakeLLM('{"intent":"overview","confidence":0.9}')
    router = IntentRouter(embed=None, llm=llm)
    result = router.classify('这玩意儿到底能整点啥')   # 正则不匹配
    assert result.intent == 'overview'
    assert result.source == 'llm'
    assert llm.calls == 1


def test_invalid_llm_output_degrades_gracefully():
    router = IntentRouter(embed=None, llm=FakeLLM('我不明白'))
    result = router.classify('这玩意儿到底能整点啥')
    assert result.intent == 'explanation'
    assert result.source == 'default'


def test_real_dense_model_handles_colloquial_overview():
    """用真实的 bge-small-zh 验证口语概述问法；模型不可用时跳过。"""
    try:
        from src.dense import DenseRetriever
        dense = DenseRetriever('BAAI/bge-small-zh-v1.5', store='numpy')
        router = IntentRouter(embed=dense.embed, llm=None)
        examples = ['这玩意儿是干嘛用的', 'Pocket 3 能整啥', '给我唠唠这相机']
        results = [router.classify(text) for text in examples]
    except Exception as exc:  # 本地模型不可用时跳过，不阻塞单测
        pytest.skip(f'本地 dense 不可用: {exc}')
    assert all(result.intent == 'overview' for result in results), [r.as_dict() for r in results]
