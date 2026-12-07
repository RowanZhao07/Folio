# -*- coding: utf-8 -*-
"""意图反馈回收与 6 层分类头的基础测试。"""
import torch

import src.intent_feedback as feedback
from src.intent_router import IntentResult, build_classifier


def test_record_correct_and_labels(tmp_path, monkeypatch):
    path = tmp_path / "intent_feedback.jsonl"
    monkeypatch.setattr(feedback, "FEEDBACK", path)

    result = IntentResult("overview", 0.52, "embedding", {"overview": 0.52, "procedure": 0.4})
    feedback.record("这玩意儿是干嘛用的", result)
    rows = feedback.load()
    assert len(rows) == 1
    assert rows[0]["predicted"] == "overview" and rows[0]["source"] == "embedding"
    assert rows[0]["corrected"] is None

    feedback.correct(0, "overview", "口语概述")
    assert feedback.load()[0]["corrected"] == "overview"
    assert len(feedback.labelled()) == 1
    assert feedback.summary()["pending"] == 0


def test_classifier_has_six_linear_layers():
    model = build_classifier(512)
    assert sum(isinstance(layer, torch.nn.Linear) for layer in model.modules()) == 6
    with torch.inference_mode():
        output = model(torch.zeros(2, 512))
    assert output.shape == (2, 6)


def test_classifier_checkpoint_roundtrip(tmp_path, monkeypatch):
    import src.intent_router as router_module

    model = build_classifier(16)
    path = tmp_path / "intent-classifier.pt"
    torch.save({"state_dict": model.state_dict(), "labels": list(router_module.INTENTS),
                "input_dim": 16, "hidden": list((256, 128, 64, 32, 16))}, path)
    monkeypatch.setattr(router_module, "CLASSIFIER_PATH", path)

    class FixedEmbed:
        def __call__(self, texts, is_query=False):
            return torch.zeros(len(texts), 16).numpy()

    router = router_module.IntentRouter(embed=FixedEmbed(), llm=None)
    result = router.classify("这玩意儿是干嘛用的", record_low=False)
    assert result.source in {"classifier", "default"}
