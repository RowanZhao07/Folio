# -*- coding: utf-8 -*-
"""任务计划：意图 → 输出结构 → 必要证据，供选择器/生成器/验证器共用。"""
from src.task_plan import build_task_plan


def test_overview_plan_is_intro_without_required_units():
    units = [{"id": 1, "mandatory": True}, {"id": 2}]
    plan = build_task_plan("介绍一下这款产品", "介绍", units, "overview")
    assert plan.overview is True
    assert plan.shape == "intro"
    assert plan.required_units == []


def test_procedure_plan_collects_mandatory_units():
    units = [{"id": 1, "mandatory": True}, {"id": 2}, {"id": 3, "mandatory": True}]
    plan = build_task_plan("怎样连接手机", "怎样连接手机", units, "procedure")
    assert plan.procedural is True
    assert plan.shape == "steps"
    assert plan.required_units == [1, 3]


def test_unknown_intent_falls_back_to_explanation():
    plan = build_task_plan("q", "q", [], None)
    assert plan.intent == "explanation"
    assert plan.shape == "explanation"
    assert plan.required_units == []


def test_plan_roundtrips_to_state_dict():
    plan = build_task_plan("q", "r", [{"id": 1, "mandatory": True}], "parameter", ["facet-a"])
    data = plan.as_dict()
    assert data["intent"] == "parameter" and data["shape"] == "values"
    assert data["required_units"] == [1] and data["facets"] == ["facet-a"]
