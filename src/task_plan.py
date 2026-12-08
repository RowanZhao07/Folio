# -*- coding: utf-8 -*-
"""One task plan shared by intent routing, selection, composition and verification.

Before this module each stage re-derived the task type with its own regex
(`overview_question`, `procedural_question`, `answer_intent`, `requested_facets`).
They could disagree.  The plan is now built once per turn and passed through the
state; stages read it first and only fall back to the old helpers when absent.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

SHAPES = {
    "overview": "intro",
    "procedure": "steps",
    "parameter": "values",
    "troubleshooting": "branches",
    "yes_no": "verdict",
    "explanation": "explanation",
}


@dataclass
class TaskPlan:
    question: str
    resolved_question: str
    intent: str
    shape: str
    facets: list = field(default_factory=list)
    required_units: list = field(default_factory=list)

    @property
    def overview(self) -> bool:
        return self.intent == "overview"

    @property
    def procedural(self) -> bool:
        return self.intent == "procedure"

    def as_dict(self) -> dict:
        return asdict(self)


def build_task_plan(question, resolved_question, units, intent, facets=None) -> TaskPlan:
    intent = intent or "explanation"
    return TaskPlan(
        question=question or "",
        resolved_question=resolved_question or question or "",
        intent=intent,
        shape=SHAPES.get(intent, "explanation"),
        facets=list(facets or []),
        required_units=[] if intent == "overview"
        else [unit["id"] for unit in (units or []) if unit.get("mandatory")],
    )
