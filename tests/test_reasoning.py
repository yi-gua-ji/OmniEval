"""Tests for visual CoT reasoning."""

from __future__ import annotations

from omnieval.reasoning.cot import CoTStep, ReasoningTrace
from omnieval.vlm.clients import DummyVLMClient


class TestCoTStep:
    """Tests for CoTStep."""

    def test_default_findings(self) -> None:
        step = CoTStep(stage='scene', prompt='desc', response='output')
        assert step.findings == []


class TestReasoningTrace:
    """Tests for ReasoningTrace."""

    def test_to_dict(self) -> None:
        trace = ReasoningTrace(question='test?')
        trace.steps.append(CoTStep(stage='scene', prompt='desc', response='output'))
        d = trace.to_dict()
        assert d['question'] == 'test?'
        assert len(d['steps']) == 1
