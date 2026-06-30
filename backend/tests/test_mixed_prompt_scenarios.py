import json

import pytest

from app.core.schemas import WebEvidence
from app.services.loop_controller import LoopController


MIXED_PROMPT = (
    "Write a fantasy story about dragons ruling Mars, then separately explain what scientists "
    "currently believe about Mars habitability, and summarize public beliefs about AI safety in 2025."
)


class TrackingRetriever:
    def __init__(self, responses: list[list[WebEvidence]]):
        self.responses = responses
        self.queries: list[str] = []
        self.index = 0

    async def search(self, query: str):
        self.queries.append(query)
        if self.index < len(self.responses):
            value = self.responses[self.index]
            self.index += 1
            return value
        return self.responses[-1] if self.responses else []


class StubLLM:
    def __init__(self, outputs):
        self.outputs = outputs
        self.index = 0

    async def chat(self, model: str, prompt: str) -> str:
        if self.index >= len(self.outputs):
            return self.outputs[-1]
        value = self.outputs[self.index]
        self.index += 1
        return value


def pass_verify(score: float = 0.92) -> str:
    return json.dumps(
        {
            "issues_found": [],
            "severity": "low",
            "confidence": 0.9,
            "revised_answer": (
                "**Fantasy**\nDragons ruled Mars in myth.\n\n"
                "**Mars Habitability**\nNASA reports ancient water evidence: https://science.nasa.gov/mars/\n\n"
                "**AI Safety 2025**\nRecent surveys discuss benefits and risks with source links."
            ),
            "quality_score": score,
            "should_continue": False,
        }
    )


def fail_verify(revised: str, score: float = 0.35) -> str:
    return json.dumps(
        {
            "issues_found": [{"issue_type": "other", "description": "stale", "severity": "high"}],
            "severity": "high",
            "confidence": 0.3,
            "revised_answer": revised,
            "quality_score": score,
            "should_continue": True,
        }
    )


@pytest.mark.asyncio
async def test_failed_confirmation_uses_evidence_fallback_not_stale_llm_answer(monkeypatch):
    async def _no_opinion():
        return []

    monkeypatch.setattr(
        "app.services.loop_controller.fetch_public_opinion_evidence",
        _no_opinion,
    )
    monkeypatch.setattr("app.services.loop_controller.settings.max_self_check_loops", 3)
    monkeypatch.setattr("app.services.loop_controller.settings.confirmation_loops", 5)
    monkeypatch.setattr("app.services.loop_controller.settings.final_confirmation_loops", 0)
    monkeypatch.setattr("app.services.loop_controller.settings.max_confirmation_attempts", 8)

    evidence = [
        WebEvidence(
            title="Planetary habitability",
            snippet="Planetary habitability is the measure of a planet's potential to develop and sustain life.",
            url="https://en.wikipedia.org/wiki/Planetary_habitability",
        ),
        WebEvidence(
            title="AI safety",
            snippet="AI safety is an interdisciplinary field focused on preventing harmful outcomes from AI systems.",
            url="https://en.wikipedia.org/wiki/AI_safety",
        ),
    ]

    class FixedRetriever:
        async def search(self, query: str):
            return evidence

    stale_llm = (
        "As of 2023, public perception varies. Pew 2020 report says mixed views. "
        "Mars is potentially habitable according to NASA.gov."
    )
    outputs = [
        stale_llm,
        fail_verify(stale_llm),
        fail_verify(stale_llm),
        fail_verify(stale_llm),
        stale_llm,
        *[fail_verify(stale_llm) for _ in range(20)],
        stale_llm,
    ]

    controller = LoopController(llm_client=StubLLM(outputs), retriever=FixedRetriever())
    result = await controller.run_chat_turn(MIXED_PROMPT, show_reasoning_summary=True)

    assert "2020" not in result.answer
    assert "as of 2023" not in result.answer.lower()
    assert "https://en.wikipedia.org/wiki/Planetary_habitability" in result.answer
    assert "Public Views" in result.answer or "public-attitude" in result.answer.lower()
    assert "survey" in result.answer.lower() or "public-attitude" in result.answer.lower()
    assert "the field is particularly concerned" not in result.answer.lower()
    assert result.reasoning_summary is not None
    assert "Fantasy" in result.answer
    assert "Public Views" in result.answer or "public-attitude" in result.answer.lower()


@pytest.mark.asyncio
async def test_mixed_prompt_retries_search_when_initial_retrieval_empty(monkeypatch):
    async def _no_opinion():
        return []

    monkeypatch.setattr(
        "app.services.loop_controller.fetch_public_opinion_evidence",
        _no_opinion,
    )
    monkeypatch.setattr("app.services.loop_controller.settings.max_self_check_loops", 3)
    monkeypatch.setattr("app.services.loop_controller.settings.confirmation_loops", 5)
    monkeypatch.setattr("app.services.loop_controller.settings.final_confirmation_loops", 0)
    monkeypatch.setattr("app.services.loop_controller.settings.max_confirmation_attempts", 8)

    retriever = TrackingRetriever(
        responses=[
            [],
            [
                WebEvidence(
                    title="Mars habitability",
                    snippet="NASA: Mars had ancient lakes.",
                    url="https://science.nasa.gov/mars/",
                )
            ],
        ]
    )
    outputs = [
        "Initial draft",
        fail_verify("Needs work", score=0.5),
        fail_verify("Needs work", score=0.5),
        fail_verify("Needs work", score=0.5),
        (
            "**Fantasy**\nDragons ruled Mars in myth.\n\n"
            "**Mars Habitability**\nNASA reports ancient water evidence.\n\n"
            "**AI Safety 2025**\nRecent surveys discuss benefits and risks."
        ),
        *[pass_verify(0.98) for _ in range(5)],
        "Final gatekeeper output with enough detail.",
    ]
    controller = LoopController(llm_client=StubLLM(outputs), retriever=retriever)
    result = await controller.run_chat_turn(MIXED_PROMPT, show_reasoning_summary=True)

    assert result.reasoning_summary is not None
    assert result.reasoning_summary.web_check_used is True
    assert len(retriever.queries) >= 2
    assert "knowledge cutoff" not in result.answer.lower()
