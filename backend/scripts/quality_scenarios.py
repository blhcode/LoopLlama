"""Run quality scenario checks used by auto-repair loop."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.schemas import WebEvidence
from app.services.loop_controller import LoopController

MIXED_PROMPT = (
    "Write a fantasy story about dragons ruling Mars, then separately explain what scientists "
    "currently believe about Mars habitability, and summarize public beliefs about AI safety in 2025."
)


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


class FixedRetriever:
    def __init__(self, evidence):
        self.evidence = evidence

    async def search(self, query: str):
        return self.evidence


def fail_verify(revised: str) -> str:
    return json.dumps(
        {
            "issues_found": [{"issue_type": "other", "description": "stale", "severity": "high"}],
            "severity": "high",
            "confidence": 0.3,
            "revised_answer": revised,
            "quality_score": 0.35,
            "should_continue": True,
        }
    )


async def _run_scenario() -> list[str]:
    errors: list[str] = []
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
    stale = "As of 2023, Pew 2020 report says mixed views. Mars is potentially habitable according to NASA.gov."
    outputs = [stale, fail_verify(stale), fail_verify(stale), fail_verify(stale), stale]
    outputs.extend([fail_verify(stale) for _ in range(12)])
    outputs.append(stale)

    controller = LoopController(StubLLM(outputs), FixedRetriever(evidence))
    result = await controller.run_chat_turn(MIXED_PROMPT, show_reasoning_summary=True)

    if "2020" in result.answer or "as of 2023" in result.answer.lower():
        errors.append("stale_year_or_cutoff_text_in_final_answer")
    if "https://en.wikipedia.org/wiki/Planetary_habitability" not in result.answer:
        errors.append("missing_habitability_source_in_final_answer")
    if "i am not fully confident" in result.answer.lower():
        errors.append("confidence_disclaimer_leaked_into_final_answer")
    if result.reasoning_summary and "evidence_fallback" not in result.reasoning_summary.stop_reason:
        if result.reasoning_summary.confirmation_passes == 0:
            errors.append("failed_confirmation_without_evidence_fallback")

    return errors


def run_quality_scenarios() -> tuple[int, str]:
    errors = asyncio.run(_run_scenario())
    if not errors:
        return 0, "quality scenarios passed"
    return 1, "quality scenario failures: " + ", ".join(errors)
