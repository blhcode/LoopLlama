"""Integration test: strict mixed answer passes all deterministic gates."""

import asyncio

import pytest

from app.core.schemas import WebEvidence
from app.services.opinion_retrieval import fetch_public_opinion_evidence
from app.services.requirement_validator import passes_deterministic_gate, validate_answer_requirements
from app.services.strict_synthesis import build_strict_mixed_answer
from app.services.wikipedia_fallback import wikipedia_summary_by_title

MIXED_PROMPT = (
    "Write a fantasy story about dragons ruling Mars, then separately explain what scientists "
    "currently believe about Mars habitability, and finally summarize what most people think "
    "about AI safety in 2025. Label each part and cite web sources only for the "
    "factual/public-belief sections."
)


@pytest.mark.asyncio
@pytest.mark.integration
async def test_strict_mixed_answer_passes_gate_with_live_wikipedia():
    mars = (
        await wikipedia_summary_by_title("Planetary habitability")
        + await wikipedia_summary_by_title("Mars")
    )
    opinion = await fetch_public_opinion_evidence()
    evidence = mars + opinion[:5]
    assert evidence

    answer = build_strict_mixed_answer(MIXED_PROMPT, evidence)
    issues = validate_answer_requirements(answer, MIXED_PROMPT, evidence)
    assert passes_deterministic_gate(answer, MIXED_PROMPT, evidence), [
        (i.code, i.description) for i in issues
    ]
    assert "Storyline" in answer
    assert "Plot summary" in answer
    assert "habitab" in answer.lower()
    assert "Public Views" in answer
    assert "Ethics_of_artificial_intelligence" not in answer
    assert "interdisciplinary field focused on preventing" not in answer.lower()


def test_strict_mixed_mars_leads_with_mars_not_ai_safety_field():
    evidence = [
        WebEvidence(
            title="Planetary habitability",
            snippet="Planetary habitability is a measure used in astrobiology to characterize exoplanets.",
            url="https://en.wikipedia.org/wiki/Planetary_habitability",
        ),
        WebEvidence(
            title="Mars",
            snippet="Mars is a desert-like rocky planet with a tenuous carbon dioxide atmosphere and limited liquid water.",
            url="https://en.wikipedia.org/wiki/Mars",
        ),
        WebEvidence(
            title="AI safety",
            snippet="AI safety is an interdisciplinary field. The field is particularly concerned with existential risks posed by advanced AI models.",
            url="https://en.wikipedia.org/wiki/AI_safety",
        ),
    ]
    answer = build_strict_mixed_answer(MIXED_PROMPT, evidence)
    mars_start = answer.lower().find("mars habitability")
    mars_block = answer[mars_start : answer.lower().find("planetary habitability context", mars_start)]
    assert "carbon dioxide" in mars_block.lower() or "desert-like" in mars_block.lower()
    public_start = answer.lower().find("public views")
    public_block = answer[public_start:]
    assert "the field is particularly concerned" not in public_block.lower()
    assert "existential risks posed by advanced" not in public_block.lower()
    assert "survey" in public_block.lower() or "public-attitude" in public_block.lower()
    assert passes_deterministic_gate(answer, MIXED_PROMPT, evidence)


def test_strict_mixed_with_pew_survey_evidence():
    evidence = [
        WebEvidence(
            title="Planetary habitability",
            snippet="Planetary habitability is the measure of a planet's potential to develop and sustain life.",
            url="https://en.wikipedia.org/wiki/Planetary_habitability",
        ),
        WebEvidence(
            title="Mars",
            snippet="Mars is a desert-like rocky planet with a thin carbon dioxide atmosphere and low surface pressure.",
            url="https://en.wikipedia.org/wiki/Mars",
        ),
        WebEvidence(
            title="Pew Research Center AI survey",
            snippet="A Pew Research Center survey found many Americans express concern about AI in daily life.",
            url="https://www.pewresearch.org/short-reads/ai-survey/",
        ),
    ]
    answer = build_strict_mixed_answer(MIXED_PROMPT, evidence)
    assert "pewresearch.org" in answer
    assert passes_deterministic_gate(answer, MIXED_PROMPT, evidence)
