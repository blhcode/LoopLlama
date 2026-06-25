from app.core.schemas import WebEvidence
from app.services.evidence_fallback import build_evidence_fallback_answer, passes_structural_gate
from app.services.structural_audit import audit_answer


def test_build_evidence_fallback_for_mixed_prompt():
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
    prompt = (
        "Write a fantasy story about dragons ruling Mars, then separately explain Mars habitability "
        "and summarize public beliefs about AI safety in 2025."
    )
    answer = build_evidence_fallback_answer(prompt, evidence)
    assert "Fantasy Story" in answer
    assert "Mars Habitability" in answer
    assert "AI Safety" in answer
    assert "https://en.wikipedia.org/wiki/Planetary_habitability" in answer
    assert "https://en.wikipedia.org/wiki/AI_safety" in answer
    assert passes_structural_gate(answer, prompt)


def test_stale_answer_fails_structural_gate():
    prompt = "Summarize public beliefs about AI safety in 2025."
    bad = (
        "As of 2023, public perception varies. "
        "A Pew Research Center report from 2020 found mixed views."
    )
    assert not passes_structural_gate(bad, prompt)
    assert "stale_year_reference" in {i.code for i in audit_answer(bad, prompt)}
