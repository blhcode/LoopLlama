from app.core.schemas import WebEvidence
from app.services.section_retrieval import is_survey_evidence, rank_evidence_for_section, score_evidence_for_section
from app.services.strict_synthesis import build_strict_mixed_answer


def test_survey_evidence_scores_higher_than_ai_safety_wiki():
    survey = WebEvidence(
        title="Pew survey on AI attitudes",
        snippet="A 2024 Pew Research Center survey found 52% of respondents worry about AI in daily life.",
        url="https://www.pewresearch.org/example",
    )
    definition = WebEvidence(
        title="AI safety",
        snippet="AI safety is an interdisciplinary field focused on preventing accidents and misuse.",
        url="https://en.wikipedia.org/wiki/AI_safety",
    )
    assert score_evidence_for_section(survey, "public_opinion") > score_evidence_for_section(
        definition, "public_opinion"
    )
    assert is_survey_evidence(survey)


def test_strict_synthesis_includes_storyline_and_plot():
    evidence = [
        WebEvidence(
            title="Mars",
            snippet="Mars is a desert-like rocky planet with a thin carbon dioxide atmosphere.",
            url="https://en.wikipedia.org/wiki/Mars",
        ),
        WebEvidence(
            title="Pew AI attitudes",
            snippet="Survey respondents report mixed views on AI risks and benefits in 2024.",
            url="https://www.pewresearch.org/ai-attitudes",
        ),
    ]
    prompt = (
        "Write a fantasy story about dragons ruling Mars, then explain Mars habitability "
        "and summarize public beliefs about AI safety in 2025."
    )
    answer = build_strict_mixed_answer(prompt, evidence)
    assert "Storyline" in answer
    assert "Plot summary" in answer
    assert "pewresearch.org" in answer
    assert "interdisciplinary field focused on preventing" not in answer
