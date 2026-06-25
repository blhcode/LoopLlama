from app.core.schemas import WebEvidence
from app.services.answer_postprocess import ensure_urls_in_factual_sections, strip_disallowed_phrases
from app.services.evidence_utils import merge_evidence, relevant_evidence_for_message


def test_relevant_evidence_for_long_mixed_prompt():
    evidence = [
        WebEvidence(
            title="Mars habitability",
            snippet="NASA reports Mars had ancient lakes and rivers.",
            url="https://science.nasa.gov/mars/",
        )
    ]
    prompt = (
        "Write a fantasy story about dragons ruling Mars, then separately explain what scientists "
        "currently believe about Mars habitability, and summarize public beliefs about AI safety in 2025."
    )
    relevant = relevant_evidence_for_message(evidence, prompt)
    assert len(relevant) == 1
    assert "mars" in relevant[0].url.lower() or "mars" in relevant[0].title.lower()


def test_merge_evidence_deduplicates_urls():
    a = WebEvidence(title="A", snippet="s", url="https://example.com/a")
    b = WebEvidence(title="B", snippet="s", url="https://example.com/a")
    c = WebEvidence(title="C", snippet="s", url="https://example.com/c")
    merged = merge_evidence([a], [b, c])
    assert len(merged) == 2


def test_ensure_urls_appends_sources_when_missing():
    answer = "Mars may have been habitable in the past."
    evidence = [
        WebEvidence(
            title="NASA Mars",
            snippet="Mars exploration",
            url="https://science.nasa.gov/mars/",
        )
    ]
    out = ensure_urls_in_factual_sections(answer, evidence)
    assert "https://science.nasa.gov/mars/" in out


def test_strip_disallowed_phrases():
    text = "As of my knowledge cutoff in 2023, here is the answer."
    cleaned = strip_disallowed_phrases(text)
    assert "knowledge cutoff" not in cleaned.lower()
