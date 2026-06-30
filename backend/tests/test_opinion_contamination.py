from app.core.schemas import WebEvidence
from app.services.section_retrieval import is_mars_only_content, is_valid_public_opinion_evidence
from app.services.strict_synthesis import build_strict_mixed_answer


def test_public_section_never_uses_mars_wikipedia():
    evidence = [
        WebEvidence(
            title="Mars",
            snippet='Mars is the fourth planet from the Sun. It is also known as the "Red Planet".',
            url="https://en.wikipedia.org/wiki/Mars",
        ),
        WebEvidence(
            title="Artificial intelligence",
            snippet=(
                "Public concern about artificial intelligence has grown, with surveys reporting "
                "mixed views on benefits and risks of AI systems."
            ),
            url="https://en.wikipedia.org/wiki/Artificial_intelligence",
        ),
    ]
    prompt = (
        "Write a fantasy story about dragons on Mars, explain Mars habitability, "
        "and summarize public beliefs about AI safety in 2025."
    )
    answer = build_strict_mixed_answer(prompt, evidence)
    public_start = answer.lower().find("public views")
    public_block = answer[public_start:]
    if "\n\nSources:" in public_block:
        public_block = public_block.split("\n\nSources:", 1)[0]
    assert "fourth planet from the sun" not in public_block.lower()
    assert "en.wikipedia.org/wiki/Mars" not in public_block
    assert "Artificial_intelligence" in public_block or "artificial intelligence" in public_block.lower()


def test_mars_wikipedia_not_valid_public_opinion_evidence():
    mars = WebEvidence(
        title="Mars",
        snippet="Mars is the fourth planet from the Sun.",
        url="https://en.wikipedia.org/wiki/Mars",
    )
    assert is_mars_only_content(mars)
    assert not is_valid_public_opinion_evidence(mars)
