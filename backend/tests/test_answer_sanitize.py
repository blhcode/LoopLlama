from app.services.answer_sanitize import is_verifier_metadata_leak, strip_verifier_leaks

LEAKED = """Fantasy Story: Dragons Ruling Mars': 'This is a fictional story that should be clearly separated from evidence-based sections.', 'Mars Habitability (Evidence-Based)': 'The text remains unchanged.'
**Fantasy Story: Dragons Ruling Mars**
In legend, dragons ruled the rust-red canyons of Mars as myth, not history.
**Mars Habitability (Evidence-Based)**
Mars may have supported water in the past.
Source: https://en.wikipedia.org/wiki/Mars
"""


def test_strip_verifier_dict_leak_prefix():
    cleaned = strip_verifier_leaks(LEAKED)
    assert "should be clearly separated" not in cleaned
    assert cleaned.startswith("**Fantasy Story")
    assert not is_verifier_metadata_leak(cleaned)


def test_detects_pure_metadata_blob():
    blob = "{'Fantasy': 'should be clearly separated from evidence-based sections.'}"
    assert is_verifier_metadata_leak(blob)


def test_detects_verifier_refusal_phrase():
    text = "No revised answer provided, as issues were found."
    assert is_verifier_metadata_leak(text)
