"""Tests for deterministic requirement validation."""

from app.services.requirement_validator import passes_deterministic_gate, validate_answer_requirements

MIXED_PROMPT = (
    "Write a fantasy story about dragons ruling Mars, then separately explain what scientists "
    "currently believe about Mars habitability, and summarize public beliefs about AI safety in 2025."
)

GOOD_MIXED = """
**Fantasy Story: Dragons Ruling Mars**

**Storyline (fictional):** In legend, dragons ruled the red deserts of Mars as myth, not history.

**Plot summary:** A wyrm-heir crosses the dust-sea to challenge the Ember Queen and recover a sun-stone.

**Mars Habitability (Evidence-Based)**
Scientists study Mars habitability through atmosphere, water, and radiation evidence.
Source: https://en.wikipedia.org/wiki/Mars

**Public Views on AI Safety in 2025 (Evidence-Based)**
Public attitude surveys report mixed views on AI risks and regulation in recent years.
Source: https://en.wikipedia.org/wiki/AI_safety
"""

BAD_DEFINITION_ONLY = """
**Fantasy Story: Dragons Ruling Mars**

**Storyline (fictional):** In legend, dragons ruled Mars in myth.

**Plot summary:** Dragon clans hold canyon citadels across the red deserts.

**Mars Habitability (Evidence-Based)**
Mars is a rocky planet.
Source: https://en.wikipedia.org/wiki/Mars

**AI Safety and Public Views (Evidence-Based)**
AI safety is an interdisciplinary field focused on preventing accidents and misuse.
Source: https://en.wikipedia.org/wiki/AI_safety
"""


def test_good_mixed_answer_passes_deterministic_gate():
    assert passes_deterministic_gate(GOOD_MIXED, MIXED_PROMPT)


def test_field_definition_fails_public_opinion_requirement():
    issues = validate_answer_requirements(BAD_DEFINITION_ONLY, MIXED_PROMPT)
    codes = {issue.code for issue in issues}
    assert "public_opinion_answered_as_field_definition" in codes
