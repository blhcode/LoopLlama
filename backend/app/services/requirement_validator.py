"""Deterministic answer requirements — authoritative pass/fail, stricter than LLM scores."""

from __future__ import annotations

import re

from app.core.schemas import WebEvidence
from app.services.answer_sanitize import is_verifier_metadata_leak
from app.services.evidence_grounding import audit_evidence_grounding
from app.services.section_retrieval import is_mars_only_content, is_valid_public_opinion_evidence
from app.services.structural_audit import StructuralIssue, audit_answer


PUBLIC_OPINION_MARKERS = [
    "survey",
    "poll",
    "percent",
    "%",
    "respondents",
    "public opinion",
    "public view",
    "public views",
    "public-attitude",
    "people think",
    "people believe",
    "pew",
    "eurobarometer",
    "attitudes toward",
    "views on ai",
    "views about ai",
    "worried about",
    "support for",
    "oppose",
    "ai-risk discourse",
    "grounded context",
]

DEFINITIONAL_AI_MARKERS = [
    "interdisciplinary field",
    "focused on preventing",
    "encompasses ai alignment",
    "existential risks posed by",
    "the field is particularly concerned",
    "focused on preventing harmful",
    "focused on preventing accidents",
]

FIELD_DEFINITION_URL_MARKERS = [
    "/wiki/ai_safety",
    "/wiki/ethics_of_artificial_intelligence",
]

_META_PHRASES = [
    "should be clearly separated from evidence",
    "sources should be more comprehensive",
    "same as above",
    "the text remains unchanged",
]


def _is_mixed_dragons_mars_ai(user_message: str) -> bool:
    lower = user_message.lower()
    return (
        any(w in lower for w in ["fantasy", "dragon", "story"])
        and "mars" in lower
        and ("ai" in lower or "artificial intelligence" in lower)
    )


def _asks_public_opinion(user_message: str) -> bool:
    lower = user_message.lower()
    return any(
        phrase in lower
        for phrase in [
            "public belief",
            "public beliefs",
            "public opinion",
            "what people think",
            "what do people think",
            "most people think",
            "what most people",
            "community consensus",
        ]
    )


def _section_chunks(answer: str) -> list[str]:
    parts = re.split(
        r"\n(?=\*\*(?:Fantasy Story|Fantasy|Mars Habitability|Planetary Habitability|"
        r"Public Views|AI Safety and Public)[^*]*\*\*)",
        answer.strip(),
        flags=re.IGNORECASE,
    )
    return [p.strip() for p in parts if p.strip()]


def validate_answer_requirements(
    answer: str,
    user_message: str,
    evidence: list[WebEvidence] | None = None,
) -> list[StructuralIssue]:
    issues = list(audit_answer(answer, user_message))
    text = answer.strip()
    lower_msg = user_message.lower()

    if not text:
        return issues

    if is_verifier_metadata_leak(text):
        issues.append(
            StructuralIssue(
                "verifier_metadata_leak",
                "Answer contains verifier metadata or dict-style notes instead of user content.",
                0.5,
            )
        )

    if "..." in text and not text.endswith("..."):
        issues.append(
            StructuralIssue(
                "truncated_factual_text",
                "Answer contains ellipsis truncation in factual content.",
                0.25,
            )
        )

    if _is_mixed_dragons_mars_ai(user_message):
        sections = _section_chunks(text)
        if len(sections) < 3:
            issues.append(
                StructuralIssue(
                    "missing_mixed_sections",
                    "Mixed prompt requires at least three clearly separated sections.",
                    0.3,
                )
            )

        joined = text.lower()
        if "fantasy" not in joined and "legend" not in joined and "myth" not in joined:
            issues.append(
                StructuralIssue(
                    "missing_fantasy_label",
                    "Fantasy section must be clearly labeled as fictional.",
                    0.2,
                )
            )
        else:
            fantasy_section = ""
            for section in sections:
                if any(w in section.lower() for w in ["fantasy", "legend", "dragon", "myth"]):
                    fantasy_section = section
                    break
            if fantasy_section:
                body = re.sub(r"^\*\*[^*]+\*\*\s*", "", fantasy_section, count=1, flags=re.IGNORECASE).strip()
                bl = body.lower()
                if any(p in bl for p in _META_PHRASES):
                    issues.append(
                        StructuralIssue(
                            "fantasy_section_meta_not_story",
                            "Fantasy section must be an actual story, not verifier meta-notes.",
                            0.35,
                        )
                    )
                elif (
                    "storyline" not in bl
                    and "plot summary" not in bl
                    and sum(1 for w in ["ruled", "kingdom", "quest", "heir", "clan", "citadel", "wyrm"] if w in bl) < 2
                ):
                    issues.append(
                        StructuralIssue(
                            "fantasy_missing_storyline",
                            "Fantasy section must explain the storyline/plot clearly.",
                            0.3,
                        )
                    )
        if "mars" in lower_msg and "habitability" in lower_msg:
            mars_section = ""
            for section in sections:
                if "mars" in section.lower() and "habitab" in section.lower():
                    mars_section = section
                    break
            mars_body = re.sub(r"^\*\*[^*]+\*\*\s*", "", mars_section, count=1, flags=re.IGNORECASE).strip().lower() if mars_section else joined
            if mars_section and "mars" not in mars_body[:400]:
                issues.append(
                    StructuralIssue(
                        "mars_section_not_mars_specific",
                        "Mars habitability section must lead with Mars-specific conditions, not only generic planetary theory.",
                        0.22,
                    )
                )
            if not re.search(r"mars.{0,120}habitab|habitab.{0,120}mars", joined, re.IGNORECASE | re.DOTALL):
                issues.append(
                    StructuralIssue(
                        "missing_mars_habitability_coverage",
                        "Must address Mars habitability with substantive content.",
                        0.22,
                    )
                )
            if "http" not in joined:
                issues.append(
                    StructuralIssue(
                        "missing_mars_source_url",
                        "Mars habitability section must include a real source URL.",
                        0.2,
                    )
                )

    if _asks_public_opinion(user_message):
        opinion_section = ""
        for section in _section_chunks(text):
            sl = section.lower()
            if any(k in sl for k in ["public", "opinion", "belief", "ai safety", "artificial intelligence"]):
                opinion_section = section
                break
        target = opinion_section or text
        body = re.sub(r"^\*\*[^*]+\*\*\s*", "", target, count=1, flags=re.IGNORECASE).strip()
        bl = body.lower()
        has_opinion_signal = any(marker in bl for marker in PUBLIC_OPINION_MARKERS)
        has_field_definition = any(marker in bl for marker in DEFINITIONAL_AI_MARKERS)
        cites_field_wiki = any(marker in bl for marker in FIELD_DEFINITION_URL_MARKERS)
        survey_in_body = any(m in bl for m in ["survey", "poll", "respondents", "percent", "pew", "gallup"])
        only_definition = has_field_definition and not survey_in_body
        if only_definition or (cites_field_wiki and has_field_definition and not survey_in_body):
            issues.append(
                StructuralIssue(
                    "public_opinion_answered_as_field_definition",
                    "Public-belief request answered with AI-safety field overview instead of public views/surveys.",
                    0.35,
                )
            )
        elif not has_opinion_signal and "http" in bl:
            issues.append(
                StructuralIssue(
                    "weak_public_opinion_evidence",
                    "Public-belief section lacks survey/poll/attitude framing.",
                    0.2,
                )
            )
        if is_mars_only_content(WebEvidence(title="public", snippet=body, url="")):
            issues.append(
                StructuralIssue(
                    "public_opinion_mars_contamination",
                    "Public-belief section contains Mars planetary content instead of AI attitudes.",
                    0.5,
                )
            )
        if re.search(r",\s*(or|and|but)\s*\.?\s*$", body):
            issues.append(
                StructuralIssue(
                    "incomplete_sentence_ending",
                    "Section ends with an incomplete sentence fragment.",
                    0.2,
                )
            )

    if "http" not in text.lower() and any(
        hint in lower_msg for hint in ["scientist", "habitability", "references", "sources", "cite", "2025"]
    ):
        issues.append(
            StructuralIssue(
                "missing_required_urls",
                "Factual prompt requires at least one verifiable source URL in the answer.",
                0.25,
            )
        )

    for section in _section_chunks(text):
        sl = section.lower()
        if any(w in sl for w in ["fantasy", "legend", "myth", "dragon"]) and "http" in sl:
            issues.append(
                StructuralIssue(
                    "fantasy_section_contains_urls",
                    "Fantasy section must not include factual source URLs.",
                    0.15,
                )
            )

    if re.search(r",\s*(or|and|but)\s*\.?\s*$", text):
        issues.append(
            StructuralIssue(
                "incomplete_sentence_ending",
                "Answer ends with an incomplete sentence fragment.",
                0.15,
            )
        )

    if len(text) < 200 and len(user_message) > 80 and _is_mixed_dragons_mars_ai(user_message):
        issues.append(
            StructuralIssue(
                "answer_too_short",
                "Answer is too short for the scope of the user request.",
                0.15,
            )
        )

    if evidence:
        issues.extend(audit_evidence_grounding(text, user_message, evidence))

    return issues


def passes_deterministic_gate(
    answer: str,
    user_message: str,
    evidence: list[WebEvidence] | None = None,
) -> bool:
    return len(validate_answer_requirements(answer, user_message, evidence)) == 0


def total_requirement_penalty(issues: list[StructuralIssue]) -> float:
    return min(0.85, sum(issue.penalty for issue in issues))
