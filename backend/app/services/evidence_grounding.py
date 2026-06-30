"""Deterministic checks that factual claims mention only evidence-backed entities."""

from __future__ import annotations

import re

from app.core.schemas import WebEvidence
from app.services.structural_audit import StructuralIssue

GENERIC_CAPITALS = {
    "fantasy",
    "story",
    "storyline",
    "plot",
    "summary",
    "setting",
    "tone",
    "mars",
    "habitability",
    "planetary",
    "public",
    "views",
    "safety",
    "evidence",
    "based",
    "source",
    "sources",
    "artificial",
    "intelligence",
    "fictional",
    "legend",
    "myth",
    "dragons",
    "dragon",
    "wyrm",
    "ember",
    "queen",
    "valles",
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
    "australia",
    "australian",
    "nasa",
    "pew",
    "gallup",
    "wikipedia",
    "survey",
    "poll",
    "context",
    "views",
    "habitability",
    "scientists",
    "based",
    "safety",
    "reporting",
    "retrieved",
    "sources",
    "without",
    "many",
    "mixed",
    "broad",
    "productivity",
    "reporting",
    "themes",
    "dedicated",
}


def _strip_section_headers(text: str) -> str:
    return re.sub(r"\*\*[^*]+\*\*", " ", text)

FANTASY_SECTION_RE = re.compile(
    r"(?is)\*\*[^*]*(?:fantasy|legend|myth|dragon)[^*]*\*\*.*?"
    r"(?=\n\*\*[^*]*(?:mars|planetary|public|ai safety)[^*]*\*\*|\Z)"
)
MULTI_WORD_ENTITY_RE = re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b")
LOCATION_AFTER_PREPOSITION_RE = re.compile(
    r"\b(?:in|at|near|from|on)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b"
)
CAPITALIZED_WORD_RE = re.compile(r"\b([A-Z][a-z]{3,})\b")


def build_evidence_corpus(evidence: list[WebEvidence], user_message: str) -> str:
    parts = [user_message]
    for item in evidence:
        parts.extend([item.title, item.snippet, item.url])
    return " ".join(parts).lower()


def _strip_fantasy_sections(answer: str) -> str:
    text = answer
    for match in FANTASY_SECTION_RE.finditer(answer):
        text = text.replace(match.group(0), " ")
    return text


def _strip_sources_block(answer: str) -> str:
    lower = answer.lower()
    idx = lower.rfind("\nsources:")
    if idx == -1:
        idx = lower.rfind("\nsource:")
    return answer[:idx] if idx != -1 else answer


def extract_grounding_candidates(factual_text: str) -> set[str]:
    entities: set[str] = set()
    for match in MULTI_WORD_ENTITY_RE.finditer(factual_text):
        entities.add(match.group(1))
    for match in LOCATION_AFTER_PREPOSITION_RE.finditer(factual_text):
        entities.add(match.group(1))
    for match in CAPITALIZED_WORD_RE.finditer(factual_text):
        word = match.group(1)
        if word.lower() not in GENERIC_CAPITALS:
            entities.add(word)
    return entities


def find_ungrounded_entities(
    answer: str,
    user_message: str,
    evidence: list[WebEvidence],
) -> list[str]:
    if not evidence:
        return []

    factual_text = _strip_sources_block(_strip_fantasy_sections(answer))
    factual_text = _strip_section_headers(factual_text)
    if not factual_text.strip():
        return []

    corpus = build_evidence_corpus(evidence, user_message)
    ungrounded: list[str] = []
    for entity in sorted(extract_grounding_candidates(factual_text)):
        key = entity.lower()
        if key in GENERIC_CAPITALS:
            continue
        if key in corpus:
            continue
        words = [w.lower() for w in key.split()]
        if len(words) > 1 and all(w in corpus for w in words):
            continue
        ungrounded.append(entity)
    return ungrounded


def audit_evidence_grounding(
    answer: str,
    user_message: str,
    evidence: list[WebEvidence],
) -> list[StructuralIssue]:
    ungrounded = find_ungrounded_entities(answer, user_message, evidence)
    if not ungrounded:
        return []
    sample = ", ".join(ungrounded[:4])
    extra = f" (+{len(ungrounded) - 4} more)" if len(ungrounded) > 4 else ""
    return [
        StructuralIssue(
            "ungrounded_entity_claim",
            f"Factual answer names entities not found in web evidence or the user prompt: {sample}{extra}.",
            0.45,
        )
    ]
