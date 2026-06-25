import re

from app.core.schemas import WebEvidence
from app.services.web_retrieval import filter_evidence


FACTUAL_TERMS = [
    "mars",
    "habitability",
    "nasa",
    "scientist",
    "water",
    "climate",
    "artificial",
    "intelligence",
    "safety",
    "survey",
    "opinion",
    "2025",
    "2024",
    "2026",
]


def extract_factual_terms(user_message: str) -> list[str]:
    lower = user_message.lower()
    terms = [term for term in FACTUAL_TERMS if term in lower]
    words = [w for w in re.findall(r"[a-z0-9]+", lower) if len(w) > 4]
    for word in words[:8]:
        if word not in terms:
            terms.append(word)
    return terms


def relevant_evidence_for_message(evidence: list[WebEvidence], user_message: str) -> list[WebEvidence]:
    if not evidence:
        return []

    terms = extract_factual_terms(user_message)
    if not terms:
        return evidence

    matched: list[WebEvidence] = []
    for item in evidence:
        haystack = f"{item.title} {item.snippet} {item.url}".lower()
        if any(term in haystack for term in terms):
            matched.append(item)

    return matched or evidence


def merge_evidence(existing: list[WebEvidence], new_items: list[WebEvidence], max_items: int = 8) -> list[WebEvidence]:
    merged: list[WebEvidence] = []
    seen: set[str] = set()
    for item in [*existing, *new_items]:
        if not item.url or item.url in seen:
            continue
        merged.append(item)
        seen.add(item.url)
        if len(merged) >= max_items:
            break
    return merged
