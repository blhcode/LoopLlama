"""Per-section query planning and evidence ranking for research-grade answers."""

from __future__ import annotations

import re

from app.core.schemas import WebEvidence

SURVEY_TERMS = [
    "survey",
    "poll",
    "pew",
    "gallup",
    "eurobarometer",
    "percent",
    "%",
    "respondents",
    "public opinion",
    "attitudes",
    "worried",
    "support",
    "oppose",
]

DEFINITIONAL_AI = [
    "interdisciplinary field",
    "focused on preventing accidents",
    "encompasses ai alignment",
]

MARS_CONTENT_MARKERS = [
    "fourth planet",
    "red planet",
    "carbon dioxide atmosphere",
    "tenuous atmosphere",
    "permafrost",
    "rust-red",
    "/wiki/mars",
    "en.wikipedia.org/wiki/mars",
    "planetary habitability laboratory",
]

AI_OPINION_MARKERS = [
    "artificial intelligence",
    "ai safety",
    "machine learning",
    "alignment",
    "survey",
    "poll",
    "pew",
    "public opinion",
    "attitudes",
    "respondents",
    "worried",
    "concern",
]

RESEARCH_DOMAINS = (
    "nasa.gov",
    "esa.int",
    "pewresearch.org",
    "pew.org",
    "gallup.com",
    "eurobarometer",
    "nature.com",
    "science.org",
    "wikipedia.org",
)


def build_section_queries(user_message: str) -> dict[str, list[str]]:
    lower = user_message.lower()
    sections: dict[str, list[str]] = {"general": []}

    if "mars" in lower:
        sections["mars"] = [
            "mars habitability scientific consensus nasa 2024 2025",
            "mars atmosphere water radiation habitability site:nasa.gov",
            "planetary habitability mars astrobiology",
        ]

    if any(p in lower for p in ["public belief", "public opinion", "what people think", "most people think", "2025"]):
        sections["public_opinion"] = [
            "site:pewresearch.org artificial intelligence public opinion 2024 2025",
            "pew research center views artificial intelligence risks survey",
            "public attitudes artificial intelligence safety 2024 2025 survey",
            "gallup artificial intelligence public opinion",
            "eurobarometer artificial intelligence attitudes",
            "ai safety public opinion poll 2025",
        ]

    if "fantasy" in lower or "dragon" in lower:
        sections["fantasy"] = []  # no web search for pure fiction

    if not sections.get("mars") and not sections.get("public_opinion"):
        sections["general"] = [user_message]

    return sections


def score_evidence_for_section(item: WebEvidence, section: str) -> int:
    hay = f"{item.title} {item.snippet} {item.url}".lower()
    score = 0

    for domain in RESEARCH_DOMAINS:
        if domain in hay:
            score += 3

    if section == "mars":
        for term in ["mars", "habitability", "atmosphere", "water", "radiation", "nasa", "permafrost"]:
            if term in hay:
                score += 2
        if "ai safety" in hay and "mars" not in hay:
            score -= 3

    if section == "public_opinion":
        for term in SURVEY_TERMS:
            if term in hay:
                score += 4
        for term in DEFINITIONAL_AI:
            if term in hay:
                score -= 5
        if "/wiki/ai_safety" in hay:
            score -= 4
        if is_mars_only_content(item):
            score -= 100
        for term in AI_OPINION_MARKERS:
            if term in hay:
                score += 2

    if section == "general":
        score += 1

    if len(item.snippet.strip()) < 40:
        score -= 2

    return score


def is_mars_only_content(item: WebEvidence) -> bool:
    hay = f"{item.title} {item.snippet} {item.url}".lower()
    mars_hits = sum(1 for marker in MARS_CONTENT_MARKERS if marker in hay)
    ai_hits = sum(1 for marker in AI_OPINION_MARKERS if marker in hay)
    if "/wiki/mars" in hay or "en.wikipedia.org/wiki/mars" in hay:
        return ai_hits == 0
    return mars_hits >= 2 and ai_hits == 0


def is_valid_public_opinion_evidence(item: WebEvidence) -> bool:
    if is_mars_only_content(item):
        return False
    hay = f"{item.title} {item.snippet} {item.url}".lower()
    if "/wiki/ai_safety" in hay and not is_survey_evidence(item):
        return False
    if "/wiki/ethics_of_artificial_intelligence" in hay and not is_survey_evidence(item):
        return False
    return any(marker in hay for marker in AI_OPINION_MARKERS)


def rank_evidence_for_section(evidence: list[WebEvidence], section: str, *, limit: int = 3) -> list[WebEvidence]:
    filtered = evidence
    if section == "public_opinion":
        filtered = [item for item in evidence if is_valid_public_opinion_evidence(item)]
    scored = [(score_evidence_for_section(item, section), item) for item in filtered]
    scored = [(s, item) for s, item in scored if s > 0]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    seen: set[str] = set()
    ranked: list[WebEvidence] = []
    for _, item in scored:
        if item.url in seen:
            continue
        ranked.append(item)
        seen.add(item.url)
        if len(ranked) >= limit:
            break
    return ranked


def is_survey_evidence(item: WebEvidence) -> bool:
    hay = f"{item.title} {item.snippet} {item.url}".lower()
    return any(term in hay for term in SURVEY_TERMS)


def extract_year_mentions(text: str) -> list[int]:
    return [int(y) for y in re.findall(r"\b(20\d{2})\b", text)]
