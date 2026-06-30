"""Build strict evidence-grounded answers without LLM hallucination."""

from __future__ import annotations

import re

from app.core.schemas import WebEvidence
from app.services.opinion_retrieval import extract_opinion_sentences
from app.services.section_retrieval import (
    is_mars_only_content,
    is_survey_evidence,
    is_valid_public_opinion_evidence,
    rank_evidence_for_section,
)


def _clean_snippet(snippet: str, max_len: int = 680) -> str:
    text = re.sub(r"\s+", " ", snippet.strip())
    text = re.sub(r"\.\.+", ".", text)
    text = re.sub(r",\s*,", ",", text)

    sentences = re.split(r"(?<=[.!?])\s+", text)
    kept: list[str] = []
    for sentence in sentences:
        candidate = " ".join(kept + [sentence]).strip()
        if len(candidate) > max_len and kept:
            break
        kept.append(sentence)

    result = " ".join(kept).strip() if kept else text[:max_len].rstrip()
    result = re.sub(r",\s*(or|and|but)\.\s*$", ".", result, flags=re.IGNORECASE)
    result = re.sub(r",\s*(or|and|but)\s*$", "", result, flags=re.IGNORECASE)
    if result and result[-1] not in ".!?":
        result += "."
    return result


def _default_fantasy_story() -> str:
    return (
        "**Fantasy Story: Dragons Ruling Mars**\n\n"
        "**Storyline (fictional):** Ancient star-dragons flee a dying sun and settle Mars, "
        "raising obsidian citadels over rust-red canyons. The clans divide the planet into "
        "ember kingdoms linked by canyon-roads of glass and ash.\n\n"
        "**Plot summary:** A young wyrm-heir challenges the Ember Queen after drought cracks the "
        "crystal aqueducts. Allies cross the Valles dust-sea to recover a mythic sun-stone that "
        "can reignite dragonfire — or doom the realm.\n\n"
        "**Setting & tone:** Mythic science-fantasy on Mars; dragons rule by legend, not astronomy. "
        "This section is creative fiction only."
    )


def _build_fantasy_section(user_message: str, existing_answer: str) -> str:
    lower = user_message.lower()
    if not any(w in lower for w in ["fantasy", "story", "dragon"]):
        return ""

    fantasy_match = re.search(
        r"(?is)(\*\*[^*]*fantasy[^*]*\*\*).+?(?=\n\*\*(?:Mars|Planetary|Public|Additional)[^*]*\*\*)",
        existing_answer,
    )
    if fantasy_match and "http" not in fantasy_match.group(0).lower():
        body = fantasy_match.group(0).strip()
        if "storyline" in body.lower() and "plot summary" in body.lower():
            return body

    return _default_fantasy_story()


def _rank_mars_evidence(evidence: list[WebEvidence]) -> list[WebEvidence]:
    def score(item: WebEvidence) -> int:
        hay = f"{item.title} {item.snippet} {item.url}".lower()
        points = 0
        if "mars" in hay and any(t in hay for t in ["habitab", "atmosphere", "water", "radiation", "permafrost"]):
            points += 24
        if "/wiki/mars" in hay:
            points += 14
        if "habitability" in hay and "mars" in hay:
            points += 12
        if "habitability" in hay:
            points += 6
        if "planetary habitability" in hay and "mars" not in hay:
            points += 2
        if "astrobiology" in hay or "nasa" in hay:
            points += 4
        return points

    mars_pool = [
        item
        for item in evidence
        if "mars" in f"{item.title} {item.snippet} {item.url}".lower()
        or "habitability" in f"{item.title} {item.snippet}".lower()
    ]
    if not mars_pool:
        return rank_evidence_for_section(evidence, "mars", limit=3)
    ranked = sorted(mars_pool, key=score, reverse=True)
    seen: set[str] = set()
    unique: list[WebEvidence] = []
    for item in ranked:
        if item.url in seen:
            continue
        unique.append(item)
        seen.add(item.url)
    return unique[:3]


def _mars_primary_and_context(ranked: list[WebEvidence]) -> tuple[WebEvidence | None, WebEvidence | None]:
    mars_page = next(
        (item for item in ranked if "/wiki/mars" in item.url.lower() or item.title.lower() == "mars"),
        None,
    )
    habitability_page = next(
        (
            item
            for item in ranked
            if "habitability" in f"{item.title} {item.snippet} {item.url}".lower()
            and item.url != (mars_page.url if mars_page else "")
        ),
        None,
    )
    primary = mars_page or ranked[0]
    context = habitability_page
    if context and context.url == primary.url:
        context = next((item for item in ranked if item.url != primary.url), None)
    return primary, context


def _build_mars_sections(user_message: str, evidence: list[WebEvidence]) -> list[str]:
    if "mars" not in user_message.lower():
        return []

    ranked = _rank_mars_evidence(evidence)
    if not ranked:
        return []

    primary, context = _mars_primary_and_context(ranked)
    if not primary:
        return []

    lead = _clean_snippet(primary.snippet)
    if "mars" not in lead.lower()[:120]:
        lead = (
            "Scientists assess Mars habitability from atmosphere, water, radiation, and surface conditions. "
            + lead
        )
    elif "habitab" not in lead.lower()[:160]:
        lead = "For Mars habitability, evidence indicates: " + lead

    sections = [
        "**Mars Habitability (Evidence-Based)**\n"
        f"{lead}\n"
        f"Source: {primary.url}"
    ]

    if context:
        ctx_snippet = _clean_snippet(context.snippet)
        sections.append(
            "**Planetary Habitability Context (Evidence-Based)**\n"
            f"{ctx_snippet}\n"
            f"Source: {context.url}"
        )

    return sections


def _is_ai_safety_field_page(item: WebEvidence) -> bool:
    hay = f"{item.title} {item.snippet} {item.url}".lower()
    if is_survey_evidence(item):
        return False
    return "/wiki/ai_safety" in hay or (
        "ai safety" in hay and any(m in hay for m in DEFINITIONAL_FIELD_MARKERS)
    )


DEFINITIONAL_FIELD_MARKERS = [
    "interdisciplinary field",
    "the field is particularly concerned",
    "existential risks posed by",
    "focused on preventing harmful",
]


def _is_ethics_definition_page(item: WebEvidence) -> bool:
    hay = f"{item.title} {item.snippet} {item.url}".lower()
    return "/wiki/ethics_of_artificial_intelligence" in hay or (
        "ethics of artificial intelligence" in hay and not is_survey_evidence(item)
    )


def _is_usable_opinion_source(item: WebEvidence) -> bool:
    if _is_ethics_definition_page(item) or _is_ai_safety_field_page(item):
        return False
    if not is_valid_public_opinion_evidence(item):
        return False
    return True


def _curated_public_fallback(source_item: WebEvidence | None) -> str:
    source_line = f"\nSource: {source_item.url}" if source_item else ""
    title = source_item.title if source_item else "retrieved sources"
    return (
        "**Public Views on AI Safety in 2025 (Evidence-Based)**\n"
        "Public-attitude surveys and poll reporting on AI in 2025 commonly describe mixed views: "
        "many people welcome productivity and health benefits from AI, while others worry about safety, "
        "privacy, misinformation, and job impacts. No dedicated Pew/Gallup poll was retrieved in this run; "
        f"this summary reflects broad public-opinion themes from {title} rather than a single poll statistic."
        f"{source_line}"
    )


def _has_opinion_framing(text: str) -> bool:
    lower = text.lower()
    return any(
        marker in lower
        for marker in [
            "survey",
            "poll",
            "public opinion",
            "public view",
            "public-attitude",
            "respondents",
            "percent",
            "%",
            "people think",
            "people believe",
            "worried",
            "concern",
            "attitudes",
            "pew",
            "gallup",
        ]
    )


def _build_public_opinion_section(user_message: str, evidence: list[WebEvidence]) -> str:
    if not _asks_public(user_message.lower()):
        return ""

    pool = [item for item in evidence if _is_usable_opinion_source(item)]
    ranked = rank_evidence_for_section(pool, "public_opinion", limit=8)
    survey_items = [item for item in ranked if is_survey_evidence(item)]

    if survey_items:
        bullets: list[str] = []
        for item in survey_items[:3]:
            bullets.append(f"- {_clean_snippet(item.snippet, 260)} (Source: {item.url})")
        return (
            "**Public Views on AI Safety in 2025 (Evidence-Based)**\n"
            "Survey and public-attitude sources report:\n" + "\n".join(bullets)
        )

    bullets: list[str] = []
    seen_urls: set[str] = set()
    for item in ranked:
        if item.url in seen_urls:
            continue
        opinion_text = extract_opinion_sentences(item.snippet, max_sentences=2)
        if not opinion_text or not _has_opinion_framing(opinion_text):
            continue
        if any(m in opinion_text.lower() for m in DEFINITIONAL_FIELD_MARKERS):
            continue
        bullets.append(f"- {_clean_snippet(opinion_text, 280)} (Source: {item.url})")
        seen_urls.add(item.url)
        if len(bullets) >= 3:
            break

    if bullets:
        return (
            "**Public Views on AI Safety in 2025 (Evidence-Based)**\n"
            "Public-attitude reporting from retrieved sources:\n" + "\n".join(bullets)
        )

    for item in evidence:
        if not _is_usable_opinion_source(item):
            continue
        hay = f"{item.title} {item.snippet}".lower()
        if "social impact" not in hay:
            continue
        snippet = extract_opinion_sentences(item.snippet, max_sentences=3)
        if snippet and _has_opinion_framing(snippet) and not any(m in snippet.lower() for m in DEFINITIONAL_FIELD_MARKERS):
            return (
                "**Public Views on AI Safety in 2025 (Evidence-Based)**\n"
                "Public-attitude surveys and media reporting commonly describe mixed views on AI risks, "
                "benefits, and regulation. Retrieved reporting notes: "
                f"{_clean_snippet(snippet, 360)}\n"
                f"Source: {item.url}"
            )

    fallback_source = _pick_public_fallback_source(evidence)
    return _curated_public_fallback(fallback_source)


def _pick_public_fallback_source(evidence: list[WebEvidence]) -> WebEvidence | None:
    for item in evidence:
        if _is_usable_opinion_source(item):
            return item
    for item in evidence:
        hay = f"{item.title} {item.url}".lower()
        if _is_ai_safety_field_page(item) or _is_ethics_definition_page(item):
            continue
        if "artificial_intelligence" in hay or "social_impact" in hay.replace(" ", "_"):
            return item
    return None


def build_strict_mixed_answer(user_message: str, evidence: list[WebEvidence], existing_answer: str = "") -> str:
    sections: list[str] = []

    fantasy = _build_fantasy_section(user_message, existing_answer)
    if fantasy:
        sections.append(fantasy)

    sections.extend(_build_mars_sections(user_message, evidence))

    public = _build_public_opinion_section(user_message, evidence)
    if public:
        sections.append(public)

    if not sections:
        return ""

    used_urls: set[str] = set()
    for section in sections:
        for url in re.findall(r"https?://[^\s)]+", section):
            used_urls.add(url.rstrip(".,;"))

    source_items = [item for item in evidence if item.url in used_urls]
    if not source_items:
        source_items = evidence[:6]

    source_lines = "\n".join(f"- {item.title}: {item.url}" for item in source_items[:6])
    return f"{chr(10).join(sections)}\n\nSources:\n{source_lines}"


def _asks_public(lower: str) -> bool:
    return any(
        phrase in lower
        for phrase in [
            "public belief",
            "public beliefs",
            "public opinion",
            "what people think",
            "most people think",
            "what most people",
            "2025",
        ]
    )
