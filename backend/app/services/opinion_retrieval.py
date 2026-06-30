"""Dedicated public-opinion evidence fetch (free sources + optional Brave Search API)."""

from __future__ import annotations

import re
from urllib.parse import quote

import httpx

from app.core.config import settings
from app.core.schemas import WebEvidence
from app.services.section_retrieval import is_mars_only_content, is_survey_evidence
from app.services.web_retrieval import DuckDuckGoRetriever
from app.services.wikipedia_fallback import wikipedia_opensearch, wikipedia_summary_by_title

AI_OPINION_WIKI_TITLES = [
    "Social impact of artificial intelligence",
    "Artificial intelligence",
    "Public opinion on science",
    "AI safety",
    "AI alignment",
]

PUBLIC_OPINION_SEARCHES = [
    "public opinion artificial intelligence survey",
    "views on artificial intelligence Pew Research",
    "public attitudes AI safety 2024 2025",
    "artificial intelligence public concern poll",
]

OPINION_DDG_QUERIES = [
    "site:pewresearch.org artificial intelligence public opinion",
    "public attitudes artificial intelligence safety survey",
    "gallup artificial intelligence public opinion poll",
]

AI_TOPIC_RE = re.compile(
    r"artificial intelligence|\bai\b|machine learning|ai safety|ai alignment|generative ai",
    re.IGNORECASE,
)


def _is_relevant_ai_opinion(item: WebEvidence) -> bool:
    if is_mars_only_content(item):
        return False
    hay = f"{item.title} {item.snippet} {item.url}".lower()
    return bool(AI_TOPIC_RE.search(hay))


async def fetch_public_opinion_evidence() -> list[WebEvidence]:
    """Gather survey/discourse evidence for AI public-belief prompts."""
    collected: list[WebEvidence] = []
    seen: set[str] = set()

    for title in AI_OPINION_WIKI_TITLES:
        try:
            for item in await wikipedia_summary_by_title(title):
                if item.url not in seen and _is_relevant_ai_opinion(item):
                    collected.append(item)
                    seen.add(item.url)
        except Exception:
            continue

    for query in PUBLIC_OPINION_SEARCHES:
        try:
            for item in await wikipedia_opensearch(query, limit=2):
                if item.url not in seen and _is_relevant_ai_opinion(item):
                    collected.append(item)
                    seen.add(item.url)
        except Exception:
            continue

    if settings.ddg_enabled:
        retriever = DuckDuckGoRetriever()
        for query in OPINION_DDG_QUERIES:
            try:
                for item in await retriever.search(query, max_results=4):
                    if item.url not in seen and _is_relevant_ai_opinion(item):
                        collected.append(item)
                        seen.add(item.url)
            except Exception:
                continue

    if settings.brave_search_api_key:
        for query in PUBLIC_OPINION_SEARCHES[:3]:
            for item in await _brave_search(query):
                if item.url not in seen and _is_relevant_ai_opinion(item):
                    collected.append(item)
                    seen.add(item.url)

    # Prefer survey-like items first.
    collected.sort(
        key=lambda item: (10 if is_survey_evidence(item) else 0, len(item.snippet)),
        reverse=True,
    )
    return collected[:8]


async def _brave_search(query: str, *, count: int = 5) -> list[WebEvidence]:
    if not settings.brave_search_api_key:
        return []

    url = "https://api.search.brave.com/res/v1/web/search"
    headers = {
        "Accept": "application/json",
        "X-Subscription-Token": settings.brave_search_api_key,
    }
    params = {"q": query, "count": count}

    try:
        async with httpx.AsyncClient(timeout=settings.ddg_timeout_seconds, headers=headers) as client:
            response = await client.get(url, params=params)
            response.raise_for_status()
            payload = response.json()
    except Exception:
        return []

    results: list[WebEvidence] = []
    for item in payload.get("web", {}).get("results", []):
        title = str(item.get("title", "")).strip()
        desc = str(item.get("description", "")).strip()
        link = str(item.get("url", "")).strip()
        if title and desc and link:
            results.append(WebEvidence(title=title, snippet=desc, url=link))
    return results


def extract_opinion_sentences(text: str, *, max_sentences: int = 3) -> str:
    """Pull sentences that look like public-attitude reporting."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    opinion_re = re.compile(
        r"survey|poll|percent|public|opinion|attitudes|concern|worried|support|pew|respondents|views",
        re.IGNORECASE,
    )
    picked = [s for s in sentences if opinion_re.search(s) and not is_mars_only_text(s)]
    if not picked:
        picked = [s for s in sentences if not is_mars_only_text(s)][:max_sentences]
    return " ".join(picked[:max_sentences]).strip()


def is_mars_only_text(text: str) -> bool:
    return is_mars_only_content(WebEvidence(title="", snippet=text, url=""))
