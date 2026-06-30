import re
from urllib.parse import quote_plus

import httpx

from app.core.config import settings
from app.core.schemas import WebEvidence
from app.services.query_builder import build_search_query, build_search_variants
from app.services.wikipedia_fallback import wikipedia_summary_search

JUNK_URL_PATTERNS = [
    re.compile(r"wikipedia\.org/wiki/\.", re.IGNORECASE),
    re.compile(r"duckduckgo\.com/\.", re.IGNORECASE),
    re.compile(r"/\.(ai|tv|fm|io|co|dev)(?:/|$)", re.IGNORECASE),
]

JUNK_TITLE_PATTERNS = [
    re.compile(r"^\.[a-z]{2,4}\b", re.IGNORECASE),
    re.compile(r"country code top-level domain", re.IGNORECASE),
    re.compile(r"internet in the", re.IGNORECASE),
]


def is_relevant_evidence(evidence: WebEvidence, query: str) -> bool:
    haystack = f"{evidence.title} {evidence.snippet} {evidence.url}".lower()
    query_terms = [term for term in re.findall(r"[a-z0-9]+", query.lower()) if len(term) > 2]
    if not query_terms:
        return True

    for pattern in JUNK_URL_PATTERNS:
        if pattern.search(evidence.url):
            return False
    for pattern in JUNK_TITLE_PATTERNS:
        if pattern.search(evidence.title) or pattern.search(evidence.snippet):
            return False

    return any(term in haystack for term in query_terms)


def filter_evidence(evidence: list[WebEvidence], query: str) -> list[WebEvidence]:
    return [item for item in evidence if is_relevant_evidence(item, query)]


class DuckDuckGoRetriever:
    async def search(self, query: str, max_results: int = 5) -> list[WebEvidence]:
        if not settings.ddg_enabled:
            return []

        try:
            return await self._search(query, max_results=max_results)
        except Exception:
            wiki = await wikipedia_summary_search(query, max_results=max_results)
            return wiki[:max_results]

    async def _search(self, query: str, max_results: int = 5) -> list[WebEvidence]:
        for search_query in build_search_variants(query):
            results = await self._search_text(search_query, max_results=max_results)
            if not results:
                results = await self._search_instant(search_query, max_results=max_results)
            filtered = filter_evidence(results, search_query)[:max_results]
            if filtered:
                return filtered
            # Keep unfiltered results if strict term filter removed everything.
            if results:
                return results[:max_results]

        # Final fallback for very short inputs and blocked DDG text API.
        search_query = build_search_query(query)
        results = await self._search_instant(search_query, max_results=max_results)
        if results:
            filtered = filter_evidence(results, search_query)[:max_results]
            return filtered or results[:max_results]

        wiki = await wikipedia_summary_search(query, max_results=max_results)
        return wiki[:max_results]

    async def _search_text(self, query: str, max_results: int) -> list[WebEvidence]:
        try:
            from duckduckgo_search import DDGS
            from duckduckgo_search.exceptions import DuckDuckGoSearchException
        except ImportError:
            return []

        def _run_search() -> list[WebEvidence]:
            evidences: list[WebEvidence] = []
            backends = ["html", "lite", "api"]
            with DDGS() as ddgs:
                for backend in backends:
                    try:
                        for item in ddgs.text(query, max_results=max_results, backend=backend):
                            evidences.append(
                                WebEvidence(
                                    title=item.get("title", "Web result"),
                                    snippet=item.get("body", ""),
                                    url=item.get("href", ""),
                                )
                            )
                        if evidences:
                            break
                    except DuckDuckGoSearchException:
                        continue
            return evidences

        import asyncio

        try:
            return await asyncio.to_thread(_run_search)
        except Exception:
            return []

    async def _search_instant(self, query: str, max_results: int) -> list[WebEvidence]:
        url = f"https://api.duckduckgo.com/?q={quote_plus(query)}&format=json&no_html=1&skip_disambig=1"
        headers = {"User-Agent": "LoopLlama/0.1 (local research assistant)"}
        try:
            async with httpx.AsyncClient(timeout=settings.ddg_timeout_seconds, headers=headers) as client:
                response = await client.get(url)
                response.raise_for_status()
                payload = response.json()
        except Exception:
            return []

        evidences: list[WebEvidence] = []
        abstract = payload.get("AbstractText")
        abstract_url = payload.get("AbstractURL")
        heading = payload.get("Heading") or "DuckDuckGo Instant Answer"
        if abstract and abstract_url:
            evidences.append(WebEvidence(title=heading, snippet=abstract, url=abstract_url))

        for topic in payload.get("RelatedTopics", [])[:max_results]:
            if "Text" in topic and "FirstURL" in topic:
                evidences.append(
                    WebEvidence(
                        title=topic.get("Text", "Related topic")[:120],
                        snippet=topic.get("Text", ""),
                        url=topic.get("FirstURL", ""),
                    )
                )
            for nested in topic.get("Topics", [])[:max_results]:
                if "Text" in nested and "FirstURL" in nested:
                    evidences.append(
                        WebEvidence(
                            title=nested.get("Text", "Related topic")[:120],
                            snippet=nested.get("Text", ""),
                            url=nested.get("FirstURL", ""),
                        )
                    )

        seen: set[str] = set()
        unique: list[WebEvidence] = []
        for ev in evidences:
            if ev.url and ev.url not in seen:
                unique.append(ev)
                seen.add(ev.url)
            if len(unique) >= max_results:
                break
        return unique
