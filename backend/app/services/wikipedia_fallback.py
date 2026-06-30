from urllib.parse import quote

import httpx

from app.core.config import settings
from app.core.schemas import WebEvidence

WIKIPEDIA_CANDIDATES = {
    "mars": "Mars",
    "habitability": "Planetary habitability",
    "artificial intelligence": "Artificial intelligence",
    "ai safety": "AI safety",
    "public opinion": "Public opinion",
}

WIKI_HEADERS = {
    "User-Agent": "LoopLlama/0.1 (local research assistant; contact: local)",
    "Accept": "application/json",
}


async def wikipedia_summary_by_title(title: str) -> list[WebEvidence]:
    headers = WIKI_HEADERS
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{quote(title.replace(' ', '_'))}"
    try:
        async with httpx.AsyncClient(timeout=settings.ddg_timeout_seconds, headers=headers) as client:
            response = await client.get(url)
            if response.status_code != 200:
                return []
            payload = response.json()
    except Exception:
        return []

    extract = payload.get("extract")
    page_url = payload.get("content_urls", {}).get("desktop", {}).get("page")
    if not extract or not page_url:
        return []
    return [
        WebEvidence(
            title=payload.get("title", title),
            snippet=extract,
            url=page_url,
        )
    ]


async def wikipedia_opensearch(query: str, *, limit: int = 3) -> list[WebEvidence]:
    api = (
        "https://en.wikipedia.org/w/api.php"
        f"?action=query&list=search&srsearch={quote(query)}&format=json&srlimit={limit}"
    )
    try:
        async with httpx.AsyncClient(timeout=settings.ddg_timeout_seconds, headers=WIKI_HEADERS) as client:
            response = await client.get(api)
            response.raise_for_status()
            payload = response.json()
    except Exception:
        return []

    titles = [item.get("title", "") for item in payload.get("query", {}).get("search", []) if item.get("title")]
    evidences: list[WebEvidence] = []
    for title in titles[:limit]:
        evidences.extend(await wikipedia_summary_by_title(title))
    return evidences


async def wikipedia_summary_search(query: str, max_results: int = 3) -> list[WebEvidence]:
    lower = query.lower()
    titles: list[str] = []
    for key, title in WIKIPEDIA_CANDIDATES.items():
        if key in lower and title not in titles:
            titles.append(title)

    if not titles:
        words = [w for w in lower.split() if len(w) > 4][:2]
        titles.extend([w.title() for w in words])

    evidences: list[WebEvidence] = []
    for title in titles[:max_results]:
        evidences.extend(await wikipedia_summary_by_title(title))
    return evidences
