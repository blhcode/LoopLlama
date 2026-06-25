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


async def wikipedia_summary_search(query: str, max_results: int = 3) -> list[WebEvidence]:
    lower = query.lower()
    titles: list[str] = []
    for key, title in WIKIPEDIA_CANDIDATES.items():
        if key in lower and title not in titles:
            titles.append(title)

    if not titles:
        words = [w for w in lower.split() if len(w) > 4][:2]
        titles.extend([w.title() for w in words])

    headers = {
        "User-Agent": "LoopLlama/0.1 (local research assistant; contact: local)",
        "Accept": "application/json",
    }

    evidences: list[WebEvidence] = []
    async with httpx.AsyncClient(timeout=settings.ddg_timeout_seconds, headers=headers) as client:
        for title in titles[:max_results]:
            url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{quote(title)}"
            try:
                response = await client.get(url)
                if response.status_code != 200:
                    continue
                payload = response.json()
                extract = payload.get("extract")
                page_url = payload.get("content_urls", {}).get("desktop", {}).get("page")
                if extract and page_url:
                    evidences.append(
                        WebEvidence(
                            title=payload.get("title", title),
                            snippet=extract,
                            url=page_url,
                        )
                    )
            except Exception:
                continue
    return evidences
