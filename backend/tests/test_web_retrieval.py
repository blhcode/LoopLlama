import pytest

from app.services.web_retrieval import DuckDuckGoRetriever
from app.core.schemas import WebEvidence


@pytest.mark.asyncio
async def test_search_uses_instant_when_text_empty(monkeypatch):
    retriever = DuckDuckGoRetriever()

    async def fake_text(query: str, max_results: int):
        return []

    async def fake_instant(query: str, max_results: int):
        return [
            WebEvidence(
                title="Mars",
                snippet="Mars exploration",
                url="https://science.nasa.gov/mars/",
            )
        ]

    monkeypatch.setattr(retriever, "_search_text", fake_text)
    monkeypatch.setattr(retriever, "_search_instant", fake_instant)

    results = await retriever.search("mars habitability", max_results=3)
    assert len(results) == 1
    assert "nasa" in results[0].url
