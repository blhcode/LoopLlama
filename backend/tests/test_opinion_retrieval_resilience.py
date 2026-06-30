import httpx
import pytest

from app.services.opinion_retrieval import fetch_public_opinion_evidence


class FailingRetriever:
    async def search(self, query: str, max_results: int = 5):
        raise httpx.ConnectTimeout("")


@pytest.mark.asyncio
async def test_opinion_fetch_survives_ddg_timeout(monkeypatch):
    monkeypatch.setattr("app.services.opinion_retrieval.settings.ddg_enabled", True)
    monkeypatch.setattr("app.services.opinion_retrieval.DuckDuckGoRetriever", FailingRetriever)

    results = await fetch_public_opinion_evidence()
    assert isinstance(results, list)
