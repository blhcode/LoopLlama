import pytest

from app.services.wikipedia_fallback import wikipedia_summary_search


@pytest.mark.asyncio
async def test_wikipedia_fallback_returns_evidence(monkeypatch):
    class FakeResponse:
        status_code = 200

        def json(self):
            return {
                "title": "Mars",
                "extract": "Mars is the fourth planet from the Sun.",
                "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/Mars"}},
            }

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url):
            return FakeResponse()

    monkeypatch.setattr("app.services.wikipedia_fallback.httpx.AsyncClient", lambda **kwargs: FakeClient())

    results = await wikipedia_summary_search("mars habitability", max_results=2)
    assert len(results) >= 1
    assert "wikipedia.org" in results[0].url
