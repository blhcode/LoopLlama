from fastapi.testclient import TestClient

from app.main import app


class StubRetriever:
    async def search(self, query: str):
        return []


class StubLLM:
    def __init__(self):
        self.responses = [
            "Draft",
            '{"issues_found":[],"severity":"low","confidence":0.95,"revised_answer":"Improved answer with enough detail to be useful.","quality_score":0.95,"should_continue":false}',
            '{"issues_found":[],"severity":"low","confidence":0.95,"revised_answer":"Confirmed answer with enough detail to be useful.","quality_score":0.95,"should_continue":false}',
            '{"issues_found":[],"severity":"low","confidence":0.95,"revised_answer":"Confirmed answer with enough detail to be useful.","quality_score":0.95,"should_continue":false}',
            '{"issues_found":[],"severity":"low","confidence":0.95,"revised_answer":"Confirmed answer with enough detail to be useful.","quality_score":0.95,"should_continue":false}',
            '{"issues_found":[],"severity":"low","confidence":0.95,"revised_answer":"Confirmed answer with enough detail to be useful.","quality_score":0.95,"should_continue":false}',
            '{"issues_found":[],"severity":"low","confidence":0.95,"revised_answer":"Confirmed answer with enough detail to be useful.","quality_score":0.95,"should_continue":false}',
            "Final answer with enough detail to be useful.",
        ]
        self.i = 0

    async def chat(self, model: str, prompt: str) -> str:
        value = self.responses[self.i]
        self.i += 1
        return value


def test_chat_route_with_dependency_override(monkeypatch):
    from app.api import chat as chat_module

    original_controller = chat_module.LoopController

    class FakeLoopController:
        def __init__(self, llm_client, retriever):
            self.inner = original_controller(StubLLM(), StubRetriever())

        async def run_chat_turn(self, user_message: str, show_reasoning_summary: bool = False):
            return await self.inner.run_chat_turn(user_message, show_reasoning_summary)

    monkeypatch.setattr(chat_module, "LoopController", FakeLoopController)

    client = TestClient(app)
    response = client.post("/api/chat", json={"message": "hello", "show_reasoning_summary": True})

    assert response.status_code == 200
    data = response.json()
    assert "answer" in data
    assert data["reasoning_summary"] is not None
