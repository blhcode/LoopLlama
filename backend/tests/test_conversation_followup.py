import pytest

from app.core.schemas import ChatMessage
from app.services.loop_controller import LoopController


class HistoryCapturingLLM:
    def __init__(self):
        self.prompts: list[str] = []

    async def chat(self, model: str, prompt: str) -> str:
        self.prompts.append(prompt)
        lower = prompt.lower()
        if "fiction editor verifier" in lower or "adversarial verifier" in lower:
            return (
                '{"issues_found":[],"severity":"low","confidence":0.95,'
                '"revised_answer":"Follow-up answer with enough detail about Mars radiation for the user.",'
                '"quality_score":0.95,"should_continue":false}'
            )
        return "Follow-up answer with enough detail about Mars radiation for the user."


class EmptyRetriever:
    async def search(self, query: str):
        return []


@pytest.mark.asyncio
async def test_follow_up_includes_prior_conversation_in_draft_prompt(monkeypatch):
    from app.services import loop_controller as lc

    monkeypatch.setattr(lc.settings, "max_self_check_loops", 1)
    monkeypatch.setattr(lc.settings, "confirmation_loops", 0)
    monkeypatch.setattr(lc.settings, "final_confirmation_loops", 0)

    llm = HistoryCapturingLLM()
    controller = LoopController(llm_client=llm, retriever=EmptyRetriever())
    history = [
        ChatMessage(role="user", content="Explain Mars habitability briefly."),
        ChatMessage(role="assistant", content="Mars has a thin CO2 atmosphere and high radiation."),
    ]
    await controller.run_chat_turn(
        "Can you expand on the radiation part?",
        show_reasoning_summary=False,
        history=history,
    )

    assert llm.prompts
    assert "Prior conversation" in llm.prompts[0]
    assert "thin CO2 atmosphere" in llm.prompts[0]
    assert "expand on the radiation part" in llm.prompts[0]


@pytest.mark.asyncio
async def test_storyline_follow_up_uses_creative_prompt_not_mixed_search(monkeypatch):
    from app.services import loop_controller as lc

    monkeypatch.setattr(lc.settings, "max_self_check_loops", 1)
    monkeypatch.setattr(lc.settings, "confirmation_loops", 0)
    monkeypatch.setattr(lc.settings, "final_confirmation_loops", 0)

    class TrackingRetriever:
        def __init__(self):
            self.queries: list[str] = []

        async def search(self, query: str):
            self.queries.append(query)
            return []

    llm = HistoryCapturingLLM()
    retriever = TrackingRetriever()
    controller = LoopController(llm_client=llm, retriever=retriever)
    history = [
        ChatMessage(
            role="user",
            content="Write a fantasy story about dragons ruling Mars, then explain Mars habitability.",
        ),
        ChatMessage(
            role="assistant",
            content="**Fantasy Story: Dragons Ruling Mars**\nAncient star-dragons settle Mars...",
        ),
    ]
    result = await controller.run_chat_turn(
        "Can you expand on the story line?",
        show_reasoning_summary=True,
        history=history,
    )

    assert retriever.queries == []
    assert llm.prompts
    assert "creative fiction" in llm.prompts[0].lower()
    assert "http" not in result.answer.lower()
    assert "no revised answer provided" not in result.answer.lower()
    assert len(result.answer) > 40
