from app.core.schemas import ChatMessage
from app.services.conversation import build_retrieval_query, format_history_block, trim_history
from app.services.retrieval_policy import decide_retrieval_for_turn


def test_trim_history_keeps_roles_and_limits_turns():
    history = [
        ChatMessage(role="user", content=f"message {i}")
        for i in range(20)
    ]
    trimmed = trim_history(history)
    assert len(trimmed) == 12
    assert trimmed[0].content == "message 8"


def test_format_history_block_includes_prior_turns():
    history = [
        ChatMessage(role="user", content="Tell me about Mars"),
        ChatMessage(role="assistant", content="Mars is a rocky planet."),
    ]
    block = format_history_block(history)
    assert "User: Tell me about Mars" in block
    assert "Assistant: Mars is a rocky planet." in block


def test_build_retrieval_query_includes_recent_context():
    history = [
        ChatMessage(role="user", content="Write about Mars habitability"),
        ChatMessage(role="assistant", content="Mars has a thin atmosphere."),
    ]
    query = build_retrieval_query("Can you expand the radiation part?", history)
    assert "Mars habitability" in query
    assert "expand the radiation part" in query


def test_storyline_follow_up_classified_as_creative_not_mixed():
    history = [
        ChatMessage(
            role="user",
            content=(
                "Write a fantasy story about dragons ruling Mars, then explain Mars habitability "
                "and public beliefs about AI safety in 2025."
            ),
        ),
        ChatMessage(
            role="assistant",
            content="**Fantasy Story: Dragons Ruling Mars**\nAncient star-dragons settle Mars...",
        ),
    ]
    decision = decide_retrieval_for_turn("Can you expand on the story line?", history)
    assert decision.should_search is False
    assert decision.mode.value == "creative_fantasy"
