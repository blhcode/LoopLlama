from app.core.schemas import RetrievalDecision, RetrievalMode


PUBLIC_BELIEF_HINTS = [
    "what do people think",
    "what people think",
    "how people believe",
    "public opinion",
    "public beliefs",
    "public belief",
    "community consensus",
    "popular view",
]

OPINION_HINTS = [
    "in your opinion",
    "what do you think",
    "best",
    "favorite",
    "should i",
]

CREATIVE_HINTS = ["story", "fantasy", "roleplay", "make believe", "fictional", "dragon", "wizard"]

FACTUAL_HINTS = ["when", "where", "who", "what is", "latest", "statistics", "evidence", "research"]
MIXED_HINTS = ["part 1", "part 2", "part 3", "scientists", "habitability", "sources", "references", "cite"]


def decide_retrieval(user_message: str) -> RetrievalDecision:
    text = user_message.lower()

    public_belief = any(h in text for h in PUBLIC_BELIEF_HINTS)
    creative = any(h in text for h in CREATIVE_HINTS)
    opinion = any(h in text for h in OPINION_HINTS)
    factual = any(h in text for h in FACTUAL_HINTS)
    mixed_hints = any(h in text for h in MIXED_HINTS)
    ask_web_context = "search the web" in text or "use web" in text or "look online" in text

    # Mixed prompts (creative + factual/public-opinion requirements) must search.
    if creative and (factual or public_belief or mixed_hints):
        return RetrievalDecision(
            should_search=True,
            mode=RetrievalMode.mixed,
            reason="Mixed prompt contains creative and factual/public-belief sections",
        )

    if public_belief:
        return RetrievalDecision(should_search=True, mode=RetrievalMode.public_belief_request, reason="Public-belief request")

    if creative and not ask_web_context:
        return RetrievalDecision(should_search=False, mode=RetrievalMode.creative_fantasy, reason="Creative/fantasy prompt")

    if opinion and not factual and not ask_web_context:
        return RetrievalDecision(should_search=False, mode=RetrievalMode.opinion, reason="Subjective opinion prompt")

    if factual and opinion:
        return RetrievalDecision(should_search=True, mode=RetrievalMode.mixed, reason="Mixed prompt with factual sub-claims")

    if factual or ask_web_context:
        return RetrievalDecision(should_search=True, mode=RetrievalMode.factual, reason="Factual or explicit web-context request")

    return RetrievalDecision(should_search=False, mode=RetrievalMode.opinion, reason="No clear factual retrieval need")
