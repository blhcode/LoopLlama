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

CREATIVE_FOLLOW_HINTS = [
    "storyline",
    "story line",
    "plot summary",
    "plot",
    "what happens next",
    "continue the story",
    "more of the story",
    "expand the story",
    "expand on the story",
    "chapter",
    "narrative",
    "wyrm",
    "ember queen",
]

EXPAND_HINTS = ["expand", "more detail", "tell me more", "go deeper", "elaborate", "continue"]

FACTUAL_FOLLOW_HINTS = [
    "mars",
    "habitab",
    "radiation",
    "atmosphere",
    "scientist",
    "ai safety",
    "public opinion",
    "public belief",
    "survey",
    "source",
    "cite",
]

FACTUAL_HINTS = ["when", "where", "who", "what is", "latest", "statistics", "evidence", "research"]
MIXED_HINTS = ["part 1", "part 2", "part 3", "scientists", "habitability", "sources", "references", "cite"]


def _history_text(history: list) -> str:
    return " ".join(item.content for item in history).lower()


def decide_retrieval_for_turn(user_message: str, history: list | None = None) -> RetrievalDecision:
    """Classify the latest turn only — do not re-trigger mixed mode from prior assistant text."""
    if not history:
        return decide_retrieval(user_message)

    text = user_message.lower()
    prior = _history_text(history)

    factual_in_latest = any(h in text for h in FACTUAL_HINTS + PUBLIC_BELIEF_HINTS + FACTUAL_FOLLOW_HINTS)
    creative_in_latest = any(h in text for h in CREATIVE_HINTS + CREATIVE_FOLLOW_HINTS)
    expand_request = any(h in text for h in EXPAND_HINTS)
    prior_creative = any(h in prior for h in CREATIVE_HINTS) or "fantasy story" in prior or "**fantasy" in prior

    if not factual_in_latest and prior_creative:
        if creative_in_latest or expand_request:
            return RetrievalDecision(
                should_search=False,
                mode=RetrievalMode.creative_fantasy,
                reason="Creative follow-up on prior fiction",
            )

    if expand_request and not factual_in_latest:
        if ("mars" in prior or "habitab" in prior) and any(
            w in text for w in ["mars", "radiation", "atmosphere", "habitab", "that section", "that part"]
        ):
            return RetrievalDecision(
                should_search=True,
                mode=RetrievalMode.factual,
                reason="Factual follow-up on prior Mars content",
            )
        if ("ai safety" in prior or "public view" in prior) and any(
            w in text for w in ["ai", "safety", "public", "opinion", "belief", "that section", "that part"]
        ):
            return RetrievalDecision(
                should_search=True,
                mode=RetrievalMode.public_belief_request,
                reason="Factual follow-up on prior public-opinion content",
            )

    return decide_retrieval(user_message)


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
