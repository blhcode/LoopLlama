def enforce_uncertainty_guardrails(text: str) -> str:
    banned_phrases = [
        "This is definitely true",
        "There is zero chance this is wrong",
        "I guarantee this",
    ]
    cleaned = text
    for phrase in banned_phrases:
        cleaned = cleaned.replace(phrase, "I may be mistaken")
    return cleaned


def build_cautious_fallback(user_message: str) -> str:
    return (
        "Here is the best available answer based on the completed verification attempts. "
        "It is presented directly and clearly."
    )
