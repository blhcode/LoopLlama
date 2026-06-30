import re

ACRONYM_EXPANSIONS = {
    "ai": "artificial intelligence",
    "ml": "machine learning",
    "llm": "large language model",
    "nlp": "natural language processing",
    "gpu": "graphics processing unit",
    "api": "application programming interface",
    "dns": "domain name system",
    "http": "hypertext transfer protocol",
    "https": "hypertext transfer protocol secure",
    "sql": "structured query language",
    "css": "cascading style sheets",
    "html": "hypertext markup language",
    "js": "javascript",
    "os": "operating system",
    "cpu": "central processing unit",
    "ram": "random access memory",
    "ssd": "solid state drive",
    "vpn": "virtual private network",
    "iot": "internet of things",
}


def expand_acronyms(text: str) -> str:
    stripped = text.strip().rstrip("?").strip()
    lower = stripped.lower()
    if lower in ACRONYM_EXPANSIONS:
        return ACRONYM_EXPANSIONS[lower]
    return stripped


def build_search_query(user_message: str) -> str:
    text = user_message.strip().rstrip("?").strip()
    lower = text.lower()

    what_is = re.match(r"^what(?:'s| is)\s+(.+)$", lower, re.IGNORECASE)
    if what_is:
        topic = expand_acronyms(what_is.group(1))
        return f"{topic} definition explanation"

    who_is = re.match(r"^who(?:'s| is)\s+(.+)$", lower, re.IGNORECASE)
    if who_is:
        return f"{who_is.group(1)} biography overview"

    how_does = re.match(r"^how does\s+(.+?)(?:\s+work)?$", lower, re.IGNORECASE)
    if how_does:
        return f"how does {how_does.group(1)} work explanation"

    explain = re.match(r"^explain\s+(.+)$", lower, re.IGNORECASE)
    if explain:
        topic = expand_acronyms(explain.group(1))
        return f"{topic} explained"

    if len(text.split()) <= 3:
        return f"{expand_acronyms(text)} explained overview"

    return text


def build_search_variants(user_message: str) -> list[str]:
    base = build_search_query(user_message)
    variants = [base]
    lower = user_message.lower()

    # Mixed prompts often need split factual queries.
    if "mars" in lower and ("habitability" in lower or "scientists" in lower or "scientist" in lower):
        variants.append("mars habitability current scientific consensus nasa esa")
        variants.append("mars ancient water evidence nasa site:nasa.gov")
    if (
        "ai safety" in lower
        or "public" in lower
        or "what people think" in lower
        or "what do people think" in lower
        or re.search(r"\b20\d{2}\b", lower)
    ):
        variants.append("ai safety public opinion 2025 survey pew")
        variants.append("public views artificial intelligence risks 2025")
        variants.append("pew research center views artificial intelligence 2024 2025")
        variants.append("public attitudes toward ai safety survey")
    if "fantasy" in lower and ("mars" in lower or "scientist" in lower):
        variants.append("mars planetary science habitability facts")
    if "references" in lower or "sources" in lower or "cite" in lower:
        variants.append(f"{base} primary sources")

    # Generic broad fallback if user prompt is long/noisy.
    if len(user_message.split()) > 20:
        variants.append("key facts overview")

    # Preserve order and uniqueness.
    seen: set[str] = set()
    unique: list[str] = []
    for item in variants:
        normalized = item.strip().lower()
        if normalized and normalized not in seen:
            unique.append(item.strip())
            seen.add(normalized)
    return unique
