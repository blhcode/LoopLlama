"""Strip verifier metadata leaks and other non-user-facing junk from answers."""

from __future__ import annotations

import re


_META_PHRASES = [
    "should be clearly separated from evidence",
    "sources should be more comprehensive",
    "same as above",
    "same note applies",
    "adding more comprehensive sources",
    "primary research papers or academic journals",
    "the text remains unchanged",
    "again, the same note applies",
    "no revised answer provided",
    "as issues were found",
]

_DICT_LEAK = re.compile(
    r"(?:^|\n)\s*\{?\s*['\"]?(?:Fantasy|Mars|Planetary|Public)[^'\"]{0,80}['\"]?\s*:\s*['\"]",
    re.IGNORECASE,
)


def is_verifier_metadata_leak(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return True

    if _DICT_LEAK.search(stripped[:800]):
        return True

    if stripped.startswith("{") and ("': '" in stripped or '": "' in stripped):
        return True

    lowered = stripped.lower()
    meta_hits = sum(1 for phrase in _META_PHRASES if phrase in lowered)
    if meta_hits >= 2:
        return True
    if meta_hits >= 1 and "**" not in stripped[:400]:
        return True
    if "no revised answer provided" in lowered:
        return True

    if re.search(r"^['\"][^'\"]+['\"]\s*:\s*['\"]", stripped):
        return True

    return False


def strip_verifier_leaks(text: str) -> str:
    cleaned = text.strip()

    # Drop leading Python-dict / verifier note blob before first real section heading.
    heading = re.search(r"(\*\*[^*]+\*\*|#{1,3}\s)", cleaned)
    if heading and heading.start() > 0:
        prefix = cleaned[: heading.start()]
        if is_verifier_metadata_leak(prefix) or _DICT_LEAK.search(prefix):
            cleaned = cleaned[heading.start() :].lstrip()

    # Remove inline dict fragments on their own lines.
    lines: list[str] = []
    for line in cleaned.splitlines():
        if _DICT_LEAK.match(line) or re.match(r"^\s*['\"][^'\"]+['\"]\s*:\s*['\"]", line):
            continue
        if any(phrase in line.lower() for phrase in _META_PHRASES) and "**" not in line:
            continue
        lines.append(line)

    return "\n".join(lines).strip()


def looks_like_json_blob(text: str) -> bool:
    stripped = text.strip()
    return (stripped.startswith("{") and stripped.endswith("}")) or (
        stripped.startswith("[") and stripped.endswith("]")
    )
