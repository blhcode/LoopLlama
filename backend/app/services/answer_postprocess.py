import re

from app.core.schemas import WebEvidence


def ensure_urls_in_factual_sections(answer: str, evidence: list[WebEvidence]) -> str:
    if not evidence or "http" in answer.lower():
        return answer

    urls = [item.url for item in evidence if item.url]
    if not urls:
        return answer

    source_block = "\n".join([f"- {item.title}: {item.url}" for item in evidence[:3]])
    return f"{answer.rstrip()}\n\nSources:\n{source_block}"


def strip_disallowed_phrases(text: str) -> str:
    cleaned = text
    replacements = {
        r"as of my knowledge cutoff[^.]*\.?\s*": "",
        r"i am not fully confident this answer is accurate yet[^.]*\.?\s*": "",
        r"helpful follow-up questions:.*$": "",
    }
    for pattern, repl in replacements.items():
        cleaned = re.sub(pattern, repl, cleaned, flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(r"\.\.+", ".", cleaned)
    cleaned = re.sub(r"\s+\.", ".", cleaned)
    cleaned = re.sub(r"\.\s+\.", ".", cleaned)
    return cleaned.strip()
