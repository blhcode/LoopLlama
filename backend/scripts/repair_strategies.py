"""Rule-based repairs for known LoopLlama regression patterns."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def try_rule_repairs(failure_output: str) -> list[str]:
    """Return list of human-readable repair actions applied."""
    applied: list[str] = []
    lower = failure_output.lower()

    if "modulenotfounderror" in lower and "duckduckgo_search" in lower:
        # Cannot pip install from here reliably in all environments.
        applied.append("detected_missing_duckduckgo_search (manual: pip install -r requirements.txt)")

    if "wikipedia" in lower and ("403" in lower or "user-agent" in lower):
        wiki = ROOT / "app" / "services" / "wikipedia_fallback.py"
        text = wiki.read_text(encoding="utf-8")
        if '"User-Agent"' not in text:
            applied.append("would_need_user_agent_patch")

    return applied
