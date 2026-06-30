from app.core.schemas import WebEvidence
from app.services.conversation import format_history_block


def build_creative_draft_prompt(
    user_message: str,
    *,
    history_block: str = "",
) -> str:
    history_section = _history_section(history_block)
    return (
        "You are LoopLlama. The user wants creative fiction — continue or expand a fantasy story.\n"
        "Rules:\n"
        "- Write vivid, coherent fiction only. No factual Mars/AI essays unless the user explicitly asks.\n"
        "- Stay consistent with characters and plot from the prior conversation.\n"
        "- Label the section as fiction. Do not include source URLs or web citations.\n"
        "- Include enough detail to satisfy the request (storyline beats, character moments, setting).\n\n"
        f"{history_section}"
        f"Latest user message:\n{user_message}\n"
    )


def build_creative_verify_prompt(
    user_message: str,
    draft_answer: str,
    *,
    loop_index: int,
    phase: str,
    history_block: str = "",
) -> str:
    history_section = _history_section(history_block)
    return (
        "You are a fiction editor verifier. Check ONLY the creative draft.\n"
        "Reject if: empty, off-topic, contradicts prior story turns, or reads like verifier metadata.\n"
        "Do NOT demand web sources, URLs, or real-world facts for fiction.\n"
        "If the draft is coherent fiction that answers the follow-up, return empty issues_found "
        "and a full revised_answer (copy or improve the draft).\n"
        "Never return placeholder text like 'No revised answer provided'.\n"
        "Respond with ONLY valid JSON.\n"
        "JSON keys: issues_found, severity, confidence, revised_answer, quality_score, should_continue.\n\n"
        f"{history_section}"
        f"Latest user message:\n{user_message}\n\n"
        f"Draft answer:\n{draft_answer}\n"
    )


def build_draft_prompt(
    user_message: str,
    evidence: list[WebEvidence],
    *,
    history_block: str = "",
) -> str:
    evidence_block = _evidence_block(evidence)
    history_section = _history_section(history_block)
    return (
        "You are LoopLlama, a careful assistant. Draft a helpful response to the user. "
        "ANTI-HALLUCINATION RULES (mandatory):\n"
        "- For factual claims, use ONLY names, places, businesses, dates, and numbers that appear in the web context below.\n"
        "- If a detail is not in the web context, omit it. A shorter accurate answer beats a longer invented one.\n"
        "- Never invent shops, streets, suburbs, statistics, or events (e.g. do not claim a business exists in a place unless evidence says so).\n"
        "- Mark clearly fictional sections as fiction. Never use fake numbered citations like (1) unless real URLs are included.\n"
        "- If the user is following up on a prior answer, stay consistent with earlier assistant messages unless new evidence overrides them.\n\n"
        f"{history_section}"
        f"Latest user message:\n{user_message}\n\n"
        f"Optional web context:\n{evidence_block}\n"
    )


def build_verify_prompt(
    user_message: str,
    draft_answer: str,
    evidence: list[WebEvidence],
    *,
    loop_index: int,
    phase: str,
    history_block: str = "",
) -> str:
    evidence_block = _evidence_block(evidence)
    harshness = _harshness_block(loop_index, phase)
    history_section = _history_section(history_block)
    return (
        "You are an adversarial verifier. Your job is to BREAK weak answers.\n"
        f"{harshness}\n"
        "Check aggressively for: factual mistakes, invented entities/places/businesses not in web context, "
        "contradictions with prior assistant turns, missing steps, unsafe/confidently wrong claims, unclear wording, fake citations, stale data, "
        "section mixing (fantasy presented as fact), hand-waving, and unanswered sub-questions.\n"
        "Treat every proper noun in factual sections as guilty until you find it in the web context.\n"
        "Be extremely strict. Assume the draft is wrong until proven otherwise.\n"
        "Respond with ONLY valid JSON (no markdown, no prose before or after).\n"
        "JSON keys: issues_found, severity, confidence, revised_answer, quality_score, should_continue.\n"
        "issues_found is an array of objects with: issue_type, description, severity.\n"
        "issue_type must be one of: factual_mistake, contradiction, missing_steps, unsafe_claim, unclear_wording, other.\n"
        "severity must be one of: low, medium, high, critical.\n\n"
        "Scoring rubric (0-1): start at 0.3. Only give 0.92+ if every requirement is met with sources.\n"
        "Only give 0.95+ in confirmation if you would stake your reputation on every sentence.\n"
        "If any serious issue exists, quality_score must be below 0.85 and should_continue=true.\n"
        "Only list issues you can justify from the draft or web context. If the draft fully satisfies "
        "the user request with supported sources, return an empty issues_found array.\n\n"
        f"{history_section}"
        f"Latest user message:\n{user_message}\n\n"
        f"Draft answer:\n{draft_answer}\n\n"
        f"Optional web context:\n{evidence_block}\n"
    )


def build_synthesis_prompt(
    user_message: str,
    evidence: list[WebEvidence],
    *,
    history_block: str = "",
) -> str:
    evidence_block = _evidence_block(evidence)
    history_section = _history_section(history_block)
    return (
        "You are LoopLlama. Write a clear, normal answer for the user using the web evidence below. "
        "Be direct and helpful. Do not ask follow-up questions unless truly necessary. "
        "Integrate relevant facts naturally. Include real source URLs for factual claims. "
        "Never use placeholder citations like (1), (2). "
        "Never mention knowledge cutoff dates.\n"
        "If this is a follow-up, address the latest message while staying consistent with prior turns.\n\n"
        f"{history_section}"
        f"Latest user message:\n{user_message}\n\n"
        f"Web evidence:\n{evidence_block}\n"
    )


def build_mixed_section_prompt(
    user_message: str,
    evidence: list[WebEvidence],
    *,
    history_block: str = "",
) -> str:
    evidence_block = _evidence_block(evidence)
    history_section = _history_section(history_block)
    return (
        "You are LoopLlama. The user asked for multiple sections in one response.\n"
        "Write ALL requested sections with clear headings.\n"
        "Rules:\n"
        "- Fantasy/creative sections: clearly fictional. Include **Storyline** and **Plot summary** "
        "so the reader understands what happens in the story.\n"
        "- Factual sections: use ONLY web evidence. Include real URLs. Omit any detail not supported by evidence.\n"
        "- Public-opinion sections: must discuss attitudes/surveys/polls — never substitute a field-definition essay.\n"
        "- Do not ask follow-up questions. Do not mention knowledge cutoff.\n"
        "- Never use numbered placeholder citations like (1), (2).\n\n"
        f"{history_section}"
        f"Latest user message:\n{user_message}\n\n"
        f"Web evidence:\n{evidence_block}\n"
    )


def build_gatekeeper_prompt(
    user_message: str,
    answer: str,
    evidence: list[WebEvidence],
    min_quality: float,
    *,
    history_block: str = "",
) -> str:
    evidence_block = _evidence_block(evidence)
    history_section = _history_section(history_block)
    return (
        "You are a final gatekeeper. Produce the final user-facing answer.\n"
        "Default behavior: return a clear, normal answer in plain language.\n"
        f"Only add uncertainty language if quality is likely below {min_quality:.2f}.\n"
        "Do not replace a good answer with generic follow-up questions. "
        "Remove fake citations and stale references.\n"
        "For follow-ups, answer the latest message and stay consistent with prior assistant turns.\n\n"
        f"{history_section}"
        f"Latest user message:\n{user_message}\n\n"
        f"Current answer:\n{answer}\n\n"
        f"Optional web context:\n{evidence_block}\n"
    )


def _history_section(history_block: str) -> str:
    if not history_block.strip():
        return ""
    return f"Prior conversation (for context):\n{history_block}\n\n"


def _harshness_block(loop_index: int, phase: str) -> str:
    if phase == "final_confirmation":
        return (
            "PHASE: FINAL CONFIRMATION (world-record strict).\n"
            "This is the last gate before release. Reject unless every section is perfect, sourced, "
            "and free of meta-notes, dict leaks, or field-definition substitutions.\n"
            "Score below 0.99 means failure."
        )
    if phase == "confirmation":
        return (
            "PHASE: CONFIRMATION AUDIT (maximum strict — stricter than any published standard).\n"
            "Re-audit from zero. Reject on ANY factual doubt, missing source, vague quantification, "
            "section bleed, unanswered sub-question, or weak public-opinion framing.\n"
            "A score below 0.95 means failure."
        )
    return (
        "PHASE: IMPROVEMENT AUDIT (maximum strict from loop 1 — no lenient first pass).\n"
        "Treat the draft as guilty until proven perfect. Minor issues are failures.\n"
        "Demand a fully revised_answer that fixes every issue. Score below 0.92 means failure."
    )


def _evidence_block(evidence: list[WebEvidence]) -> str:
    if not evidence:
        return "No web evidence used."
    rows = []
    for idx, item in enumerate(evidence, start=1):
        rows.append(f"{idx}. {item.title} | {item.url}\n{item.snippet}")
    return "\n\n".join(rows)
