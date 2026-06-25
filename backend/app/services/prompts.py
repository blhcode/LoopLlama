from app.core.schemas import WebEvidence


def build_draft_prompt(user_message: str, evidence: list[WebEvidence]) -> str:
    evidence_block = _evidence_block(evidence)
    return (
        "You are LoopLlama, a careful assistant. Draft a helpful response to the user. "
        "Do not overstate certainty. If uncertain, say so clearly and suggest next steps. "
        "Never use fake numbered citations like (1) unless real URLs are included.\n\n"
        f"User message:\n{user_message}\n\n"
        f"Optional web context:\n{evidence_block}\n"
    )


def build_verify_prompt(
    user_message: str,
    draft_answer: str,
    evidence: list[WebEvidence],
    *,
    loop_index: int,
    phase: str,
) -> str:
    evidence_block = _evidence_block(evidence)
    harshness = _harshness_block(loop_index, phase)
    return (
        "You are an adversarial verifier. Your job is to BREAK weak answers.\n"
        f"{harshness}\n"
        "Check aggressively for: factual mistakes, contradictions, missing steps, "
        "unsafe/confidently wrong claims, unclear wording, fake citations, stale data, "
        "section mixing (fantasy presented as fact), hand-waving, and unanswered sub-questions.\n"
        "Be extremely strict. Assume the draft is wrong until proven otherwise.\n"
        "Respond with ONLY valid JSON (no markdown, no prose before or after).\n"
        "JSON keys: issues_found, severity, confidence, revised_answer, quality_score, should_continue.\n"
        "issues_found is an array of objects with: issue_type, description, severity.\n"
        "issue_type must be one of: factual_mistake, contradiction, missing_steps, unsafe_claim, unclear_wording, other.\n"
        "severity must be one of: low, medium, high, critical.\n\n"
        "Scoring rubric (0-1): start skeptical. Only give 0.9+ if every requirement is met.\n"
        "If any serious issue exists, quality_score must be below 0.85 and should_continue=true.\n\n"
        f"User message:\n{user_message}\n\n"
        f"Draft answer:\n{draft_answer}\n\n"
        f"Optional web context:\n{evidence_block}\n"
    )


def build_synthesis_prompt(user_message: str, evidence: list[WebEvidence]) -> str:
    evidence_block = _evidence_block(evidence)
    return (
        "You are LoopLlama. Write a clear, normal answer for the user using the web evidence below. "
        "Be direct and helpful. Do not ask follow-up questions unless truly necessary. "
        "Integrate relevant facts naturally. Include real source URLs for factual claims. "
        "Never use placeholder citations like (1), (2). "
        "Never mention knowledge cutoff dates.\n\n"
        f"User message:\n{user_message}\n\n"
        f"Web evidence:\n{evidence_block}\n"
    )


def build_mixed_section_prompt(user_message: str, evidence: list[WebEvidence]) -> str:
    evidence_block = _evidence_block(evidence)
    return (
        "You are LoopLlama. The user asked for multiple sections in one response.\n"
        "Write ALL requested sections with clear headings.\n"
        "Rules:\n"
        "- Fantasy/creative sections: clearly fictional, no fake citations.\n"
        "- Factual sections: use web evidence and include real URLs inline or in Sources.\n"
        "- Public-opinion sections: use recent survey/report evidence when available.\n"
        "- Do not ask follow-up questions. Do not mention knowledge cutoff.\n"
        "- Never use numbered placeholder citations like (1), (2).\n\n"
        f"User message:\n{user_message}\n\n"
        f"Web evidence:\n{evidence_block}\n"
    )


def build_gatekeeper_prompt(user_message: str, answer: str, evidence: list[WebEvidence], min_quality: float) -> str:
    evidence_block = _evidence_block(evidence)
    return (
        "You are a final gatekeeper. Produce the final user-facing answer.\n"
        "Default behavior: return a clear, normal answer in plain language.\n"
        f"Only add uncertainty language if quality is likely below {min_quality:.2f}.\n"
        "Do not replace a good answer with generic follow-up questions. "
        "Remove fake citations and stale references.\n\n"
        f"User message:\n{user_message}\n\n"
        f"Current answer:\n{answer}\n\n"
        f"Optional web context:\n{evidence_block}\n"
    )


def _harshness_block(loop_index: int, phase: str) -> str:
    if phase == "confirmation":
        return (
            "PHASE: CONFIRMATION AUDIT (ultra harsh).\n"
            "This answer already passed once. Re-check from scratch with maximum skepticism.\n"
            "Reject if ANY doubt remains about correctness, sourcing, or completeness."
        )
    if loop_index >= 3:
        return (
            "PHASE: IMPROVEMENT AUDIT (extreme harsh).\n"
            "Treat minor issues as failures. Demand concrete fixes in revised_answer."
        )
    if loop_index >= 2:
        return (
            "PHASE: IMPROVEMENT AUDIT (very harsh).\n"
            "Penalize vague wording, missing labels, and weak evidence."
        )
    return "PHASE: IMPROVEMENT AUDIT (harsh)."


def _evidence_block(evidence: list[WebEvidence]) -> str:
    if not evidence:
        return "No web evidence used."
    rows = []
    for idx, item in enumerate(evidence, start=1):
        rows.append(f"{idx}. {item.title} | {item.url}\n{item.snippet}")
    return "\n\n".join(rows)
