import re
from dataclasses import dataclass


@dataclass
class StructuralIssue:
    code: str
    description: str
    penalty: float


def audit_answer(answer: str, user_message: str) -> list[StructuralIssue]:
    issues: list[StructuralIssue] = []
    text = answer.strip()
    if not text:
        return [StructuralIssue("empty_answer", "Answer is empty.", 0.5)]

    if re.search(r"\(\d+\)", text) and "http" not in text.lower():
        issues.append(
            StructuralIssue(
                "fake_numbered_citations",
                "Numbered citations like (1) appear without real source URLs.",
                0.2,
            )
        )

    if re.search(r"according to [^.\n]{3,80}\(\d+\)", text, re.IGNORECASE) and "http" not in text.lower():
        issues.append(
            StructuralIssue(
                "unsourced_attribution",
                "Claims attribution to a source but no verifiable link is provided.",
                0.15,
            )
        )

    requested_years = {int(y) for y in re.findall(r"\b(20\d{2})\b", user_message)}
    cited_years = {int(y) for y in re.findall(r"\b(20\d{2})\b", text)}
    if requested_years and cited_years:
        newest_requested = max(requested_years)
        stale_years = [year for year in cited_years if year < newest_requested - 1]
        if stale_years:
            issues.append(
                StructuralIssue(
                    "stale_year_reference",
                    f"Answer cites older years ({stale_years}) while user asked about {newest_requested}.",
                    0.18,
                )
            )

    if re.search(r"as of 20\d{2}", text, re.IGNORECASE) and requested_years:
        issues.append(
            StructuralIssue(
                "dated_disclaimer",
                "Uses dated disclaimer instead of current evidence framing.",
                0.1,
            )
        )

    if re.search(r"further research is needed", text, re.IGNORECASE):
        issues.append(
            StructuralIssue(
                "unresolved_handwave",
                "Answer defers with 'further research is needed' instead of answering.",
                0.12,
            )
        )

    if re.search(r"may vary depending on the source", text, re.IGNORECASE):
        issues.append(
            StructuralIssue(
                "vague_quantification",
                "Uses vague phrasing instead of concrete facts or explicit uncertainty.",
                0.1,
            )
        )

    if re.search(r"as of my knowledge cutoff", text, re.IGNORECASE):
        issues.append(
            StructuralIssue(
                "knowledge_cutoff_disclaimer",
                "Relies on knowledge-cutoff disclaimer instead of grounded current evidence.",
                0.12,
            )
        )

    if re.search(r"\b(nasa\.gov|pew research center|futureoflife\.org|sciencedaily)\b", text, re.IGNORECASE) and "http" not in text.lower():
        issues.append(
            StructuralIssue(
                "generic_source_reference",
                "Mentions source names/domains without specific URLs.",
                0.12,
            )
        )

    return issues


def total_structural_penalty(issues: list[StructuralIssue]) -> float:
    return min(0.6, sum(issue.penalty for issue in issues))
