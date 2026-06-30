from app.core.schemas import WebEvidence
from app.services.evidence_grounding import audit_evidence_grounding, find_ungrounded_entities
from app.services.requirement_validator import passes_deterministic_gate


def test_invented_business_in_suburb_is_blocked():
    evidence = [
        WebEvidence(
            title="Hornsby, New South Wales",
            snippet="Hornsby is a suburb on the Upper North Shore of Sydney in New South Wales, Australia.",
            url="https://en.wikipedia.org/wiki/Hornsby,_New_South_Wales",
        )
    ]
    prompt = "What shops are in Hornsby?"
    answer = (
        "**Hornsby (Evidence-Based)**\n"
        "Messina gelato has a store in Hornsby near the station.\n"
        "Source: https://en.wikipedia.org/wiki/Hornsby,_New_South_Wales"
    )
    ungrounded = find_ungrounded_entities(answer, prompt, evidence)
    assert "Messina" in ungrounded
    issues = audit_evidence_grounding(answer, prompt, evidence)
    assert any(issue.code == "ungrounded_entity_claim" for issue in issues)
    assert not passes_deterministic_gate(answer, prompt, evidence)


def test_evidence_backed_place_is_allowed():
    evidence = [
        WebEvidence(
            title="Hornsby, New South Wales",
            snippet="Hornsby is a suburb on the Upper North Shore of Sydney in New South Wales, Australia.",
            url="https://en.wikipedia.org/wiki/Hornsby,_New_South_Wales",
        )
    ]
    prompt = "Tell me about Hornsby"
    answer = (
        "**Hornsby (Evidence-Based)**\n"
        "Hornsby is a suburb on the Upper North Shore of Sydney.\n"
        "Source: https://en.wikipedia.org/wiki/Hornsby,_New_South_Wales"
    )
    assert find_ungrounded_entities(answer, prompt, evidence) == []
    assert passes_deterministic_gate(answer, prompt, evidence)
