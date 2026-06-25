import json

import pytest

from app.services.loop_controller import LoopController
from app.services.query_builder import build_search_query, build_search_variants
from app.services.retrieval_policy import decide_retrieval
from app.services.structural_audit import audit_answer
from app.services.web_retrieval import filter_evidence, is_relevant_evidence
from app.core.schemas import WebEvidence


class StubRetriever:
    async def search(self, query: str):
        return [
            WebEvidence(
                title="Artificial intelligence",
                snippet="Artificial intelligence is the simulation of human intelligence processes by machines.",
                url="https://en.wikipedia.org/wiki/Artificial_intelligence",
            )
        ]


class StubLLM:
    def __init__(self, outputs):
        self.outputs = outputs
        self.index = 0

    async def chat(self, model: str, prompt: str) -> str:
        if self.index >= len(self.outputs):
            value = self.outputs[-1]
        else:
            value = self.outputs[self.index]
            self.index += 1
        return value


def pass_verify(score: float = 0.92, confidence: float = 0.9) -> str:
    return json.dumps(
        {
            "issues_found": [],
            "severity": "low",
            "confidence": confidence,
            "revised_answer": "Revised high quality answer with enough detail to be useful.",
            "quality_score": score,
            "should_continue": False,
        }
    )


def confirm_verify(score: float = 0.9, confidence: float = 0.9, revised: str | None = None) -> str:
    return json.dumps(
        {
            "issues_found": [],
            "severity": "low",
            "confidence": confidence,
            "revised_answer": revised or "Confirmed high quality answer with enough detail to be useful.",
            "quality_score": score,
            "should_continue": False,
        }
    )


@pytest.mark.asyncio
async def test_stops_when_quality_threshold_met(monkeypatch):
    outputs = [
        "Draft answer",
        pass_verify(0.92),
        *[confirm_verify(0.9) for _ in range(5)],
        "Final gatekeeper answer with enough detail to be useful.",
    ]
    controller = LoopController(llm_client=StubLLM(outputs), retriever=StubRetriever())

    result = await controller.run_chat_turn("Test prompt", show_reasoning_summary=True)
    assert "Final gatekeeper answer" in result.answer or "Confirmed high quality" in result.answer
    assert result.reasoning_summary is not None
    assert result.reasoning_summary.confirmation_loops_run == 5
    assert result.reasoning_summary.confirmation_passes == 5
    assert result.reasoning_summary.final_quality_score >= 0.88


@pytest.mark.asyncio
async def test_cautious_fallback_when_quality_low():
    outputs = [
        "Draft answer",
        '{"issues_found":[],"severity":"high","confidence":0.4,"revised_answer":"Still weak","quality_score":0.4,"should_continue":true}',
        '{"issues_found":[],"severity":"high","confidence":0.4,"revised_answer":"Still weak","quality_score":0.4,"should_continue":true}',
        '{"issues_found":[],"severity":"high","confidence":0.4,"revised_answer":"Still weak","quality_score":0.4,"should_continue":true}',
        "Artificial intelligence is technology that enables machines to perform tasks that typically require human intelligence.",
        *[
            confirm_verify(
                0.9,
                revised="Artificial intelligence is technology that enables machines to perform tasks that typically require human intelligence.",
            )
            for _ in range(5)
        ],
        "Gatekeeper uncertain with enough detail to be useful for the final response.",
    ]
    controller = LoopController(llm_client=StubLLM(outputs), retriever=StubRetriever())

    result = await controller.run_chat_turn("Hard question", show_reasoning_summary=False)
    assert "not fully confident" not in result.answer
    assert "Artificial intelligence" in result.answer


@pytest.mark.asyncio
async def test_invalid_verifier_json_is_treated_as_failure():
    outputs = [
        "A substantive draft answer that should not pass without valid verifier JSON output.",
        "This is not JSON.",
        "This is still not JSON.",
        "This is still not JSON again.",
        "Rescued answer from web synthesis with enough detail to be useful for the user.",
        *[confirm_verify(0.9) for _ in range(5)],
        "Final gatekeeper answer with enough detail to be useful.",
    ]
    controller = LoopController(llm_client=StubLLM(outputs), retriever=StubRetriever())

    result = await controller.run_chat_turn("What is AI", show_reasoning_summary=True)
    assert result.reasoning_summary is not None
    assert result.reasoning_summary.improvement_loops_run >= 2


def test_build_search_query_expands_ai():
    assert "artificial intelligence" in build_search_query("What is AI").lower()


def test_filters_tld_junk_evidence():
    junk = WebEvidence(
        title=".ai",
        snippet="The .ai domain is a country code top-level domain.",
        url="https://en.wikipedia.org/wiki/.ai",
    )
    good = WebEvidence(
        title="Artificial intelligence",
        snippet="Artificial intelligence is the simulation of human intelligence.",
        url="https://en.wikipedia.org/wiki/Artificial_intelligence",
    )
    query = build_search_query("What is AI")
    assert not is_relevant_evidence(junk, query)
    assert is_relevant_evidence(good, query)
    assert len(filter_evidence([junk, good], query)) == 1


def test_structural_audit_flags_fake_citations():
    answer = "According to NASA (1), Mars had water. A 2019 Pew survey is cited. Further research is needed for 2025 views."
    issues = audit_answer(answer, "What do people think about AI safety in 2025?")
    codes = {issue.code for issue in issues}
    assert "fake_numbered_citations" in codes
    assert "unresolved_handwave" in codes
    assert "stale_year_reference" in codes


def test_structural_audit_flags_knowledge_cutoff_and_generic_sources():
    answer = (
        "As of my knowledge cutoff in 2023, AI safety is debated. "
        "According to NASA.gov and Pew Research Center, opinions vary."
    )
    issues = audit_answer(answer, "What do people think about AI safety in 2025?")
    codes = {issue.code for issue in issues}
    assert "knowledge_cutoff_disclaimer" in codes
    assert "generic_source_reference" in codes


@pytest.mark.asyncio
async def test_unconfirmed_answer_forces_cautious_fallback():
    outputs = [
        "Draft answer",
        pass_verify(0.92),
        # Keep failing confirmation so strict mode must not return a normal answer.
        '{"issues_found":[{"issue_type":"other","description":"still weak","severity":"medium"}],"severity":"medium","confidence":0.7,"revised_answer":"Needs work","quality_score":0.7,"should_continue":true}',
        '{"issues_found":[{"issue_type":"other","description":"still weak","severity":"medium"}],"severity":"medium","confidence":0.7,"revised_answer":"Needs work","quality_score":0.7,"should_continue":true}',
        '{"issues_found":[{"issue_type":"other","description":"still weak","severity":"medium"}],"severity":"medium","confidence":0.7,"revised_answer":"Needs work","quality_score":0.7,"should_continue":true}',
        '{"issues_found":[{"issue_type":"other","description":"still weak","severity":"medium"}],"severity":"medium","confidence":0.7,"revised_answer":"Needs work","quality_score":0.7,"should_continue":true}',
        '{"issues_found":[{"issue_type":"other","description":"still weak","severity":"medium"}],"severity":"medium","confidence":0.7,"revised_answer":"Needs work","quality_score":0.7,"should_continue":true}',
        '{"issues_found":[{"issue_type":"other","description":"still weak","severity":"medium"}],"severity":"medium","confidence":0.7,"revised_answer":"Needs work","quality_score":0.7,"should_continue":true}',
        '{"issues_found":[{"issue_type":"other","description":"still weak","severity":"medium"}],"severity":"medium","confidence":0.7,"revised_answer":"Needs work","quality_score":0.7,"should_continue":true}',
        '{"issues_found":[{"issue_type":"other","description":"still weak","severity":"medium"}],"severity":"medium","confidence":0.7,"revised_answer":"Needs work","quality_score":0.7,"should_continue":true}',
        '{"issues_found":[{"issue_type":"other","description":"still weak","severity":"medium"}],"severity":"medium","confidence":0.7,"revised_answer":"Needs work","quality_score":0.7,"should_continue":true}',
        '{"issues_found":[{"issue_type":"other","description":"still weak","severity":"medium"}],"severity":"medium","confidence":0.7,"revised_answer":"Needs work","quality_score":0.7,"should_continue":true}',
        '{"issues_found":[{"issue_type":"other","description":"still weak","severity":"medium"}],"severity":"medium","confidence":0.7,"revised_answer":"Needs work","quality_score":0.7,"should_continue":true}',
        '{"issues_found":[{"issue_type":"other","description":"still weak","severity":"medium"}],"severity":"medium","confidence":0.7,"revised_answer":"Needs work","quality_score":0.7,"should_continue":true}',
        '{"issues_found":[{"issue_type":"other","description":"still weak","severity":"medium"}],"severity":"medium","confidence":0.7,"revised_answer":"Needs work","quality_score":0.7,"should_continue":true}',
        "fallback gatekeeper answer",
    ]
    controller = LoopController(llm_client=StubLLM(outputs), retriever=StubRetriever())
    result = await controller.run_chat_turn("Hard unconfirmed question", show_reasoning_summary=True)
    assert "not fully confident" not in result.answer.lower()
    assert "confidence status" not in result.answer.lower()
    assert result.reasoning_summary is not None
    assert "confirmation_attempt_limit_reached" in result.reasoning_summary.stop_reason


def test_mixed_prompt_enables_retrieval():
    decision = decide_retrieval(
        "Part 1 write a fantasy story. Part 2 explain scientists views on Mars habitability."
    )
    assert decision.should_search is True
    assert decision.mode.value == "mixed"


def test_build_search_variants_for_mixed_prompt():
    variants = build_search_variants(
        "Write fantasy about dragons on Mars, then explain scientists views on Mars habitability and what people think about AI safety in 2025 with references."
    )
    joined = " | ".join(variants).lower()
    assert "mars habitability current scientific consensus" in joined
    assert "ai safety public opinion 2025 survey" in joined


@pytest.mark.asyncio
async def test_web_check_marked_used_when_search_attempted_but_empty():
    class EmptyRetriever:
        async def search(self, query: str):
            return []

    outputs = [
        "Draft answer that is long enough to be considered provisional if needed.",
        '{"issues_found":[{"issue_type":"other","description":"still weak","severity":"medium"}],"severity":"medium","confidence":0.6,"revised_answer":"Needs work but includes structure and detail for provisional handling.","quality_score":0.6,"should_continue":true}',
        '{"issues_found":[{"issue_type":"other","description":"still weak","severity":"medium"}],"severity":"medium","confidence":0.6,"revised_answer":"Needs work but includes structure and detail for provisional handling.","quality_score":0.6,"should_continue":true}',
        '{"issues_found":[{"issue_type":"other","description":"still weak","severity":"medium"}],"severity":"medium","confidence":0.6,"revised_answer":"Needs work but includes structure and detail for provisional handling.","quality_score":0.6,"should_continue":true}',
        "Gatekeeper output",
    ]
    controller = LoopController(llm_client=StubLLM(outputs), retriever=EmptyRetriever())
    result = await controller.run_chat_turn(
        "Write a fantasy story about dragons on Mars, then explain scientists' views on Mars habitability.",
        show_reasoning_summary=True,
    )
    assert result.reasoning_summary is not None
    assert result.reasoning_summary.web_check_used is True
    assert "attempted" in result.reasoning_summary.web_check_reason


@pytest.mark.asyncio
async def test_disallowed_phrase_not_returned_as_final_answer():
    outputs = [
        "Draft answer",
        pass_verify(0.92),
        # Force failed confirmation path
        '{"issues_found":[{"issue_type":"other","description":"still weak","severity":"medium"}],"severity":"medium","confidence":0.7,"revised_answer":"As of my knowledge cutoff in 2023, details may vary.","quality_score":0.7,"should_continue":true}',
        '{"issues_found":[{"issue_type":"other","description":"still weak","severity":"medium"}],"severity":"medium","confidence":0.7,"revised_answer":"As of my knowledge cutoff in 2023, details may vary.","quality_score":0.7,"should_continue":true}',
        '{"issues_found":[{"issue_type":"other","description":"still weak","severity":"medium"}],"severity":"medium","confidence":0.7,"revised_answer":"As of my knowledge cutoff in 2023, details may vary.","quality_score":0.7,"should_continue":true}',
        '{"issues_found":[{"issue_type":"other","description":"still weak","severity":"medium"}],"severity":"medium","confidence":0.7,"revised_answer":"As of my knowledge cutoff in 2023, details may vary.","quality_score":0.7,"should_continue":true}',
        '{"issues_found":[{"issue_type":"other","description":"still weak","severity":"medium"}],"severity":"medium","confidence":0.7,"revised_answer":"As of my knowledge cutoff in 2023, details may vary.","quality_score":0.7,"should_continue":true}',
        '{"issues_found":[{"issue_type":"other","description":"still weak","severity":"medium"}],"severity":"medium","confidence":0.7,"revised_answer":"As of my knowledge cutoff in 2023, details may vary.","quality_score":0.7,"should_continue":true}',
        '{"issues_found":[{"issue_type":"other","description":"still weak","severity":"medium"}],"severity":"medium","confidence":0.7,"revised_answer":"As of my knowledge cutoff in 2023, details may vary.","quality_score":0.7,"should_continue":true}',
        '{"issues_found":[{"issue_type":"other","description":"still weak","severity":"medium"}],"severity":"medium","confidence":0.7,"revised_answer":"As of my knowledge cutoff in 2023, details may vary.","quality_score":0.7,"should_continue":true}',
        '{"issues_found":[{"issue_type":"other","description":"still weak","severity":"medium"}],"severity":"medium","confidence":0.7,"revised_answer":"As of my knowledge cutoff in 2023, details may vary.","quality_score":0.7,"should_continue":true}',
        '{"issues_found":[{"issue_type":"other","description":"still weak","severity":"medium"}],"severity":"medium","confidence":0.7,"revised_answer":"As of my knowledge cutoff in 2023, details may vary.","quality_score":0.7,"should_continue":true}',
        '{"issues_found":[{"issue_type":"other","description":"still weak","severity":"medium"}],"severity":"medium","confidence":0.7,"revised_answer":"As of my knowledge cutoff in 2023, details may vary.","quality_score":0.7,"should_continue":true}',
        '{"issues_found":[{"issue_type":"other","description":"still weak","severity":"medium"}],"severity":"medium","confidence":0.7,"revised_answer":"As of my knowledge cutoff in 2023, details may vary.","quality_score":0.7,"should_continue":true}',
        '{"issues_found":[{"issue_type":"other","description":"still weak","severity":"medium"}],"severity":"medium","confidence":0.7,"revised_answer":"As of my knowledge cutoff in 2023, details may vary.","quality_score":0.7,"should_continue":true}',
        "Direct clean gatekeeper answer that avoids prohibited phrasing.",
    ]
    controller = LoopController(llm_client=StubLLM(outputs), retriever=StubRetriever())
    result = await controller.run_chat_turn("Hard unconfirmed question", show_reasoning_summary=False)
    assert "knowledge cutoff" not in result.answer.lower()
