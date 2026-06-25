import json
import time
from dataclasses import dataclass, field

from app.core.config import settings
from app.core.schemas import (
    ChatResponse,
    IssueSeverity,
    IssueType,
    LoopIterationLog,
    ReasoningSummary,
    RetrievalMode,
    VerifierIssue,
    VerifierResult,
    WebEvidence,
)
from app.services.answer_postprocess import ensure_urls_in_factual_sections, strip_disallowed_phrases
from app.services.evidence_fallback import build_evidence_fallback_answer, passes_structural_gate
from app.services.evidence_utils import merge_evidence, relevant_evidence_for_message
from app.services.logging_utils import log_iteration
from app.services.prompts import (
    build_draft_prompt,
    build_gatekeeper_prompt,
    build_mixed_section_prompt,
    build_synthesis_prompt,
    build_verify_prompt,
)
from app.services.query_builder import build_search_variants
from app.services.retrieval_policy import decide_retrieval
from app.services.safety import build_cautious_fallback, enforce_uncertainty_guardrails
from app.services.structural_audit import audit_answer, total_structural_penalty


@dataclass
class LoopRunContext:
    answer: str
    quality_score: float
    confidence: float
    issue_categories: set[str]
    quality_deltas: list[float]
    confidence_deltas: list[float]
    stop_reason: str
    evidence: list[WebEvidence]
    web_check_used: bool
    web_check_reason: str
    improvement_loops_run: int = 0
    confirmation_loops_run: int = 0
    confirmation_passes: int = 0
    structural_issues: list[str] = field(default_factory=list)


class LoopController:
    def __init__(self, llm_client, retriever):
        self.llm_client = llm_client
        self.retriever = retriever

    async def run_chat_turn(self, user_message: str, show_reasoning_summary: bool = False) -> ChatResponse:
        retrieval_decision = decide_retrieval(user_message)
        evidence: list[WebEvidence] = []
        if retrieval_decision.should_search:
            evidence = await self._fetch_evidence(user_message)

        run = LoopRunContext(
            answer="",
            quality_score=0.0,
            confidence=0.0,
            issue_categories=set(),
            quality_deltas=[],
            confidence_deltas=[],
            stop_reason="max_loops_reached",
            evidence=evidence,
            web_check_used=retrieval_decision.should_search,
            web_check_reason=retrieval_decision.reason,
        )
        if retrieval_decision.should_search and not evidence:
            run.web_check_reason = f"{run.web_check_reason} (attempted, no evidence returned)"
            evidence = await self._fetch_evidence(user_message, force_variants=True)
            run.evidence = evidence
            if evidence:
                run.web_check_reason = f"{retrieval_decision.reason} (recovered on expanded search)"

        draft_prompt = (
            build_mixed_section_prompt(user_message, evidence)
            if retrieval_decision.mode == RetrievalMode.mixed and evidence
            else build_draft_prompt(user_message, evidence)
        )
        answer = await self.llm_client.chat(settings.draft_model, draft_prompt)
        run.answer = enforce_uncertainty_guardrails(strip_disallowed_phrases(answer))

        stagnation_rounds = 0
        previous_quality = 0.0
        previous_confidence = 0.0
        candidate_ready = False

        for loop_index in range(1, settings.max_self_check_loops + 1):
            verify_result, _ = await self._verify_cycle(
                user_message=user_message,
                run=run,
                evidence=evidence,
                loop_index=loop_index,
                phase="improvement",
            )
            run.improvement_loops_run += 1

            quality_delta = verify_result.quality_score - previous_quality
            confidence_delta = verify_result.confidence - previous_confidence
            run.quality_deltas.append(round(quality_delta, 4))
            run.confidence_deltas.append(round(confidence_delta, 4))

            if abs(quality_delta) < settings.min_quality_improvement_delta:
                stagnation_rounds += 1
            else:
                stagnation_rounds = 0

            run.answer = enforce_uncertainty_guardrails(strip_disallowed_phrases(verify_result.revised_answer))
            run.quality_score = verify_result.quality_score
            run.confidence = verify_result.confidence

            if self._passes_improvement_gate(verify_result):
                candidate_ready = True
                run.stop_reason = "improvement_gate_passed"
                break

            if stagnation_rounds >= settings.stagnation_rounds_limit:
                run.stop_reason = "confidence_or_quality_stagnation"
                break

            previous_quality = run.quality_score
            previous_confidence = run.confidence

        if candidate_ready:
            consecutive_passes = 0
            confirmation_attempts = 0
            while consecutive_passes < settings.confirmation_loops:
                confirmation_attempts += 1
                if confirmation_attempts > settings.max_confirmation_attempts:
                    candidate_ready = False
                    run.confirmation_passes = 0
                    run.stop_reason = "confirmation_attempt_limit_reached"
                    break
                loop_index = run.confirmation_loops_run + 1
                verify_result, _ = await self._verify_cycle(
                    user_message=user_message,
                    run=run,
                    evidence=evidence,
                    loop_index=loop_index,
                    phase="confirmation",
                )
                run.confirmation_loops_run += 1

                run.answer = enforce_uncertainty_guardrails(strip_disallowed_phrases(verify_result.revised_answer))
                run.quality_score = verify_result.quality_score
                run.confidence = verify_result.confidence

                if self._passes_confirmation_gate(verify_result):
                    consecutive_passes += 1
                    run.confirmation_passes = consecutive_passes
                else:
                    consecutive_passes = 0
                    run.confirmation_passes = 0
                    candidate_ready = False
                    run.stop_reason = "confirmation_audit_failed"

            if candidate_ready and run.confirmation_passes >= settings.confirmation_loops:
                run.stop_reason = "confirmation_complete"

        needs_rescue = self._needs_rescue(run, retrieval_decision.should_search)
        if needs_rescue:
            evidence = await self._rescue_with_web_search(user_message, run, evidence, retrieval_decision.mode)
            if run.stop_reason == "rescued_with_web_search":
                candidate_ready = False
                consecutive_passes = 0
                confirmation_attempts = 0
                while consecutive_passes < settings.confirmation_loops:
                    confirmation_attempts += 1
                    if confirmation_attempts > settings.max_confirmation_attempts:
                        run.confirmation_passes = 0
                        run.stop_reason = "confirmation_attempt_limit_reached_after_rescue"
                        break
                    loop_index = run.confirmation_loops_run + 1
                    verify_result, _ = await self._verify_cycle(
                        user_message=user_message,
                        run=run,
                        evidence=evidence,
                        loop_index=loop_index,
                        phase="confirmation",
                    )
                    run.confirmation_loops_run += 1
                    run.answer = enforce_uncertainty_guardrails(strip_disallowed_phrases(verify_result.revised_answer))
                    run.quality_score = verify_result.quality_score
                    run.confidence = verify_result.confidence
                    if self._passes_confirmation_gate(verify_result):
                        consecutive_passes += 1
                        run.confirmation_passes = consecutive_passes
                    else:
                        consecutive_passes = 0
                        run.confirmation_passes = 0
                if run.confirmation_passes >= settings.confirmation_loops:
                    run.stop_reason = "rescued_and_confirmed"

        final_prompt = build_gatekeeper_prompt(user_message, run.answer, evidence, settings.min_quality_score)
        gatekeeper_answer = await self.llm_client.chat(settings.effective_verify_model, final_prompt)
        gatekeeper_answer = enforce_uncertainty_guardrails(strip_disallowed_phrases(gatekeeper_answer))

        final_answer = self._choose_final_answer(
            user_message=user_message,
            run=run,
            gatekeeper_answer=gatekeeper_answer,
        )
        final_answer = self._append_sources(final_answer, evidence, user_message)
        final_answer = strip_disallowed_phrases(final_answer)

        summary = None
        if show_reasoning_summary:
            summary = ReasoningSummary(
                loops_run=run.improvement_loops_run + run.confirmation_loops_run,
                improvement_loops_run=run.improvement_loops_run,
                confirmation_loops_run=run.confirmation_loops_run,
                confirmation_passes=run.confirmation_passes,
                issue_categories_fixed=sorted(run.issue_categories),
                quality_deltas=run.quality_deltas,
                confidence_deltas=run.confidence_deltas,
                stop_reason=run.stop_reason,
                final_quality_score=round(run.quality_score, 4),
                final_confidence=round(run.confidence, 4),
                web_check_used=run.web_check_used,
                web_check_reason=run.web_check_reason,
                sources=[ev.url for ev in evidence],
            )

        return ChatResponse(answer=final_answer, reasoning_summary=summary)

    async def _verify_cycle(
        self,
        user_message: str,
        run: LoopRunContext,
        evidence: list[WebEvidence],
        loop_index: int,
        phase: str,
    ) -> tuple[VerifierResult, float]:
        start = time.perf_counter()
        verify_prompt = build_verify_prompt(
            user_message,
            run.answer,
            evidence,
            loop_index=loop_index,
            phase=phase,
        )
        verify_raw = await self.llm_client.chat(settings.effective_verify_model, verify_prompt)
        verify_result = self._parse_verifier_json(verify_raw, fallback_answer=run.answer)

        if verify_result.quality_score <= 0.5 and self._safe_extract_json(verify_raw) is None:
            retry_prompt = (
                verify_prompt
                + "\n\nIMPORTANT: Your previous response was invalid. Return ONLY one JSON object."
            )
            verify_raw_retry = await self.llm_client.chat(settings.effective_verify_model, retry_prompt)
            verify_result = self._parse_verifier_json(verify_raw_retry, fallback_answer=run.answer)

        verify_result = self._apply_structural_audit(verify_result, verify_result.revised_answer, user_message, run)

        for issue in verify_result.issues_found:
            run.issue_categories.add(issue.issue_type.value)

        elapsed_ms = (time.perf_counter() - start) * 1000
        log_iteration(
            LoopIterationLog(
                loop_index=loop_index,
                phase=phase,
                draft_length=len(run.answer),
                issue_count=len(verify_result.issues_found),
                quality_score=verify_result.quality_score,
                confidence=verify_result.confidence,
                elapsed_ms=elapsed_ms,
            )
        )
        return verify_result, elapsed_ms

    def _needs_rescue(self, run: LoopRunContext, search_required: bool) -> bool:
        if search_required and not run.evidence:
            return True
        return (
            run.quality_score < settings.min_quality_score
            or run.confidence < settings.min_confidence_score
            or run.stop_reason
            in {
                "max_loops_reached",
                "confidence_or_quality_stagnation",
                "confirmation_audit_failed",
                "confirmation_attempt_limit_reached",
            }
        )

    def _apply_structural_audit(
        self,
        verify_result: VerifierResult,
        answer: str,
        user_message: str,
        run: LoopRunContext,
    ) -> VerifierResult:
        structural_issues = audit_answer(answer, user_message)
        if not structural_issues:
            return verify_result

        penalty = total_structural_penalty(structural_issues)
        run.structural_issues = [issue.code for issue in structural_issues]

        merged_issues = list(verify_result.issues_found)
        for issue in structural_issues:
            merged_issues.append(
                VerifierIssue(
                    issue_type=IssueType.other,
                    description=issue.description,
                    severity=IssueSeverity.high,
                )
            )

        adjusted_quality = max(0.0, verify_result.quality_score - penalty)
        adjusted_confidence = max(0.0, verify_result.confidence - (penalty / 2))

        return VerifierResult(
            issues_found=merged_issues,
            severity=IssueSeverity.high if adjusted_quality < settings.min_quality_score else verify_result.severity,
            confidence=adjusted_confidence,
            revised_answer=verify_result.revised_answer,
            quality_score=adjusted_quality,
            should_continue=True,
        )

    def _passes_improvement_gate(self, verify_result: VerifierResult) -> bool:
        return (
            verify_result.quality_score >= settings.min_quality_score
            and verify_result.confidence >= settings.min_confidence_score
            and not verify_result.should_continue
            and verify_result.severity not in {IssueSeverity.high, IssueSeverity.critical}
            and not verify_result.issues_found
        )

    def _passes_confirmation_gate(self, verify_result: VerifierResult) -> bool:
        return (
            verify_result.quality_score >= settings.min_confirmation_quality_score
            and verify_result.confidence >= settings.min_confidence_score
            and not verify_result.should_continue
            and verify_result.severity not in {IssueSeverity.medium, IssueSeverity.high, IssueSeverity.critical}
            and not verify_result.issues_found
        )

    async def _fetch_evidence(self, user_message: str, force_variants: bool = False) -> list[WebEvidence]:
        queries = build_search_variants(user_message) if force_variants else [user_message]
        collected: list[WebEvidence] = []
        for query in queries:
            found = await self._safe_search(query)
            collected = merge_evidence(collected, found)
            if len(collected) >= 3:
                break
        return relevant_evidence_for_message(collected, user_message)

    async def _safe_search(self, query: str) -> list[WebEvidence]:
        try:
            return await self.retriever.search(query)
        except Exception:
            return []

    async def _rescue_with_web_search(
        self,
        user_message: str,
        run: LoopRunContext,
        evidence: list[WebEvidence],
        mode: RetrievalMode,
    ) -> list[WebEvidence]:
        rescue_evidence = await self._fetch_evidence(user_message, force_variants=True)
        rescue_evidence = merge_evidence(evidence, rescue_evidence)
        if not rescue_evidence:
            return evidence

        run.web_check_used = True
        run.web_check_reason = "Rescue search due to low verifier confidence or quality"
        run.evidence = rescue_evidence

        synthesis_prompt = (
            build_mixed_section_prompt(user_message, rescue_evidence)
            if mode == RetrievalMode.mixed
            else build_synthesis_prompt(user_message, rescue_evidence)
        )
        synthesized = await self.llm_client.chat(settings.draft_model, synthesis_prompt)
        synthesized = enforce_uncertainty_guardrails(strip_disallowed_phrases(synthesized))

        if len(synthesized.strip()) >= 80:
            run.answer = synthesized
            run.stop_reason = "rescued_with_web_search"

        return rescue_evidence

    def _choose_final_answer(
        self,
        user_message: str,
        run: LoopRunContext,
        gatekeeper_answer: str,
    ) -> str:
        confirmed = run.stop_reason in {"confirmation_complete", "rescued_and_confirmed"}
        candidates = [run.answer, gatekeeper_answer]

        if confirmed:
            for candidate in candidates:
                cleaned = strip_disallowed_phrases(candidate.strip())
                if self._is_publishable(cleaned, user_message):
                    return cleaned

        for candidate in candidates:
            cleaned = strip_disallowed_phrases(candidate.strip())
            if self._is_publishable(cleaned, user_message) and passes_structural_gate(cleaned, user_message):
                return cleaned

        evidence_answer = build_evidence_fallback_answer(
            user_message=user_message,
            evidence=run.evidence,
            existing_answer=run.answer,
        )
        if evidence_answer and passes_structural_gate(evidence_answer, user_message):
            run.stop_reason = f"{run.stop_reason}_evidence_fallback"
            return evidence_answer

        return build_cautious_fallback(user_message)

    def _is_publishable(self, text: str, user_message: str) -> bool:
        if len(text) < 40:
            return False
        if self._looks_like_json_blob(text):
            return False
        if self._contains_disallowed_final_phrases(text):
            return False
        return True

    def _append_sources(self, answer: str, evidence: list[WebEvidence], user_message: str) -> str:
        relevant = relevant_evidence_for_message(evidence, user_message)
        return ensure_urls_in_factual_sections(answer, relevant)

    def _parse_verifier_json(self, raw_text: str, fallback_answer: str) -> VerifierResult:
        parsed = self._safe_extract_json(raw_text)
        if not parsed:
            return VerifierResult(
                issues_found=[
                    VerifierIssue(
                        issue_type=IssueType.other,
                        description="Verifier failed to return valid JSON.",
                        severity=IssueSeverity.high,
                    )
                ],
                severity=IssueSeverity.high,
                confidence=0.35,
                revised_answer=fallback_answer,
                quality_score=0.45,
                should_continue=True,
            )

        try:
            return VerifierResult.model_validate(parsed)
        except Exception:
            quality = float(parsed.get("quality_score", 0.5))
            return VerifierResult(
                issues_found=[],
                severity=IssueSeverity.medium,
                confidence=float(parsed.get("confidence", min(0.7, quality))),
                revised_answer=str(parsed.get("revised_answer", fallback_answer)),
                quality_score=quality,
                should_continue=bool(parsed.get("should_continue", quality < settings.min_quality_score)),
            )

    @staticmethod
    def _looks_like_json_blob(text: str) -> bool:
        stripped = text.strip()
        return (stripped.startswith("{") and stripped.endswith("}")) or (
            stripped.startswith("[") and stripped.endswith("]")
        )

    @staticmethod
    def _contains_disallowed_final_phrases(text: str) -> bool:
        lowered = text.lower()
        disallowed = [
            "as of my knowledge cutoff",
            "helpful follow-up questions",
            "i am not fully confident this answer is accurate yet",
        ]
        return any(phrase in lowered for phrase in disallowed)

    @staticmethod
    def _safe_extract_json(text: str) -> dict | None:
        text = text.strip()
        if text.startswith("```"):
            text = text.strip("`")
            if "\n" in text:
                text = text.split("\n", 1)[1]
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None
