import json
import logging
import time
from dataclasses import dataclass, field

from app.core.config import settings
from app.core.schemas import (
    ChatMessage,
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
from app.services.conversation import build_retrieval_query, format_history_block, trim_history
from app.services.answer_postprocess import ensure_urls_in_factual_sections, strip_disallowed_phrases
from app.services.answer_sanitize import is_verifier_metadata_leak, looks_like_json_blob, strip_verifier_leaks
from app.services.evidence_fallback import build_evidence_fallback_answer, passes_structural_gate
from app.services.evidence_utils import merge_evidence, relevant_evidence_for_message
from app.services.logging_utils import configure_logging, log_iteration
from app.services.prompts import (
    build_creative_draft_prompt,
    build_creative_verify_prompt,
    build_draft_prompt,
    build_gatekeeper_prompt,
    build_mixed_section_prompt,
    build_synthesis_prompt,
    build_verify_prompt,
)
from app.services.query_builder import build_search_variants
from app.services.section_retrieval import build_section_queries
from app.services.retrieval_policy import decide_retrieval_for_turn
from app.services.safety import build_cautious_fallback, enforce_uncertainty_guardrails
from app.services.requirement_validator import (
    passes_deterministic_gate,
    total_requirement_penalty,
    validate_answer_requirements,
)
from app.services.opinion_retrieval import fetch_public_opinion_evidence
from app.services.strict_synthesis import build_strict_mixed_answer
from app.services.structural_audit import audit_answer, total_structural_penalty

configure_logging()
logger = logging.getLogger("loopllama")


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
    final_confirmation_loops_run: int = 0
    final_confirmation_passes: int = 0
    structural_issues: list[str] = field(default_factory=list)
    history_block: str = ""
    retrieval_query: str = ""
    mode: RetrievalMode = RetrievalMode.opinion


@dataclass(frozen=True)
class LoopBudget:
    max_improvement: int
    confirmation: int
    final_confirmation: int
    max_confirmation_attempts: int
    max_final_attempts: int
    skip_gatekeeper: bool


class LoopController:
    def __init__(self, llm_client, retriever):
        self.llm_client = llm_client
        self.retriever = retriever

    async def run_chat_turn(
        self,
        user_message: str,
        show_reasoning_summary: bool = False,
        history: list[ChatMessage] | None = None,
    ) -> ChatResponse:
        logger.info("Chat turn started (%d chars, history=%d)", len(user_message), len(history or []))
        prior = trim_history(history or [])
        history_block = format_history_block(prior)
        retrieval_query = build_retrieval_query(user_message, prior)
        retrieval_decision = decide_retrieval_for_turn(user_message, prior)
        evidence: list[WebEvidence] = []
        if retrieval_decision.should_search:
            evidence = await self._fetch_evidence(retrieval_query)
            if self._needs_public_opinion(retrieval_query):
                evidence = merge_evidence(evidence, await fetch_public_opinion_evidence())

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
            history_block=history_block,
            retrieval_query=retrieval_query,
            mode=retrieval_decision.mode,
        )
        if retrieval_decision.should_search and not evidence:
            run.web_check_reason = f"{run.web_check_reason} (attempted, no evidence returned)"
            evidence = await self._fetch_evidence(retrieval_query, force_variants=True)
            run.evidence = evidence
            if evidence:
                run.web_check_reason = f"{retrieval_decision.reason} (recovered on expanded search)"

        if retrieval_decision.mode == RetrievalMode.creative_fantasy:
            draft_prompt = build_creative_draft_prompt(user_message, history_block=history_block)
        elif retrieval_decision.mode == RetrievalMode.mixed and evidence:
            draft_prompt = build_mixed_section_prompt(user_message, evidence, history_block=history_block)
        else:
            draft_prompt = build_draft_prompt(user_message, evidence, history_block=history_block)
        answer = await self.llm_client.chat(settings.draft_model, draft_prompt)
        run.answer = enforce_uncertainty_guardrails(strip_disallowed_phrases(answer))
        run.answer = self._coerce_to_deterministic_pass(
            run.answer,
            user_message=user_message,
            evidence=evidence,
            mode=retrieval_decision.mode,
        )

        budget = self._loop_budget(retrieval_decision.mode)
        stagnation_rounds = 0
        previous_quality = 0.0
        previous_confidence = 0.0
        candidate_ready = False

        for loop_index in range(1, budget.max_improvement + 1):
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

            run.answer = self._apply_safe_answer_update(
                verify_result,
                run=run,
                user_message=user_message,
                evidence=evidence,
                mode=retrieval_decision.mode,
            )
            run.quality_score = verify_result.quality_score
            run.confidence = verify_result.confidence

            if self._passes_improvement_gate(
                verify_result, run.answer, user_message, evidence, mode=retrieval_decision.mode
            ):
                candidate_ready = True
                run.stop_reason = "improvement_gate_passed"
                break

            if stagnation_rounds >= settings.stagnation_rounds_limit:
                run.stop_reason = "confidence_or_quality_stagnation"
                break

            previous_quality = run.quality_score
            previous_confidence = run.confidence

        grounded_ready = passes_deterministic_gate(run.answer, user_message, evidence)
        if candidate_ready or grounded_ready:
            run.confirmation_passes = await self._run_confirmation_block(
                user_message=user_message,
                run=run,
                evidence=evidence,
                mode=retrieval_decision.mode,
                required_passes=budget.confirmation,
                max_attempts=budget.max_confirmation_attempts,
                phase="confirmation",
                min_quality=settings.min_confirmation_quality_score,
            )
            if run.confirmation_passes >= budget.confirmation:
                run.stop_reason = "confirmation_complete"
                run.final_confirmation_passes = await self._run_confirmation_block(
                    user_message=user_message,
                    run=run,
                    evidence=evidence,
                    mode=retrieval_decision.mode,
                    required_passes=budget.final_confirmation,
                    max_attempts=budget.max_final_attempts,
                    phase="final_confirmation",
                    min_quality=settings.min_final_confirmation_quality_score,
                )
                if run.final_confirmation_passes >= budget.final_confirmation:
                    run.stop_reason = "final_confirmation_complete"
                else:
                    run.stop_reason = "final_confirmation_attempt_limit_reached"
            else:
                candidate_ready = False
                if run.stop_reason == "improvement_gate_passed":
                    run.stop_reason = "confirmation_attempt_limit_reached"
                elif grounded_ready:
                    run.stop_reason = "confirmation_attempt_limit_reached"

        needs_rescue = self._needs_rescue(run, retrieval_decision.should_search, user_message)
        if needs_rescue:
            evidence = await self._rescue_with_web_search(user_message, run, evidence, retrieval_decision.mode)
            if run.stop_reason == "rescued_with_web_search":
                run.confirmation_passes = await self._run_confirmation_block(
                    user_message=user_message,
                    run=run,
                    evidence=evidence,
                    mode=retrieval_decision.mode,
                    required_passes=budget.confirmation,
                    max_attempts=budget.max_confirmation_attempts,
                    phase="confirmation",
                    min_quality=settings.min_confirmation_quality_score,
                )
                if run.confirmation_passes >= budget.confirmation:
                    run.final_confirmation_passes = await self._run_confirmation_block(
                        user_message=user_message,
                        run=run,
                        evidence=evidence,
                        mode=retrieval_decision.mode,
                        required_passes=budget.final_confirmation,
                        max_attempts=budget.max_final_attempts,
                        phase="final_confirmation",
                        min_quality=settings.min_final_confirmation_quality_score,
                    )
                    if run.final_confirmation_passes >= budget.final_confirmation:
                        run.stop_reason = "rescued_and_final_confirmed"
                    else:
                        run.stop_reason = "confirmation_attempt_limit_reached_after_rescue"
                else:
                    run.stop_reason = "confirmation_attempt_limit_reached_after_rescue"

        gatekeeper_answer = run.answer
        if not budget.skip_gatekeeper:
            final_prompt = build_gatekeeper_prompt(
                user_message,
                run.answer,
                evidence,
                settings.min_quality_score,
                history_block=run.history_block,
            )
            gatekeeper_answer = await self.llm_client.chat(settings.effective_verify_model, final_prompt)
            gatekeeper_answer = enforce_uncertainty_guardrails(
                strip_verifier_leaks(strip_disallowed_phrases(gatekeeper_answer))
            )
            if is_verifier_metadata_leak(gatekeeper_answer) or not gatekeeper_answer.strip():
                gatekeeper_answer = run.answer

        final_answer = self._choose_final_answer(
            user_message=user_message,
            run=run,
            gatekeeper_answer=gatekeeper_answer,
        )
        final_answer = self._append_sources(final_answer, evidence, user_message, retrieval_decision.mode)
        final_answer = strip_verifier_leaks(strip_disallowed_phrases(final_answer))
        if is_verifier_metadata_leak(final_answer) and run.mode != RetrievalMode.creative_fantasy:
            strict = build_strict_mixed_answer(user_message, evidence, existing_answer=run.answer)
            if strict and not is_verifier_metadata_leak(strict):
                final_answer = strict

        summary = None
        if show_reasoning_summary:
            summary = ReasoningSummary(
                loops_run=run.improvement_loops_run + run.confirmation_loops_run + run.final_confirmation_loops_run,
                improvement_loops_run=run.improvement_loops_run,
                confirmation_loops_run=run.confirmation_loops_run,
                confirmation_passes=run.confirmation_passes,
                final_confirmation_loops_run=run.final_confirmation_loops_run,
                final_confirmation_passes=run.final_confirmation_passes,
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
        if run.mode == RetrievalMode.creative_fantasy:
            verify_prompt = build_creative_verify_prompt(
                user_message,
                run.answer,
                loop_index=loop_index,
                phase=phase,
                history_block=run.history_block,
            )
        else:
            verify_prompt = build_verify_prompt(
                user_message,
                run.answer,
                evidence,
                loop_index=loop_index,
                phase=phase,
                history_block=run.history_block,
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

        verify_result = self._apply_deterministic_audit(
            verify_result, run.answer, user_message, run, evidence, mode=run.mode
        )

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

    async def _run_confirmation_block(
        self,
        *,
        user_message: str,
        run: LoopRunContext,
        evidence: list[WebEvidence],
        mode: RetrievalMode,
        required_passes: int,
        max_attempts: int,
        phase: str,
        min_quality: float,
    ) -> int:
        if required_passes <= 0:
            return 0

        consecutive_passes = 0
        attempts = 0
        while consecutive_passes < required_passes:
            attempts += 1
            if attempts > max_attempts:
                return 0

            loop_index = (
                run.confirmation_loops_run + run.final_confirmation_loops_run + 1
            )
            verify_result, _ = await self._verify_cycle(
                user_message=user_message,
                run=run,
                evidence=evidence,
                loop_index=loop_index,
                phase=phase,
            )
            if phase == "final_confirmation":
                run.final_confirmation_loops_run += 1
            else:
                run.confirmation_loops_run += 1

            grounded_before = passes_deterministic_gate(run.answer, user_message, evidence)
            if not grounded_before:
                run.answer = self._apply_safe_answer_update(
                    verify_result,
                    run=run,
                    user_message=user_message,
                    evidence=evidence,
                    mode=mode,
                )
            run.quality_score = verify_result.quality_score
            run.confidence = verify_result.confidence

            if self._passes_confirmation_gate(
                verify_result,
                run.answer,
                user_message,
                evidence=evidence,
                min_quality=min_quality,
                mode=mode,
            ):
                consecutive_passes += 1
            else:
                consecutive_passes = 0

        return consecutive_passes

    def _apply_safe_answer_update(
        self,
        verify_result: VerifierResult,
        *,
        run: LoopRunContext,
        user_message: str,
        evidence: list[WebEvidence],
        mode: RetrievalMode,
    ) -> str:
        revised = strip_verifier_leaks(
            enforce_uncertainty_guardrails(strip_disallowed_phrases(verify_result.revised_answer))
        )
        if is_verifier_metadata_leak(revised) or looks_like_json_blob(revised) or len(revised.strip()) < 40:
            revised = run.answer

        return self._coerce_to_deterministic_pass(
            revised,
            user_message=user_message,
            evidence=evidence,
            mode=mode,
        )

    def _needs_rescue(self, run: LoopRunContext, search_required: bool, user_message: str) -> bool:
        if run.mode == RetrievalMode.creative_fantasy:
            return False
        if run.stop_reason in {
            "final_confirmation_complete",
            "confirmation_complete",
            "rescued_and_final_confirmed",
        }:
            return False
        if search_required and not run.evidence:
            return True
        if passes_deterministic_gate(run.answer, user_message, run.evidence):
            return False
        return (
            run.quality_score < settings.min_quality_score
            or run.confidence < settings.min_confidence_score
            or run.stop_reason
            in {
                "max_loops_reached",
                "confidence_or_quality_stagnation",
                "confirmation_audit_failed",
                "confirmation_attempt_limit_reached",
                "final_confirmation_attempt_limit_reached",
            }
        )

    def _apply_deterministic_audit(
        self,
        verify_result: VerifierResult,
        answer: str,
        user_message: str,
        run: LoopRunContext,
        evidence: list[WebEvidence],
        mode: RetrievalMode,
    ) -> VerifierResult:
        if mode == RetrievalMode.creative_fantasy:
            return verify_result

        structural_issues = audit_answer(answer, user_message)
        requirement_issues = validate_answer_requirements(answer, user_message, evidence)
        all_issues = structural_issues + requirement_issues
        if not all_issues:
            return verify_result

        penalty = max(total_structural_penalty(structural_issues), total_requirement_penalty(requirement_issues))
        run.structural_issues = [issue.code for issue in all_issues]

        merged_issues = list(verify_result.issues_found)
        for issue in all_issues:
            merged_issues.append(
                VerifierIssue(
                    issue_type=IssueType.other,
                    description=issue.description,
                    severity=IssueSeverity.high,
                )
            )

        adjusted_quality = max(0.0, min(verify_result.quality_score, 0.55) - penalty)
        adjusted_confidence = max(0.0, min(verify_result.confidence, 0.55) - (penalty / 2))

        return VerifierResult(
            issues_found=merged_issues,
            severity=IssueSeverity.high,
            confidence=adjusted_confidence,
            revised_answer=verify_result.revised_answer,
            quality_score=adjusted_quality,
            should_continue=True,
        )

    def _coerce_to_deterministic_pass(
        self,
        answer: str,
        *,
        user_message: str,
        evidence: list[WebEvidence],
        mode: RetrievalMode,
    ) -> str:
        if mode == RetrievalMode.creative_fantasy:
            cleaned = strip_verifier_leaks(strip_disallowed_phrases(answer))
            if is_verifier_metadata_leak(cleaned) or len(cleaned.strip()) < 40:
                return answer
            return cleaned

        if passes_deterministic_gate(answer, user_message, evidence):
            return answer

        if mode == RetrievalMode.mixed and evidence:
            strict = build_strict_mixed_answer(user_message, evidence, existing_answer=answer)
            if strict and passes_deterministic_gate(strict, user_message, evidence):
                return strict

        fallback = build_evidence_fallback_answer(
            user_message=user_message,
            evidence=evidence,
            existing_answer=answer,
        )
        if fallback and passes_deterministic_gate(fallback, user_message, evidence):
            return fallback

        return answer

    def _passes_improvement_gate(
        self,
        verify_result: VerifierResult,
        answer: str,
        user_message: str,
        evidence: list[WebEvidence],
        *,
        mode: RetrievalMode,
    ) -> bool:
        if mode == RetrievalMode.creative_fantasy:
            return (
                self._is_publishable(answer, user_message)
                and not is_verifier_metadata_leak(answer)
                and not verify_result.should_continue
                and verify_result.severity not in {IssueSeverity.high, IssueSeverity.critical}
            )

        if not passes_deterministic_gate(answer, user_message, evidence):
            return False
        return (
            verify_result.quality_score >= settings.min_quality_score
            and verify_result.confidence >= settings.min_confidence_score
            and not verify_result.should_continue
            and verify_result.severity not in {IssueSeverity.high, IssueSeverity.critical}
            and not verify_result.issues_found
        )

    def _passes_confirmation_gate(
        self,
        verify_result: VerifierResult,
        answer: str,
        user_message: str,
        *,
        evidence: list[WebEvidence],
        min_quality: float | None = None,
        mode: RetrievalMode = RetrievalMode.opinion,
    ) -> bool:
        """Confirmation passes when code-law gates pass — not when the 8b verifier self-rates high."""
        if mode == RetrievalMode.creative_fantasy:
            return self._is_publishable(answer, user_message) and not is_verifier_metadata_leak(answer)

        if not passes_deterministic_gate(answer, user_message, evidence):
            return False
        if is_verifier_metadata_leak(answer):
            return False
        if not self._is_publishable(answer, user_message):
            return False
        return True

    def _code_law_authoritative_pass(
        self,
        verify_result: VerifierResult,
        answer: str,
        user_message: str,
        evidence: list[WebEvidence],
    ) -> bool:
        if not passes_deterministic_gate(answer, user_message, evidence):
            return False
        if is_verifier_metadata_leak(answer):
            return False
        blocking = [
            issue
            for issue in verify_result.issues_found
            if issue.severity in {IssueSeverity.critical, IssueSeverity.high}
            and "invalid JSON" not in issue.description
            and "Verifier failed" not in issue.description
            and not issue.description.startswith(
                ("Answer contains", "Factual answer names", "Public-belief", "Mixed prompt")
            )
        ]
        return len(blocking) == 0

    @staticmethod
    def _needs_public_opinion(user_message: str) -> bool:
        lower = user_message.lower()
        return any(
            p in lower
            for p in [
                "public belief",
                "public beliefs",
                "public opinion",
                "what people think",
                "most people think",
                "what most people",
                "2025",
                "ai safety",
            ]
        )

    @staticmethod
    def _loop_budget(mode: RetrievalMode) -> LoopBudget:
        if mode == RetrievalMode.creative_fantasy:
            return LoopBudget(
                max_improvement=min(settings.max_self_check_loops, 3),
                confirmation=min(settings.confirmation_loops, 3),
                final_confirmation=min(settings.final_confirmation_loops, 2),
                max_confirmation_attempts=min(settings.max_confirmation_attempts, 12),
                max_final_attempts=min(settings.max_final_confirmation_attempts, 8),
                skip_gatekeeper=False,
            )
        return LoopBudget(
            max_improvement=settings.max_self_check_loops,
            confirmation=settings.confirmation_loops,
            final_confirmation=settings.final_confirmation_loops,
            max_confirmation_attempts=settings.max_confirmation_attempts,
            max_final_attempts=settings.max_final_confirmation_attempts,
            skip_gatekeeper=False,
        )

    async def _fetch_evidence(self, user_message: str, force_variants: bool = False) -> list[WebEvidence]:
        section_map = build_section_queries(user_message)
        use_sections = force_variants or bool(section_map.get("mars") or section_map.get("public_opinion"))

        queries: list[str] = []
        if use_sections:
            for key in ("mars", "public_opinion", "general"):
                queries.extend(section_map.get(key, []))
        elif force_variants:
            queries = build_search_variants(user_message)
        else:
            queries = [user_message]

        collected: list[WebEvidence] = []
        for query in queries:
            found = await self._safe_search(query)
            collected = merge_evidence(collected, found, max_items=10)
            if len(collected) >= 8:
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
        rescue_evidence = await self._fetch_evidence(run.retrieval_query or user_message, force_variants=True)
        if self._needs_public_opinion(run.retrieval_query or user_message):
            rescue_evidence = merge_evidence(rescue_evidence, await fetch_public_opinion_evidence())
        rescue_evidence = merge_evidence(evidence, rescue_evidence)
        if not rescue_evidence:
            return evidence

        run.web_check_used = True
        run.web_check_reason = "Rescue search due to low verifier confidence or quality"
        run.evidence = rescue_evidence

        synthesis_prompt = (
            build_mixed_section_prompt(
                user_message, rescue_evidence, history_block=run.history_block
            )
            if mode == RetrievalMode.mixed
            else build_synthesis_prompt(
                user_message, rescue_evidence, history_block=run.history_block
            )
        )
        synthesized = await self.llm_client.chat(settings.draft_model, synthesis_prompt)
        synthesized = enforce_uncertainty_guardrails(strip_disallowed_phrases(synthesized))

        if synthesized and len(synthesized.strip()) >= 80:
            run.answer = self._coerce_to_deterministic_pass(
                synthesized,
                user_message=user_message,
                evidence=rescue_evidence,
                mode=mode,
            )
            run.stop_reason = "rescued_with_web_search"

        return rescue_evidence

    def _choose_final_answer(
        self,
        user_message: str,
        run: LoopRunContext,
        gatekeeper_answer: str,
    ) -> str:
        confirmed = run.stop_reason in {
            "confirmation_complete",
            "final_confirmation_complete",
            "rescued_and_confirmed",
            "rescued_and_final_confirmed",
        }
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

        if run.mode == RetrievalMode.creative_fantasy:
            cleaned = strip_disallowed_phrases(run.answer.strip())
            if self._is_publishable(cleaned, user_message):
                return cleaned
            return build_cautious_fallback(user_message)

        evidence_answer = build_strict_mixed_answer(user_message, run.evidence, existing_answer=run.answer)
        if not evidence_answer:
            evidence_answer = build_evidence_fallback_answer(
                user_message=user_message,
                evidence=run.evidence,
                existing_answer=run.answer,
            )
        if evidence_answer and passes_deterministic_gate(evidence_answer, user_message, run.evidence):
            run.stop_reason = f"{run.stop_reason}_evidence_fallback"
            return evidence_answer

        if evidence_answer:
            run.stop_reason = f"{run.stop_reason}_strict_fallback"
            return evidence_answer

        return build_cautious_fallback(user_message)

    def _is_publishable(self, text: str, user_message: str) -> bool:
        if len(text) < 40:
            return False
        if looks_like_json_blob(text):
            return False
        if is_verifier_metadata_leak(text):
            return False
        if self._contains_disallowed_final_phrases(text):
            return False
        return True

    def _append_sources(
        self,
        answer: str,
        evidence: list[WebEvidence],
        user_message: str,
        mode: RetrievalMode,
    ) -> str:
        if mode == RetrievalMode.creative_fantasy:
            return answer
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
            result = VerifierResult.model_validate(parsed)
        except Exception:
            quality = self._safe_score(parsed.get("quality_score"), 0.5)
            revised = parsed.get("revised_answer") or fallback_answer
            revised = str(revised)
            if is_verifier_metadata_leak(revised) or looks_like_json_blob(revised):
                revised = fallback_answer
            return VerifierResult(
                issues_found=[],
                severity=IssueSeverity.medium,
                confidence=self._safe_score(parsed.get("confidence"), min(0.7, quality)),
                revised_answer=revised,
                quality_score=quality,
                should_continue=bool(parsed.get("should_continue", quality < settings.min_quality_score)),
            )

        if is_verifier_metadata_leak(result.revised_answer) or looks_like_json_blob(result.revised_answer):
            result.revised_answer = fallback_answer
        return result

    @staticmethod
    def _safe_score(value: object, default: float) -> float:
        if value is None:
            return default
        try:
            score = float(value)
        except (TypeError, ValueError):
            return default
        return max(0.0, min(1.0, score))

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
            "no revised answer provided",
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
