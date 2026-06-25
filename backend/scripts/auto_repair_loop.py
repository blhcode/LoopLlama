#!/usr/bin/env python3
"""
Auto-repair testing loop:
1) pytest
2) quality scenarios
3) smoke check
4) on failure -> Ollama-assisted patch proposal + safe apply
5) repeat
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import httpx

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPT_DIR))

from app.core.config import settings
from patch_apply import apply_files, extract_file_blocks
from quality_scenarios import run_quality_scenarios
from repair_strategies import try_rule_repairs

if TYPE_CHECKING:
    from run_recorder import RunRecorder

LOG_FILE = ROOT / "scripts" / "repair_log.txt"
_active_recorder: RunRecorder | None = None


def set_active_recorder(recorder: RunRecorder | None) -> None:
    global _active_recorder
    _active_recorder = recorder


def _recorder() -> RunRecorder | None:
    return _active_recorder


def log(msg: str) -> None:
    line = f"[{datetime.now().isoformat(timespec='seconds')}] {msg}"
    print(line)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")
    recorder = _recorder()
    if recorder:
        recorder.log_line(msg)


def run_cmd(cmd: list[str], *, label: str | None = None) -> tuple[int, str]:
    log("$ " + " ".join(cmd))
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    output = (proc.stdout or "") + (proc.stderr or "")
    if output.strip():
        print(output)
    recorder = _recorder()
    if recorder and label:
        recorder.record_check(label, proc.returncode, output)
    return proc.returncode, output


def collect_context(failure_output: str) -> str:
    chunks: list[str] = []
    for rel in [
        "app/services/loop_controller.py",
        "app/services/web_retrieval.py",
        "app/services/evidence_fallback.py",
        "app/services/structural_audit.py",
        "app/services/retrieval_policy.py",
    ]:
        path = ROOT / rel
        if path.exists():
            chunks.append(f"### {rel}\n{path.read_text(encoding='utf-8')}")
    return "\n\n".join(chunks)


def request_repair_patch(failure_output: str) -> str:
    context = collect_context(failure_output)
    prompt = (
        "You are a senior Python engineer repairing LoopLlama.\n"
        "Given test failures, produce minimal safe fixes.\n"
        "Output format ONLY:\n"
        "1) One short explanation line.\n"
        "2) One or more fenced code blocks where first line is relative path, e.g.\n"
        "```app/services/loop_controller.py\n<full updated file content>\n```\n\n"
        "Rules:\n"
        "- Only modify files under app/ or tests/.\n"
        "- Keep strict verification behavior.\n"
        "- Never reintroduce 'I am not fully confident' fallback text.\n"
        "- Ensure failed confirmation uses evidence fallback with real URLs.\n"
        "- Return full file content for each changed file.\n\n"
        f"FAILURES:\n{failure_output[-12000:]}\n\n"
        f"CURRENT CODE:\n{context[:50000]}\n"
    )

    payload = {
        "model": settings.draft_model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
    }
    with httpx.Client(timeout=settings.request_timeout_seconds) as client:
        response = client.post(settings.ollama_chat_url, json=payload)
        response.raise_for_status()
        data = response.json()
    content = data.get("message", {}).get("content", "")
    return content if isinstance(content, str) else str(content)


def attempt_repair(
    failure_output: str,
    *,
    label: str | None = None,
    cycle: int | None = None,
    attempt: int | None = None,
    pre_revision: str | None = None,
) -> bool:
    from git_safety import current_revision, diff_revisions

    recorder = _recorder()
    if recorder and label:
        recorder.record_repair_attempt_start(
            cycle or 0,
            attempt or 0,
            pre_revision=pre_revision or "no_changes",
        )

    rules = try_rule_repairs(failure_output)
    for item in rules:
        log(f"rule_signal: {item}")
        if recorder:
            recorder.event("rule_signal", label=label, signal=item)

    try:
        llm_response = request_repair_patch(failure_output)
    except Exception as exc:
        log(f"repair_request_failed: {exc}")
        if recorder and label:
            recorder.event("repair_request_failed", label=label, error=str(exc))
        return False

    llm_path = None
    applied_path = None
    diff_path = None
    if recorder and label:
        llm_path = recorder.save_llm_response(label, llm_response)

    files = extract_file_blocks(llm_response)
    if not files:
        log("repair_parse_failed: no file blocks found in model response")
        if recorder and label:
            recorder.event("repair_parse_failed", label=label, llm_response_path=llm_path)
        return False

    if recorder and label:
        applied_path = recorder.save_applied_files(label, files)

    written = apply_files(files)
    if not written:
        log("repair_apply_failed: no allowed files written")
        if recorder and label:
            recorder.event("repair_apply_failed", label=label, llm_response_path=llm_path)
        return False

    post_revision = current_revision()
    if recorder and label and pre_revision:
        diff_path = recorder.save_diff(label, diff_revisions(pre_revision, "HEAD"))
        recorder.record_repair_applied(
            label,
            cycle=cycle or 0,
            attempt=attempt or 0,
            pre_revision=pre_revision,
            post_revision=post_revision,
            written_files=written,
            llm_response_path=llm_path,
            applied_files_path=applied_path,
            diff_path=diff_path,
        )

    log("repair_applied_files: " + ", ".join(written))
    return True


def run_cycle(*, label: str = "check") -> tuple[int, str]:
    code, out = run_cmd(["pytest", "-q"], label=f"{label}-pytest")
    if code != 0:
        return code, out

    q_code, q_out = run_quality_scenarios()
    recorder = _recorder()
    if recorder:
        if q_code == 0:
            recorder.event("check_passed", label=f"{label}-quality")
        else:
            recorder.record_check(f"{label}-quality", q_code, q_out)
    if q_code != 0:
        return q_code, q_out

    code, out = run_cmd([sys.executable, "scripts/smoke_check.py"], label=f"{label}-smoke")
    return code, out


def main() -> int:
    parser = argparse.ArgumentParser(description="LoopLlama auto-repair testing loop")
    parser.add_argument("--cycles", type=int, default=5, help="Max outer cycles")
    parser.add_argument("--repairs-per-cycle", type=int, default=2, help="Max repair attempts per failed cycle")
    parser.add_argument("--record", action="store_true", help="Write full audit trail under scripts/overnight_runs/")
    args = parser.parse_args()

    recorder = None
    if args.record:
        from run_recorder import RunRecorder

        recorder = RunRecorder(
            mode="auto_repair",
            max_cycles=args.cycles,
            repairs_per_cycle=args.repairs_per_cycle,
        )
        set_active_recorder(recorder)

    try:
        for cycle in range(1, args.cycles + 1):
            log(f"=== auto-repair cycle {cycle}/{args.cycles} ===")
            check_label = f"cycle-{cycle:03d}"
            code, output = run_cycle(label=check_label)
            if code == 0:
                log("cycle_passed")
                if recorder:
                    recorder.finalize(status="already_passing", final_revision=None, changed_files=[])
                print("\nAuto-repair testing loop complete: all checks passed")
                return 0

            if recorder:
                recorder.save_failure(f"{check_label}-initial", output, exit_code=code)

            repaired = False
            for attempt in range(1, args.repairs_per_cycle + 1):
                log(f"repair_attempt {attempt}/{args.repairs_per_cycle}")
                attempt_label = f"cycle-{cycle:03d}-attempt-{attempt}"
                if not attempt_repair(output, label=attempt_label, cycle=cycle, attempt=attempt):
                    break
                code, output = run_cycle(label=f"{attempt_label}-post")
                if code == 0:
                    log("repair_success")
                    if recorder:
                        recorder.record_repair_outcome(attempt_label, kept=True, post_check_exit_code=0)
                        recorder.finalize(status="repaired_and_passing", final_revision=None, changed_files=[])
                    print("\nAuto-repair testing loop complete: repaired and passing")
                    return 0

                failure_path = None
                if recorder:
                    failure_path = recorder.save_failure(f"{attempt_label}-post", output, exit_code=code)
                    recorder.record_repair_outcome(
                        attempt_label,
                        kept=False,
                        post_check_exit_code=code,
                        failure_path=failure_path,
                    )
                repaired = True

            if not repaired:
                log("no_repair_applied; stopping")
                if recorder:
                    recorder.finalize(status="no_repair_applied", final_revision=None, changed_files=[])
                return code

            log("repair_attempted_but_still_failing")

        log("max_cycles_reached_without_full_pass")
        if recorder:
            recorder.finalize(status="stopped_without_full_pass", final_revision=None, changed_files=[])
        return 1
    finally:
        set_active_recorder(None)


if __name__ == "__main__":
    raise SystemExit(main())
