#!/usr/bin/env python3
"""
Overnight safe repair mode:
- creates isolated git branch
- runs test/quality/smoke checks
- attempts Ollama repairs only when needed
- auto-reverts failed repair attempts
- keeps only passing changes
- writes full per-run audit trail + morning report pointer
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPT_DIR))

from auto_repair_loop import attempt_repair, log, run_cycle, set_active_recorder
from git_safety import (
    changed_files_since,
    checkpoint,
    create_overnight_branch,
    current_revision,
    ensure_git_repo,
    is_git_repo,
    resolve_revision,
    revert_to,
)
from run_recorder import RunRecorder


def main() -> int:
    parser = argparse.ArgumentParser(description="LoopLlama overnight safe repair")
    parser.add_argument("--max-hours", type=float, default=8.0, help="Wall-clock limit")
    parser.add_argument("--cycles", type=int, default=30, help="Max repair cycles")
    parser.add_argument("--repairs-per-cycle", type=int, default=1, help="Repair attempts per failed cycle")
    args = parser.parse_args()

    recorder = RunRecorder(
        mode="overnight",
        max_hours=args.max_hours,
        max_cycles=args.cycles,
        repairs_per_cycle=args.repairs_per_cycle,
    )
    set_active_recorder(recorder)

    extra_notes: list[str] = []
    status = "unknown"
    exit_code = 1
    deadline = time.time() + args.max_hours * 3600

    try:
        if not is_git_repo():
            ensure_git_repo()

        branch = create_overnight_branch()
        base_revision = resolve_revision(checkpoint("overnight: baseline checkpoint"))
        recorder.set_git_context(branch=branch, baseline_revision=base_revision)

        code, output = run_cycle(label="initial")
        if code == 0:
            status = "already_passing"
            exit_code = 0
            recorder.finalize(
                status=status,
                final_revision=current_revision(),
                changed_files=[],
            )
            print(f"\nFull record: {recorder.run_dir}")
            return exit_code

        recorder.save_failure("initial-check", output, exit_code=code)

        repairs_kept = 0
        repairs_reverted = 0
        cycle = 0

        while cycle < args.cycles and time.time() < deadline:
            cycle += 1
            log(f"overnight cycle {cycle}/{args.cycles}")
            pre_revision = resolve_revision(checkpoint(f"overnight: pre-repair cycle {cycle}"))

            for attempt in range(1, args.repairs_per_cycle + 1):
                attempt_label = f"cycle-{cycle:03d}-attempt-{attempt}"
                if not attempt_repair(
                    output,
                    label=attempt_label,
                    cycle=cycle,
                    attempt=attempt,
                    pre_revision=pre_revision,
                ):
                    extra_notes.append(f"- cycle {cycle} attempt {attempt}: no repair applied")
                    break

                code, output = run_cycle(label=f"{attempt_label}-post")
                if code == 0:
                    kept_revision = resolve_revision(checkpoint(f"overnight: repair kept cycle {cycle}"))
                    repairs_kept += 1
                    recorder.record_repair_outcome(attempt_label, kept=True, post_check_exit_code=0)
                    status = "repaired_and_passing"
                    exit_code = 0
                    recorder.finalize(
                        status=status,
                        final_revision=kept_revision,
                        changed_files=changed_files_since(base_revision),
                        extra_report_lines=[
                            f"- kept repair at cycle {cycle} (attempt {attempt})",
                            f"- repairs_kept: {repairs_kept}",
                            f"- repairs_reverted: {repairs_reverted}",
                        ],
                    )
                    print(f"\nFull record: {recorder.run_dir}")
                    return exit_code

                failure_path = recorder.save_failure(f"{attempt_label}-post", output, exit_code=code)
                if pre_revision != "no_changes":
                    revert_to(pre_revision)
                    repairs_reverted += 1
                    recorder.record_repair_outcome(
                        attempt_label,
                        kept=False,
                        post_check_exit_code=code,
                        failure_path=failure_path,
                        reverted_to=pre_revision,
                    )
                    extra_notes.append(f"- reverted failed repair at cycle {cycle} attempt {attempt}")
                    code, output = run_cycle(label=f"cycle-{cycle:03d}-after-revert")

            if code == 0:
                status = "passing_after_revert"
                exit_code = 0
                recorder.finalize(
                    status=status,
                    final_revision=current_revision(),
                    changed_files=changed_files_since(base_revision),
                    extra_report_lines=[
                        f"- repairs_kept: {repairs_kept}",
                        f"- repairs_reverted: {repairs_reverted}",
                    ],
                )
                print(f"\nFull record: {recorder.run_dir}")
                return exit_code

        status = "stopped_without_full_pass"
        recorder.finalize(
            status=status,
            final_revision=current_revision(),
            changed_files=changed_files_since(base_revision),
            extra_report_lines=extra_notes
            + [
                f"- repairs_kept: {repairs_kept}",
                f"- repairs_reverted: {repairs_reverted}",
                "- action: review branch or run revert.sh in the run directory",
            ],
        )
        print(f"\nFull record: {recorder.run_dir}")
        return 1
    finally:
        set_active_recorder(None)


if __name__ == "__main__":
    raise SystemExit(main())
