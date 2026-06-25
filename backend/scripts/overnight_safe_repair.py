#!/usr/bin/env python3
"""
Overnight safe repair mode:
- creates isolated git branch
- runs test/quality/smoke checks
- attempts Ollama repairs only when needed
- auto-reverts failed repair attempts
- keeps only passing changes
- writes morning report
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPT_DIR))

from auto_repair_loop import attempt_repair, log, run_cycle
from git_safety import (
    changed_files_since,
    checkpoint,
    create_overnight_branch,
    ensure_git_repo,
    is_git_repo,
    revert_to,
)

REPORT_FILE = ROOT / "scripts" / "overnight_report.md"


def write_report(lines: list[str]) -> None:
    REPORT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nReport written: {REPORT_FILE}")


def main() -> int:
    parser = argparse.ArgumentParser(description="LoopLlama overnight safe repair")
    parser.add_argument("--max-hours", type=float, default=8.0, help="Wall-clock limit")
    parser.add_argument("--cycles", type=int, default=30, help="Max repair cycles")
    parser.add_argument("--repairs-per-cycle", type=int, default=1, help="Repair attempts per failed cycle")
    args = parser.parse_args()

    started = datetime.now()
    deadline = time.time() + args.max_hours * 3600
    report: list[str] = [
        "# LoopLlama Overnight Report",
        f"- started: {started.isoformat(timespec='seconds')}",
        f"- max_hours: {args.max_hours}",
        "",
    ]

    if not is_git_repo():
        ensure_git_repo()

    branch = create_overnight_branch()
    base_revision = checkpoint("overnight: baseline checkpoint")
    report.append(f"- branch: `{branch}`")
    report.append(f"- baseline: `{base_revision}`")
    report.append("")

    # First pass: if already healthy, exit quickly.
    code, output = run_cycle()
    if code == 0:
        report.extend(["## Result", "- status: already passing", "- repairs_applied: 0"])
        write_report(report)
        return 0

    repairs_kept = 0
    repairs_reverted = 0
    cycle = 0

    while cycle < args.cycles and time.time() < deadline:
        cycle += 1
        log(f"overnight cycle {cycle}/{args.cycles}")
        pre_revision = checkpoint(f"overnight: pre-repair cycle {cycle}")

        for attempt in range(1, args.repairs_per_cycle + 1):
            if not attempt_repair(output):
                break
            repaired_this_cycle = True
            code, output = run_cycle()
            if code == 0:
                checkpoint(f"overnight: repair kept cycle {cycle}")
                repairs_kept += 1
                report.append(f"- kept repair at cycle {cycle} (attempt {attempt})")
                report.append("## Result")
                report.append("- status: repaired and passing")
                report.append(f"- repairs_kept: {repairs_kept}")
                report.append(f"- repairs_reverted: {repairs_reverted}")
                report.append(f"- changed_files: {', '.join(changed_files_since(base_revision)) or 'none'}")
                write_report(report)
                return 0

            if pre_revision != "no_changes":
                revert_to(pre_revision)
                repairs_reverted += 1
                report.append(f"- reverted failed repair at cycle {cycle} attempt {attempt}")
                code, output = run_cycle()

        if code == 0:
            report.extend(
                [
                    "## Result",
                    "- status: passing after revert",
                    f"- repairs_kept: {repairs_kept}",
                    f"- repairs_reverted: {repairs_reverted}",
                ]
            )
            write_report(report)
            return 0

    report.extend(
        [
            "## Result",
            "- status: stopped without full pass",
            f"- repairs_kept: {repairs_kept}",
            f"- repairs_reverted: {repairs_reverted}",
            f"- changed_files: {', '.join(changed_files_since(base_revision)) or 'none'}",
            "- action: review branch or reset to baseline",
        ]
    )
    write_report(report)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
