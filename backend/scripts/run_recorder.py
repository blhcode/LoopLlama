"""Persistent full audit trail for overnight / auto-repair runs."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
RUNS_ROOT = SCRIPT_DIR / "overnight_runs"
PROJECT_ROOT = SCRIPT_DIR.parents[1]


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


class RunRecorder:
    """Writes one self-contained directory per run for humans and agents."""

    def __init__(
        self,
        *,
        mode: str = "overnight",
        max_hours: float | None = None,
        max_cycles: int | None = None,
        repairs_per_cycle: int | None = None,
    ) -> None:
        self.run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.mode = mode
        self.started_at = datetime.now()
        self.run_dir = RUNS_ROOT / self.run_id
        self.failures_dir = self.run_dir / "failures"
        self.patches_dir = self.run_dir / "patches"
        self.diffs_dir = self.run_dir / "diffs"
        self.logs_dir = self.run_dir / "logs"

        for path in (self.failures_dir, self.patches_dir, self.diffs_dir, self.logs_dir):
            path.mkdir(parents=True, exist_ok=True)

        self._manifest_path = self.run_dir / "manifest.jsonl"
        self._log_path = self.run_dir / "logs" / "console.log"
        self._meta: dict[str, Any] = {
            "run_id": self.run_id,
            "mode": mode,
            "started_at": self.started_at.isoformat(timespec="seconds"),
            "max_hours": max_hours,
            "max_cycles": max_cycles,
            "repairs_per_cycle": repairs_per_cycle,
            "branch": None,
            "baseline_revision": None,
            "final_revision": None,
            "status": "running",
            "repairs_kept": 0,
            "repairs_reverted": 0,
        }
        self._attempts: list[dict[str, Any]] = []

        self.event("run_started", mode=mode)

    @property
    def manifest_path(self) -> Path:
        return self._manifest_path

    def event(self, kind: str, **fields: Any) -> None:
        record = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "kind": kind,
            **fields,
        }
        with self._manifest_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def log_line(self, message: str) -> None:
        line = f"[{datetime.now().isoformat(timespec='seconds')}] {message}"
        with self._log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def set_git_context(self, *, branch: str, baseline_revision: str) -> None:
        self._meta["branch"] = branch
        self._meta["baseline_revision"] = baseline_revision
        self.event("git_context", branch=branch, baseline_revision=baseline_revision)

    def save_text(self, folder: Path, name: str, content: str) -> str:
        path = folder / name
        path.write_text(content, encoding="utf-8")
        return _rel(path)

    def save_failure(self, label: str, content: str, *, exit_code: int | None = None) -> str:
        rel = self.save_text(self.failures_dir, f"{label}.txt", content)
        self.event("failure_saved", label=label, path=rel, exit_code=exit_code)
        return rel

    def save_llm_response(self, label: str, content: str) -> str:
        rel = self.save_text(self.patches_dir, f"{label}-llm-response.md", content)
        self.event("llm_response_saved", label=label, path=rel)
        return rel

    def save_applied_files(self, label: str, files: dict[str, str]) -> str:
        folder = self.patches_dir / f"{label}-applied"
        folder.mkdir(parents=True, exist_ok=True)
        written: list[str] = []
        for rel_path, file_content in files.items():
            target = folder / rel_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(file_content, encoding="utf-8")
            written.append(rel_path)
        rel = _rel(folder)
        self.event("patch_files_saved", label=label, path=rel, files=written)
        return rel

    def save_diff(self, label: str, diff_text: str) -> str | None:
        if not diff_text.strip():
            return None
        rel = self.save_text(self.diffs_dir, f"{label}.patch", diff_text)
        self.event("diff_saved", label=label, path=rel)
        return rel

    def record_check(self, label: str, exit_code: int, output: str) -> None:
        if exit_code == 0:
            self.event("check_passed", label=label)
            return
        failure_path = self.save_failure(label, output, exit_code=exit_code)
        self.event("check_failed", label=label, exit_code=exit_code, failure_path=failure_path)

    def record_repair_attempt_start(self, cycle: int, attempt: int, *, pre_revision: str) -> str:
        label = f"cycle-{cycle:03d}-attempt-{attempt}"
        self.event(
            "repair_attempt_started",
            label=label,
            cycle=cycle,
            attempt=attempt,
            pre_revision=pre_revision,
        )
        return label

    def record_repair_applied(
        self,
        label: str,
        *,
        cycle: int,
        attempt: int,
        pre_revision: str,
        post_revision: str | None,
        written_files: list[str],
        llm_response_path: str | None,
        applied_files_path: str | None,
        diff_path: str | None,
    ) -> None:
        entry = {
            "label": label,
            "cycle": cycle,
            "attempt": attempt,
            "pre_revision": pre_revision,
            "post_revision": post_revision,
            "written_files": written_files,
            "llm_response_path": llm_response_path,
            "applied_files_path": applied_files_path,
            "diff_path": diff_path,
            "outcome": "pending",
        }
        self._attempts.append(entry)
        self.event("repair_applied", **entry)

    def record_repair_outcome(
        self,
        label: str,
        *,
        kept: bool,
        post_check_exit_code: int,
        failure_path: str | None = None,
        reverted_to: str | None = None,
    ) -> None:
        for entry in self._attempts:
            if entry["label"] == label:
                entry["outcome"] = "kept" if kept else "reverted"
                entry["post_check_exit_code"] = post_check_exit_code
                entry["failure_path"] = failure_path
                entry["reverted_to"] = reverted_to
                break

        if kept:
            self._meta["repairs_kept"] += 1
        else:
            self._meta["repairs_reverted"] += 1

        self.event(
            "repair_outcome",
            label=label,
            kept=kept,
            post_check_exit_code=post_check_exit_code,
            failure_path=failure_path,
            reverted_to=reverted_to,
        )

    def write_latest_pointer(self) -> None:
        RUNS_ROOT.mkdir(parents=True, exist_ok=True)
        latest = RUNS_ROOT / "latest"
        if latest.exists() or latest.is_symlink():
            latest.unlink()
        latest.symlink_to(self.run_id)

        pointer = SCRIPT_DIR / "overnight_report.md"
        pointer.write_text(
            "\n".join(
                [
                    "# LoopLlama Latest Run",
                    "",
                    f"- run_id: `{self.run_id}`",
                    f"- record_dir: `{_rel(self.run_dir)}`",
                    f"- manifest: `{_rel(self._manifest_path)}`",
                    f"- agent_summary: `{_rel(self.run_dir / 'agent_summary.md')}`",
                    f"- revert_script: `{_rel(self.run_dir / 'revert.sh')}`",
                    "",
                    f"Open `{_rel(self.run_dir / 'report.md')}` for the full report.",
                    "",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

    def finalize(
        self,
        *,
        status: str,
        final_revision: str | None,
        changed_files: list[str],
        extra_report_lines: list[str] | None = None,
    ) -> None:
        ended = datetime.now()
        self._meta["status"] = status
        self._meta["ended_at"] = ended.isoformat(timespec="seconds")
        self._meta["final_revision"] = final_revision
        self._meta["changed_files"] = changed_files

        (self.run_dir / "run_meta.json").write_text(
            json.dumps(self._meta, indent=2) + "\n",
            encoding="utf-8",
        )

        report_lines = [
            "# LoopLlama Run Report",
            "",
            f"- run_id: `{self.run_id}`",
            f"- mode: `{self.mode}`",
            f"- started: `{self._meta['started_at']}`",
            f"- ended: `{ended.isoformat(timespec='seconds')}`",
            f"- status: **{status}**",
            f"- branch: `{self._meta.get('branch')}`",
            f"- baseline: `{self._meta.get('baseline_revision')}`",
            f"- final_revision: `{final_revision}`",
            f"- repairs_kept: {self._meta['repairs_kept']}",
            f"- repairs_reverted: {self._meta['repairs_reverted']}",
            f"- changed_files: {', '.join(changed_files) if changed_files else 'none'}",
            "",
            "## Record layout",
            "",
            f"- manifest (machine): `{_rel(self._manifest_path)}`",
            f"- console log: `{_rel(self._log_path)}`",
            f"- failures: `{_rel(self.failures_dir)}/`",
            f"- patches: `{_rel(self.patches_dir)}/`",
            f"- diffs: `{_rel(self.diffs_dir)}/`",
            "",
            "## Repair attempts",
            "",
        ]

        if self._attempts:
            for entry in self._attempts:
                report_lines.append(
                    f"- `{entry['label']}`: {entry['outcome']} "
                    f"({', '.join(entry.get('written_files') or []) or 'no files'})"
                )
        else:
            report_lines.append("- none")

        if extra_report_lines:
            report_lines.extend(["", "## Notes", ""])
            report_lines.extend(extra_report_lines)

        (self.run_dir / "report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

        baseline = self._meta.get("baseline_revision") or "BASELINE_SHA"
        branch = self._meta.get("branch") or "BRANCH_NAME"
        revert_lines = [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            f'cd "{PROJECT_ROOT}"',
            "",
            "# Revert working tree to the run baseline (discards kept overnight patches).",
            f'git reset --hard "{baseline}"',
            "",
            "# Optional: delete the isolated overnight branch after reverting.",
            f'# git branch -D "{branch}"',
            "",
        ]
        revert_script = self.run_dir / "revert.sh"
        revert_script.write_text("\n".join(revert_lines) + "\n", encoding="utf-8")
        revert_script.chmod(revert_script.stat().st_mode | 0o111)

        agent_lines = [
            "# Agent Revert Guide",
            "",
            "Use this file to undo or review an overnight/auto-repair run without asking the user.",
            "",
            f"- run_id: `{self.run_id}`",
            f"- status: `{status}`",
            f"- branch: `{branch}`",
            f"- baseline_revision: `{baseline}`",
            f"- final_revision: `{final_revision}`",
            f"- record_dir: `{_rel(self.run_dir)}`",
            "",
            "## Full revert (recommended)",
            "",
            f"```bash",
            f"bash {_rel(revert_script)}",
            f"```",
            "",
            "Or manually:",
            "",
            f"```bash",
            f"cd {PROJECT_ROOT}",
            f'git reset --hard "{baseline}"',
            f"```",
            "",
            "## Review what changed",
            "",
            f"```bash",
            f"cd {PROJECT_ROOT}",
            f'git log --oneline "{baseline}"..HEAD',
            f'git diff "{baseline}" HEAD',
            f"```",
            "",
            "## Attempt history",
            "",
        ]

        if self._attempts:
            for entry in self._attempts:
                agent_lines.append(f"### {entry['label']} — {entry['outcome']}")
                agent_lines.append(f"- pre_revision: `{entry.get('pre_revision')}`")
                agent_lines.append(f"- post_revision: `{entry.get('post_revision')}`")
                if entry.get("diff_path"):
                    agent_lines.append(f"- diff: `{entry['diff_path']}`")
                if entry.get("llm_response_path"):
                    agent_lines.append(f"- llm_response: `{entry['llm_response_path']}`")
                if entry.get("applied_files_path"):
                    agent_lines.append(f"- applied_files: `{entry['applied_files_path']}`")
                if entry.get("failure_path"):
                    agent_lines.append(f"- post_check_failure: `{entry['failure_path']}`")
                if entry.get("reverted_to"):
                    agent_lines.append(f"- reverted_to: `{entry['reverted_to']}`")
                agent_lines.append("")
        else:
            agent_lines.append("- No repair attempts in this run.")
            agent_lines.append("")

        agent_lines.extend(
            [
                "## Manifest",
                "",
                f"Parse `{_rel(self._manifest_path)}` (JSONL) for the complete event timeline.",
                "",
            ]
        )

        (self.run_dir / "agent_summary.md").write_text("\n".join(agent_lines) + "\n", encoding="utf-8")
        self.write_latest_pointer()
        self.event("run_finalized", status=status, final_revision=final_revision)
