"""Tests for overnight run recorder."""

from __future__ import annotations

import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))

from run_recorder import RunRecorder


def test_run_recorder_writes_full_record(tmp_path, monkeypatch):
    monkeypatch.setattr("run_recorder.RUNS_ROOT", tmp_path / "overnight_runs")

    recorder = RunRecorder(mode="test", max_cycles=1, repairs_per_cycle=1)
    recorder.set_git_context(branch="loopllama/overnight-test", baseline_revision="abc123")
    recorder.save_failure("initial-check", "pytest failed\n", exit_code=1)
    recorder.record_repair_attempt_start(1, 1, pre_revision="abc123")
    llm_path = recorder.save_llm_response("cycle-001-attempt-1", "patch body")
    recorder.save_applied_files("cycle-001-attempt-1", {"app/services/foo.py": "x = 1\n"})
    recorder.save_diff("cycle-001-attempt-1", "--- a/foo\n+++ b/foo\n")
    recorder.record_repair_applied(
        "cycle-001-attempt-1",
        cycle=1,
        attempt=1,
        pre_revision="abc123",
        post_revision="def456",
        written_files=["app/services/foo.py"],
        llm_response_path=llm_path,
        applied_files_path="patches/cycle-001-attempt-1-applied",
        diff_path="diffs/cycle-001-attempt-1.patch",
    )
    recorder.record_repair_outcome(
        "cycle-001-attempt-1",
        kept=False,
        post_check_exit_code=1,
        failure_path="failures/cycle-001-attempt-1-post.txt",
        reverted_to="abc123",
    )
    recorder.finalize(status="stopped_without_full_pass", final_revision="abc123", changed_files=[])

    run_dir = recorder.run_dir
    assert (run_dir / "manifest.jsonl").exists()
    assert (run_dir / "run_meta.json").exists()
    assert (run_dir / "report.md").exists()
    assert (run_dir / "agent_summary.md").exists()
    assert (run_dir / "revert.sh").exists()
    assert (run_dir / "failures" / "initial-check.txt").exists()
    assert (run_dir / "patches" / "cycle-001-attempt-1-llm-response.md").exists()

    meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "stopped_without_full_pass"
    assert meta["branch"] == "loopllama/overnight-test"

    kinds = [json.loads(line)["kind"] for line in (run_dir / "manifest.jsonl").read_text().splitlines()]
    assert "run_started" in kinds
    assert "repair_outcome" in kinds
    assert "run_finalized" in kinds
