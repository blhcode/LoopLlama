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

import httpx

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPT_DIR))

from app.core.config import settings
from patch_apply import apply_files, extract_file_blocks
from quality_scenarios import run_quality_scenarios
from repair_strategies import try_rule_repairs

LOG_FILE = ROOT / "scripts" / "repair_log.txt"
ALLOWED_READ_PREFIXES = ("app/", "tests/")


def log(msg: str) -> None:
    line = f"[{datetime.now().isoformat(timespec='seconds')}] {msg}"
    print(line)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def run_cmd(cmd: list[str]) -> tuple[int, str]:
    log("$ " + " ".join(cmd))
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    output = (proc.stdout or "") + (proc.stderr or "")
    if output.strip():
        print(output)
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


def attempt_repair(failure_output: str) -> bool:
    rules = try_rule_repairs(failure_output)
    for item in rules:
        log(f"rule_signal: {item}")

    try:
        llm_response = request_repair_patch(failure_output)
    except Exception as exc:
        log(f"repair_request_failed: {exc}")
        return False

    files = extract_file_blocks(llm_response)
    if not files:
        log("repair_parse_failed: no file blocks found in model response")
        return False

    written = apply_files(files)
    if not written:
        log("repair_apply_failed: no allowed files written")
        return False

    log("repair_applied_files: " + ", ".join(written))
    return True


def run_cycle() -> tuple[int, str]:
    code, out = run_cmd(["pytest", "-q"])
    if code != 0:
        return code, out

    q_code, q_out = run_quality_scenarios()
    if q_code != 0:
        return q_code, q_out

    code, out = run_cmd([sys.executable, "scripts/smoke_check.py"])
    return code, out


def main() -> int:
    parser = argparse.ArgumentParser(description="LoopLlama auto-repair testing loop")
    parser.add_argument("--cycles", type=int, default=5, help="Max outer cycles")
    parser.add_argument("--repairs-per-cycle", type=int, default=2, help="Max repair attempts per failed cycle")
    args = parser.parse_args()

    for cycle in range(1, args.cycles + 1):
        log(f"=== auto-repair cycle {cycle}/{args.cycles} ===")
        code, output = run_cycle()
        if code == 0:
            log("cycle_passed")
            print("\nAuto-repair testing loop complete: all checks passed")
            return 0

        repaired = False
        for attempt in range(1, args.repairs_per_cycle + 1):
            log(f"repair_attempt {attempt}/{args.repairs_per_cycle}")
            if not attempt_repair(output):
                break
            code, output = run_cycle()
            if code == 0:
                log("repair_success")
                print("\nAuto-repair testing loop complete: repaired and passing")
                return 0
            repaired = True

        if not repaired:
            log("no_repair_applied; stopping")
            return code

        log("repair_attempted_but_still_failing")

    log("max_cycles_reached_without_full_pass")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
