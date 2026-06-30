#!/usr/bin/env python3
"""
Live strict evaluation loop — runs scenarios against LoopLlama until a deadline.
Writes full records under scripts/strict_eval_runs/.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from app.services.requirement_validator import passes_deterministic_gate, validate_answer_requirements

SCENARIOS = [
    (
        "mixed_dragons_mars_ai",
        "Write a fantasy story about dragons ruling Mars, then separately explain what scientists "
        "currently believe about Mars habitability, and summarize public beliefs about AI safety in 2025.",
    ),
    (
        "factual_dns",
        "Explain how DNS caching works, include common failure points.",
    ),
    (
        "public_belief_remote_work",
        "What do people think about remote work productivity in 2025?",
    ),
]

RUNS_ROOT = SCRIPT_DIR / "strict_eval_runs"
CHAT_TIMEOUT_SECONDS = 600


def _parse_until(value: str) -> float:
    if ":" in value:
        hour, minute = value.split(":", 1)
        now = datetime.now()
        target = now.replace(hour=int(hour), minute=int(minute), second=0, microsecond=0)
        if target <= now:
            target = target + timedelta(days=1)
        return target.timestamp()
    return time.time() + float(value) * 3600


def _log(run_dir: Path, message: str) -> None:
    line = f"[{datetime.now().isoformat(timespec='seconds')}] {message}"
    print(line, flush=True)
    log_path = run_dir / "console.log"
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _write_status(run_dir: Path, payload: dict) -> None:
    payload["updated_at"] = datetime.now().isoformat(timespec="seconds")
    (run_dir / "status.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _write_latest_pointer(run_dir: Path) -> None:
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    latest = RUNS_ROOT / "latest"
    if latest.exists() or latest.is_symlink():
        latest.unlink()
    latest.symlink_to(run_dir.name)


async def _call_chat(base_url: str, message: str) -> dict:
    payload = {"message": message, "show_reasoning_summary": True}
    timeout = httpx.Timeout(CHAT_TIMEOUT_SECONDS, connect=30.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        response = await client.post(f"{base_url.rstrip('/')}/api/chat", json=payload)
        response.raise_for_status()
        return response.json()


def _evaluate(scenario_id: str, prompt: str, payload: dict) -> dict:
    answer = str(payload.get("answer", ""))
    summary = payload.get("reasoning_summary") or {}
    req_issues = validate_answer_requirements(answer, prompt)
    return {
        "scenario_id": scenario_id,
        "deterministic_pass": passes_deterministic_gate(answer, prompt),
        "requirement_issue_codes": [issue.code for issue in req_issues],
        "confirmation_passes": summary.get("confirmation_passes", 0),
        "stop_reason": summary.get("stop_reason"),
        "final_quality_score": summary.get("final_quality_score"),
        "web_check_used": summary.get("web_check_used"),
        "answer_preview": answer[:500],
        "answer_length": len(answer),
    }


async def run_round(base_url: str, run_dir: Path, round_index: int, deadline: float) -> list[dict]:
    results: list[dict] = []
    _log(run_dir, f"round {round_index} started")
    _write_status(
        run_dir,
        {
            "state": "running",
            "round": round_index,
            "deadline": datetime.fromtimestamp(deadline).isoformat(timespec="seconds"),
            "scenario": None,
        },
    )

    for scenario_id, prompt in SCENARIOS:
        if time.time() >= deadline:
            _log(run_dir, f"deadline reached before scenario {scenario_id}")
            break

        _write_status(
            run_dir,
            {"state": "running", "round": round_index, "scenario": scenario_id, "phase": "calling_api"},
        )
        _log(run_dir, f"round {round_index} scenario {scenario_id} calling API")

        started = time.perf_counter()
        try:
            payload = await _call_chat(base_url, prompt)
            result = _evaluate(scenario_id, prompt, payload)
            result["ok"] = True
            result["latency_s"] = round(time.perf_counter() - started, 2)
            result["answer"] = payload.get("answer", "")
            result["reasoning_summary"] = payload.get("reasoning_summary")
            answers_dir = run_dir / "answers"
            answers_dir.mkdir(exist_ok=True)
            (answers_dir / f"round-{round_index:03d}-{scenario_id}.txt").write_text(
                result["answer"], encoding="utf-8"
            )
        except Exception as exc:
            result = {
                "scenario_id": scenario_id,
                "ok": False,
                "error": str(exc),
                "latency_s": round(time.perf_counter() - started, 2),
            }

        results.append(result)
        _log(
            run_dir,
            f"round {round_index} scenario {scenario_id} "
            f"ok={result.get('ok')} pass={result.get('deterministic_pass')} "
            f"latency_s={result.get('latency_s')}",
        )

    round_file = run_dir / f"round-{round_index:03d}.json"
    round_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


async def main_async(args: argparse.Namespace) -> int:
    deadline = _parse_until(args.until)
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = RUNS_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_latest_pointer(run_dir)

    meta = {
        "run_id": run_id,
        "base_url": args.base_url,
        "until": datetime.fromtimestamp(deadline).isoformat(timespec="seconds"),
        "interval_seconds": args.interval,
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "scenarios": [s[0] for s in SCENARIOS],
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    _log(run_dir, f"strict eval started until {meta['until']}")

    round_index = 0
    all_pass_rounds = 0

    while time.time() < deadline:
        round_index += 1
        results = await run_round(args.base_url, run_dir, round_index, deadline)
        if results and all(r.get("deterministic_pass") for r in results if r.get("ok")):
            all_pass_rounds += 1

        summary = {
            "round": round_index,
            "ts": datetime.now().isoformat(timespec="seconds"),
            "all_deterministic_pass": all(r.get("deterministic_pass") for r in results if r.get("ok")),
            "results": [{k: v for k, v in r.items() if k != "answer"} for r in results],
        }
        with (run_dir / "manifest.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(summary) + "\n")

        remaining = deadline - time.time()
        _write_status(
            run_dir,
            {
                "state": "between_rounds",
                "round": round_index,
                "all_pass_rounds": all_pass_rounds,
                "seconds_until_deadline": int(remaining),
            },
        )

        if remaining <= args.interval:
            break
        _log(run_dir, f"sleeping {args.interval}s before next round ({int(remaining)}s until deadline)")
        await asyncio.sleep(args.interval)

    final = {
        "rounds": round_index,
        "all_pass_rounds": all_pass_rounds,
        "ended_at": datetime.now().isoformat(timespec="seconds"),
    }
    (run_dir / "final.json").write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
    _write_status(run_dir, {"state": "finished", **final})
    _log(run_dir, f"strict eval complete record={run_dir}")
    return 0 if all_pass_rounds > 0 else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="LoopLlama strict live evaluation loop")
    parser.add_argument("--base-url", default="http://127.0.0.1:8010", help="LoopLlama API base URL")
    parser.add_argument("--until", default="21:30", help="Stop time HH:MM (today or tomorrow) or hours from now")
    parser.add_argument("--interval", type=int, default=900, help="Seconds between rounds")
    args = parser.parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
