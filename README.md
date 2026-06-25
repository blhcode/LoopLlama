# LoopLlama

LoopLlama is a local-first AI chat app that runs on Ollama and performs internal self-verification loops before returning a response.

## What it does

For each message:
1. Draft response.
2. Verify pass scores quality and finds issues.
3. Revise response.
4. Repeat verify/revise up to `MAX_SELF_CHECK_LOOPS`.
5. Final gatekeeper and evidence-grounded fallback when strict confirmation cannot pass.

By default, only final answer is shown. Optional expanded-safe reasoning summary can be toggled in UI.

## Tech stack
- FastAPI backend
- Vanilla HTML/CSS/JS frontend
- Ollama chat API (local network endpoint)
- DuckDuckGo grounding for factual/public-belief queries

## Setup

### 1) Create virtualenv and install deps

```bash
cd /home/isaiah/Projects/LoopLlama/backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2) Configure env

```bash
cd /home/isaiah/Projects/LoopLlama
cp .env.example .env
```

Set values in `.env` as needed.

## Run

```bash
cd /home/isaiah/Projects/LoopLlama/backend
source .venv/bin/activate
uvicorn app.main:app --host 0.0.0.0 --port 8010 --reload
```

Open: <http://localhost:8010>

> Port `8000` is intentionally not used here. Change `--port` if `8010` is also taken.

## Config

- `DRAFT_MODEL` (default `llama3.1:8b`)
- `VERIFY_MODEL` (defaults to `DRAFT_MODEL`)
- `MAX_SELF_CHECK_LOOPS` (default `3`)
- `CONFIRMATION_LOOPS` (default `5`)
- `MAX_CONFIRMATION_ATTEMPTS` (default `12`)
- `MIN_QUALITY_SCORE` (default `0.85`)
- `MIN_CONFIRMATION_QUALITY_SCORE` (default `0.88`)
- `STRICT_FINAL_REQUIRES_CONFIRMATION` (default `true`)
- `OLLAMA_CHAT_URL` (default `http://192.168.1.233:11434/api/chat`)
- `STAGNATION_ROUNDS_LIMIT` (default `2`)
- `MIN_QUALITY_IMPROVEMENT_DELTA` (default `0.02`)
- `DDG_ENABLED` (default `true`)
- `DDG_TIMEOUT_SECONDS` (default `8`)

## Retrieval policy

- Factual prompts: web grounding enabled.
- Public-belief prompts ("what do people think..."): web grounding enabled.
- Opinion/fantasy prompts: web grounding skipped by default.
- Opinion/fantasy with explicit web request: web grounding enabled.
- Mixed prompts: web grounding used for factual portions.

## Tests

```bash
cd /home/isaiah/Projects/LoopLlama/backend
source .venv/bin/activate
pytest -q
```

## Smoke check (retrieval + Ollama reachability)

```bash
cd /home/isaiah/Projects/LoopLlama/backend
source .venv/bin/activate
python scripts/smoke_check.py
```

## Testing loop (automated test + smoke cycles)

```bash
cd /home/isaiah/Projects/LoopLlama/backend
source .venv/bin/activate
python scripts/testing_loop.py 5
```

## Auto-repair testing loop (test + repair + retest)

This loop will attempt to **repair code automatically** when checks fail.

```bash
cd /home/isaiah/Projects/LoopLlama/backend
source .venv/bin/activate
python scripts/auto_repair_loop.py --cycles 10 --repairs-per-cycle 2
```

What it does each cycle:
1. `pytest -q`
2. quality scenario checks (mixed dragons/Mars/AI prompt behavior)
3. `scripts/smoke_check.py`
4. if anything fails, asks your local Ollama model for patch proposals
5. applies safe file updates under `app/` and `tests/`
6. re-runs checks

Repair log: `backend/scripts/repair_log.txt`

Important:
- Auto-repair can modify project files. Run in git so you can review/revert.
- It only writes to existing files in `app/` and `tests/`.
- It uses `DRAFT_MODEL` and `OLLAMA_CHAT_URL` from your `.env`.

## Overnight safe repair (recommended for unattended runs)

Best balance of **zero supervision**, **safety**, and **auto-fixes**:

```bash
cd /home/isaiah/Projects/LoopLlama/backend
source .venv/bin/activate
python scripts/overnight_safe_repair.py --max-hours 8 --cycles 30
```

What it does:
1. Initializes git at the project root if needed (baseline commit for rollback).
2. Creates an isolated branch (`loopllama/overnight-YYYYMMDD-HHMMSS`).
3. Runs pytest + quality scenarios + smoke check each cycle.
4. On failure, asks Ollama for patches (same as auto-repair).
5. **Reverts immediately** if a repair does not pass all checks.
6. **Keeps** only repairs that pass every gate.
7. Stops after `--max-hours` or `--cycles`.
8. Writes a **full per-run record** under `backend/scripts/overnight_runs/<run_id>/`.
9. Updates `backend/scripts/overnight_report.md` as a pointer to the latest run.

### Full local record (every run)

Each run creates its own directory:

```
backend/scripts/overnight_runs/20260625-203435/
  run_meta.json          # run config + git SHAs + outcome
  manifest.jsonl         # machine-readable event timeline (one JSON per line)
  report.md              # human summary
  agent_summary.md       # revert/review guide for Cursor agents
  revert.sh              # one-command rollback to baseline
  logs/console.log       # full console output
  failures/              # test output for every failed check
  patches/               # raw LLM responses + applied file snapshots
  diffs/                 # git diffs per repair attempt
```

`backend/scripts/overnight_runs/latest` symlinks to the most recent run.

For auto-repair without overnight git safety, add `--record`:

```bash
python scripts/auto_repair_loop.py --cycles 5 --record
```

| Mode | Supervision | Can fix code | Auto-revert on bad patch | Full record |
|------|-------------|--------------|--------------------------|-------------|
| `testing_loop.py` | Low | No | N/A | No |
| `auto_repair_loop.py` | Medium | Yes | No | With `--record` |
| `overnight_safe_repair.py` | **None** | Yes | **Yes** | **Always** |

In the morning: open `overnight_report.md` (points at latest run), read `agent_summary.md`, run `revert.sh` if you want to undo, or point Cursor at the run folder for selective review.

## Limitations

Self-checking and web grounding can reduce hallucinations, but do not eliminate them.
Model quality and prompt design still strongly affect outcomes.

## Example prompts to test loop behavior

1. `Explain how DNS caching works, include common failure points.`
2. `What do people think about remote work productivity in 2025?`
3. `Write a fantasy lore intro for a moon kingdom, then separate which parts are fictional vs real astronomy.`
