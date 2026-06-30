# Contributing

Thanks for your interest in LoopLlama.

## Development setup

```bash
git clone https://github.com/YOUR_USERNAME/LoopLlama.git
cd LoopLlama/backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp ../.env.example ../.env
```

You need [Ollama](https://ollama.com/) running locally for manual chat testing. Unit tests use stubs and do not require Ollama.

## Running tests

```bash
cd backend
source .venv/bin/activate
pytest -q -m "not integration"
```

Integration tests (network + live retrieval) are opt-in:

```bash
pytest -q -m integration
```

## Pull requests

1. Focus changes on one concern per PR when possible.
2. Add or update tests for behavior changes.
3. Run `pytest -q -m "not integration"` before opening a PR.
4. Do not commit `.env`, virtualenvs, or local run artifacts.

## Code areas

| Area | Path |
|------|------|
| Loop engine | `backend/app/services/loop_controller.py` |
| Deterministic gates | `backend/app/services/requirement_validator.py` |
| Retrieval policy | `backend/app/services/retrieval_policy.py` |
| Prompts | `backend/app/services/prompts.py` |
| Web UI | `frontend/` |
