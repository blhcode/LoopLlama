#!/usr/bin/env python3
"""Quick smoke checks for LoopLlama retrieval and API health."""

import asyncio
import json
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.services.retrieval_policy import decide_retrieval
from app.services.web_retrieval import DuckDuckGoRetriever

MIXED_PROMPT = (
    "Write a fantasy story about dragons ruling Mars, then separately explain what scientists "
    "currently believe about Mars habitability, and summarize public beliefs about AI safety in 2025."
)


async def check_retrieval() -> bool:
    retriever = DuckDuckGoRetriever()
    results = await retriever.search(MIXED_PROMPT, max_results=4)
    print(f"retrieval_results={len(results)}")
    for item in results:
        print(f"  - {item.title}: {item.url}")
    return len(results) > 0


def check_policy() -> bool:
    decision = decide_retrieval(MIXED_PROMPT)
    print(f"policy should_search={decision.should_search} mode={decision.mode.value}")
    return decision.should_search


async def check_ollama(url: str) -> bool:
    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            response = await client.get(url.replace("/api/chat", "/api/tags"))
            response.raise_for_status()
            data = response.json()
            models = [m.get("name") for m in data.get("models", [])]
            print(f"ollama_models={models[:5]}")
            return bool(models)
    except Exception as exc:
        print(f"ollama_check_failed={exc}")
        return False


async def main() -> int:
    ok = True
    ok &= check_policy()
    ok &= await check_retrieval()
    ollama_url = "http://192.168.1.233:11434/api/chat"
    ok &= await check_ollama(ollama_url)
    print(json.dumps({"ok": ok}))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
