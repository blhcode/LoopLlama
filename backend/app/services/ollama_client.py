import json

import httpx

from app.core.config import settings


class OllamaClient:
    async def chat(self, model: str, prompt: str) -> str:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "keep_alive": settings.ollama_keep_alive,
        }
        async with httpx.AsyncClient(timeout=settings.request_timeout_seconds) as client:
            response = await client.post(settings.ollama_chat_url, json=payload)
            response.raise_for_status()
            data = response.json()

        message = data.get("message", {})
        content = message.get("content")
        if isinstance(content, str):
            return content.strip()
        return json.dumps(data)
