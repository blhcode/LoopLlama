"""Format prior chat turns for prompts and retrieval."""

from __future__ import annotations

from app.core.schemas import ChatMessage

MAX_HISTORY_TURNS = 12
MAX_MESSAGE_CHARS = 4_000
MAX_HISTORY_BLOCK_CHARS = 10_000


def trim_history(history: list[ChatMessage]) -> list[ChatMessage]:
    trimmed: list[ChatMessage] = []
    for item in history[-MAX_HISTORY_TURNS:]:
        role = item.role.strip().lower()
        if role not in {"user", "assistant"}:
            continue
        content = item.content.strip()
        if not content:
            continue
        if len(content) > MAX_MESSAGE_CHARS:
            content = content[:MAX_MESSAGE_CHARS].rstrip() + "…"
        trimmed.append(ChatMessage(role=role, content=content))
    return trimmed


def format_history_block(history: list[ChatMessage]) -> str:
    history = trim_history(history)
    if not history:
        return ""

    lines: list[str] = []
    total = 0
    for item in history:
        label = "User" if item.role == "user" else "Assistant"
        line = f"{label}: {item.content}"
        if total + len(line) > MAX_HISTORY_BLOCK_CHARS:
            break
        lines.append(line)
        total += len(line) + 1
    return "\n\n".join(lines)


def build_retrieval_query(user_message: str, history: list[ChatMessage]) -> str:
    """Include recent turns so follow-ups like 'expand that Mars section' retrieve well."""
    history = trim_history(history)
    if not history:
        return user_message

    recent = history[-4:]
    parts: list[str] = []
    for item in recent:
        prefix = "User" if item.role == "user" else "Assistant"
        snippet = item.content[:600].strip()
        parts.append(f"{prefix}: {snippet}")
    parts.append(f"User (latest): {user_message.strip()}")
    return "\n".join(parts)
