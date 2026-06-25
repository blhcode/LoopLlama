"""Apply LLM-proposed file patches safely."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALLOWED_PREFIXES = ("app/", "tests/")


def _is_allowed(rel_path: str) -> bool:
    normalized = rel_path.replace("\\", "/").lstrip("./")
    return any(normalized.startswith(prefix) for prefix in ALLOWED_PREFIXES)


def extract_file_blocks(response: str) -> dict[str, str]:
    """Parse ```path/to/file.py ... ``` blocks from model output."""
    files: dict[str, str] = {}
    pattern = re.compile(r"```(?:[\w/.-]+)?\n([\w/.-]+)\n(.*?)```", re.DOTALL)
    for match in pattern.finditer(response):
        path, content = match.group(1).strip(), match.group(2)
        if _is_allowed(path):
            files[path] = content.rstrip() + "\n"

    # JSON fallback: {"files":[{"path":"...","content":"..."}]}
    if not files:
        json_blob = _extract_json(response)
        if json_blob and "files" in json_blob:
            for item in json_blob["files"]:
                path = str(item.get("path", ""))
                content = str(item.get("content", ""))
                if path and content and _is_allowed(path):
                    files[path] = content if content.endswith("\n") else content + "\n"
    return files


def apply_files(files: dict[str, str]) -> list[str]:
    written: list[str] = []
    for rel_path, content in files.items():
        if not _is_allowed(rel_path):
            continue
        target = ROOT / rel_path
        if not target.exists():
            continue
        target.write_text(content, encoding="utf-8")
        written.append(rel_path)
    return written


def _extract_json(text: str) -> dict | None:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
