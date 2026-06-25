"""Git checkpoint helpers for safe overnight repairs."""

from __future__ import annotations

import subprocess
from datetime import datetime
from pathlib import Path

# LoopLlama project root (parent of backend/)
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True, check=check)


def ensure_git_repo() -> None:
    if is_git_repo():
        return
    _run(["git", "init"])
    _run(["git", "add", "backend/app", "backend/tests", "backend/scripts", "frontend", "README.md", ".gitignore", ".env.example"])
    _run(["git", "commit", "-m", "overnight: initial baseline"], check=False)


def is_git_repo() -> bool:
    result = _run(["git", "rev-parse", "--is-inside-work-tree"], check=False)
    return result.returncode == 0 and result.stdout.strip() == "true"


def create_overnight_branch() -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    branch = f"loopllama/overnight-{stamp}"
    _run(["git", "checkout", "-b", branch])
    return branch


def checkpoint(message: str) -> str:
    _run(["git", "add", "backend/app", "backend/tests", "backend/scripts", "README.md"])
    result = _run(["git", "commit", "-m", message], check=False)
    if result.returncode != 0:
        return "no_changes"
    rev = _run(["git", "rev-parse", "HEAD"]).stdout.strip()
    return rev


def revert_to(revision: str) -> None:
    if revision == "no_changes":
        return
    _run(["git", "reset", "--hard", revision])


def current_revision() -> str | None:
    result = _run(["git", "rev-parse", "HEAD"], check=False)
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def resolve_revision(revision: str) -> str:
    if revision != "no_changes":
        return revision
    return current_revision() or "no_changes"


def diff_revisions(from_revision: str, to_revision: str = "HEAD") -> str:
    if from_revision == "no_changes":
        return ""
    result = _run(["git", "diff", from_revision, to_revision], check=False)
    return result.stdout or ""


def changed_files_since(revision: str) -> list[str]:
    if revision == "no_changes":
        return []
    result = _run(["git", "diff", "--name-only", revision, "HEAD"], check=False)
    if result.returncode != 0:
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]
