#!/usr/bin/env python3
"""Run LoopLlama testing loop: pytest + smoke checks."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str]) -> int:
    print("$", " ".join(cmd))
    result = subprocess.run(cmd, cwd=ROOT)
    return result.returncode


def main() -> int:
    cycles = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    for i in range(1, cycles + 1):
        print(f"\n=== Testing loop cycle {i}/{cycles} ===")
        code = run(["pytest", "-q"])
        if code != 0:
            return code
        code = run([sys.executable, "scripts/smoke_check.py"])
        if code != 0:
            return code
    print("\nTesting loop complete: all cycles passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
