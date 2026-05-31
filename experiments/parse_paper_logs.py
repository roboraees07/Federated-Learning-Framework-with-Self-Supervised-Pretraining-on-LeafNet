#!/usr/bin/env python3
"""Scan paper_runs/*/log.txt and print best test_acc1 per experiment directory."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def best_acc(log_path: Path) -> float | None:
    best = None
    if not log_path.is_file():
        return None
    for line in log_path.read_text().splitlines():
        line = line.strip()
        if not line or '"test_acc1"' not in line:
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        v = d.get("test_acc1")
        if v is not None:
            best = v if best is None else max(best, v)
    return best


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "paper_runs")
    if not root.is_dir():
        print("No such dir:", root)
        sys.exit(1)
    rows = []
    for sub in sorted(root.iterdir()):
        if not sub.is_dir():
            continue
        b = best_acc(sub / "log.txt")
        rows.append((sub.name, b))
    print(f"{'experiment':<40} {'best_test_acc1_%':>18}")
    for name, b in rows:
        print(f"{name:<40} {b if b is not None else 'N/A':>18}")


if __name__ == "__main__":
    main()
