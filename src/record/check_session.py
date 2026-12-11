#!/usr/bin/env python3
"""Check recorded sessions against process_balabit.py.

Usage: python src/record/check_session.py [data/raw/local]
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import pandas as pd

# src/record/check_session.py -> src/process/process_balabit.py
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "process"))
from process_balabit import (MAX_COORD, clean_session, segment_session,  # noqa: E402
                             session_files)

COLUMNS = ["record timestamp", "client timestamp", "button", "state", "x", "y"]


def check(path: Path) -> list[str]:
    raw = pd.read_csv(path)
    if list(raw.columns) != COLUMNS:
        return [f"wrong header: {list(raw.columns)}"]

    problems = []
    if not (raw["client timestamp"].diff().dropna() > 0).all():
        problems.append("client timestamp is not strictly increasing")
    if not set(raw["state"]) <= {"Move", "Pressed", "Released", "Drag", "Up", "Down"}:
        problems.append(f"unknown states: {set(raw['state'])}")

    df, n_bad = clean_session(raw, MAX_COORD)
    n_scroll = int((raw["button"] == "Scroll").sum())
    if n_bad:
        problems.append(f"{n_bad} out-of-screen coordinates")
    if len(df) != len(raw) - n_scroll:
        problems.append("clean_session removed non-scroll rows")

    actions = segment_session(df)
    kinds = Counter(kind for kind, _, _ in actions)
    print(f"{path}: rows={len(raw)} states={dict(raw['state'].value_counts())}")
    print(f"    actions: MM={kinds['MM']} PC={kinds['PC']} DD={kinds['DD']}")
    if not actions:
        problems.append("no actions: record longer, with some movement and clicks")
    return problems


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw/local")
    files = session_files(root, "training")
    if not files:
        sys.exit(f"No session files under {root}/training_files")

    failed = False
    for path in files:
        for problem in check(path):
            failed = True
            print(f"    FAIL {path.name}: {problem}")
    print("FAILED" if failed else "OK")
    sys.exit(int(failed))


if __name__ == "__main__":
    main()