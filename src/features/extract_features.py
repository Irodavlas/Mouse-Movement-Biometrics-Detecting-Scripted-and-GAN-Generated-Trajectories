"""
src/features/extract_features.py
================================
Compute the 39 features of Antal & Egyed-Zsigmond (arXiv:1810.04668, Table 4)
for every mouse action in the CSV produced by process_balabit.py.

Input  (long format, one row per mouse EVENT)
    data/processed/balabit_actions.csv
    required columns : traj_id, action_type, event_idx, x, y, t
    any other column that is constant per action (user_id, session_id,
    is_illegal, split, ...) is copied to the output unchanged.

Output (one row per ACTION)
    data/processed/balabit_features.csv
    = [metadata columns] + [39 features]   (see mouse_features.FEATURE_NAMES)

Run (from the project root)
    python src/features/extract_features.py
    python src/features/extract_features.py --csv data/processed/balabit_actions.csv \
                                            --out data/processed/balabit_features.csv
    python src/features/extract_features.py --numeric-type      # MM/PC/DD -> 0/1/2
    python src/features/extract_features.py --limit 500         # quick test

The computation of the features themselves lives in mouse_features.py.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from mouse_features import FEATURE_NAMES, SHARP_ANGLE_TH, compute_action_features

try:                                    # optional progress bar
    from tqdm import tqdm
except ImportError:                     # pragma: no cover
    tqdm = None

DEFAULT_IN = Path("data/processed/balabit_actions.csv")
DEFAULT_OUT = Path("data/processed/balabit_features.csv")
REQUIRED = {"traj_id", "action_type", "event_idx", "x", "y", "t"}
EVENT_LEVEL = {"event_idx", "state", "x", "y", "t", "action_type"}   # not metadata


def extract_all(df: pd.DataFrame, *, numeric_type: bool, sharp_th: float,
                sharp_use_abs: bool, limit: int | None = None) -> pd.DataFrame:
    """Loop over the actions of `df` and return one feature row per action."""
    rows, skipped = [], Counter()
    groups = df.groupby("traj_id", sort=False)          # keeps file order
    it = groups
    if tqdm is not None:
        it = tqdm(groups, total=groups.ngroups, desc="actions", unit="act")

    for k, (traj_id, g) in enumerate(it):
        if limit is not None and k >= limit:
            break
        if not g["event_idx"].is_monotonic_increasing:
            g = g.sort_values("event_idx")
        if len(g) < 2:
            skipped["fewer than 2 events"] += 1
            continue
        feats = compute_action_features(
            g["x"].to_numpy(), g["y"].to_numpy(), g["t"].to_numpy(),
            g["action_type"].iloc[0],
            numeric_type=numeric_type, sharp_th=sharp_th, sharp_use_abs=sharp_use_abs,
        )
        rows.append({"traj_id": traj_id, **feats})

    if skipped:
        print(f"Skipped actions: {dict(skipped)}")
    return pd.DataFrame(rows, columns=["traj_id", *FEATURE_NAMES])


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute the 39 paper features per mouse action.")
    ap.add_argument("--csv", type=Path, default=DEFAULT_IN, help="actions CSV (event level)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="features CSV (action level)")
    ap.add_argument("--numeric-type", action="store_true",
                    help="encode type_of_action as MM=0, PC=1, DD=2 (default: string)")
    ap.add_argument("--sharp-th", type=float, default=SHARP_ANGLE_TH,
                    help="threshold for num_critical_points (paper: 0.0005)")
    ap.add_argument("--sharp-abs", action="store_true",
                    help="count |theta| < threshold instead of theta < threshold")
    ap.add_argument("--limit", type=int, help="only process the first N actions (testing)")
    args = ap.parse_args()

    if not args.csv.exists():
        sys.exit(f"Input file not found: {args.csv}\n"
                 f"Run process_balabit.py first or pass --csv.")

    df = pd.read_csv(args.csv)
    missing = REQUIRED - set(df.columns)
    if missing:
        sys.exit(f"Missing columns in {args.csv}: {sorted(missing)}")
    print(f"Read {len(df):,} events, {df['traj_id'].nunique():,} actions from {args.csv}")

    feats = extract_all(df, numeric_type=args.numeric_type, sharp_th=args.sharp_th,
                        sharp_use_abs=args.sharp_abs, limit=args.limit)

    # attach metadata (user_id, session_id, is_illegal, ...), one row per action
    meta_cols = [c for c in df.columns if c not in EVENT_LEVEL]
    meta = df.drop_duplicates("traj_id")[meta_cols]
    out = meta.merge(feats, on="traj_id", how="inner")

    numeric = out[FEATURE_NAMES].select_dtypes(include=[np.number])
    n_bad = int((~np.isfinite(numeric.to_numpy())).sum())
    if n_bad:
        print(f"WARNING: {n_bad} non-finite feature values found")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"Wrote {len(out):,} actions x {len(FEATURE_NAMES)} features -> {args.out}")
    print(out["type_of_action"].value_counts().to_string() if "type_of_action" in out else "")


if __name__ == "__main__":
    main()