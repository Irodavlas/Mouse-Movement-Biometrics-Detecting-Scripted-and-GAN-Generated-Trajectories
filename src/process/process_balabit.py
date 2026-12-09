"""
process_balabit.py
==================
Segments the raw Balabit session files into mouse *actions*, following
Antal & Egyed-Zsigmond, "Intrusion Detection Using Mouse Dynamics"
(arXiv:1810.04668), Section 3.1.1 / Fig. 2.

No features are computed here. Feature extraction lives in a separate file
and reads the table written by this script.

Pipeline (per session file)
---------------------------
1. CLEANING
   a. drop duplicated rows                        (paper: "duplicated entries were filtered out")
   b. drop scroll events                          (paper: scroll data is not used)
   c. out-of-screen coordinates -> previous coordinates
2. SEGMENTATION, pass 1 (cut at "Released")
   Every segment ends at a `Released` event.
     - previous event of that Released is `Pressed` -> segment ends in a PC action
     - otherwise                                    -> segment ends in a DD action
   Events after the last Released (no click at the end) are treated as MM material.
3. SEGMENTATION, pass 2 (isolate MM actions)
   Inside a segment, split wherever two consecutive events are more than
   TIME_GAP_S (10 s) apart. Every piece except the last is an MM action;
   the last piece is the PC (or DD) action the segment ends in.
4. FILTER
   Actions with fewer than MIN_EVENTS (4) events are dropped.
   Only action types in KEEP_TYPES (MM, PC) are written out; DD is still
   *counted* so the totals can be compared with Table 3 of the paper.

Output
------
One row per mouse EVENT (all events of every kept action, including the first),
so the paper's (x_i, y_i, t_i), i = 1..n triplets can be rebuilt exactly.

    traj_id      unique action id:  <user>_<session>_<action number, 5 digits>
    user_id, session_id, split ("training"/"test"), is_illegal (0/1, NaN if unlabelled)
    action_type  MM | PC
    seq_id       action number inside the session (1-based)
    event_idx    position of the event inside the action (0-based)
    state        Move / Pressed / Released   (kept for debugging and sanity checks)
    x, y, t      coordinates and client timestamp
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
RAW_ROOT = Path("data/raw/balabit")
LABELS_CSV = RAW_ROOT / "public_labels.csv"
OUT_CSV = Path("data/processed/balabit_actions.csv")

TIME_COL = "client timestamp"   # paper uses ctime for features; used here for the gap too
TIME_GAP_S = 10.0               # paper: 10 s threshold between consecutive events
MIN_EVENTS = 4                  # paper: actions with < 4 events are ignored
KEEP_TYPES = ("MM", "PC")       # DD is segmented (to get PC/MM right) but not exported

# The paper only says "big x, y coordinates" for out-of-window positions, it
# gives no number. Check the printed per-session replacement counts.
MAX_COORD = 4096

# Reference counts from Table 3 of the paper, used only for a sanity check.
PAPER_COUNTS = {
    "training": {"MM": 12828, "PC": 41610, "DD": 6467},
    "test": {"MM": 8597, "PC": 28677, "DD": 3867},
}


# --------------------------------------------------------------------------- #
# 1. Cleaning
# --------------------------------------------------------------------------- #
def clean_session(df: pd.DataFrame, max_coord: int = MAX_COORD) -> tuple[pd.DataFrame, int]:
    """Drop duplicates and scroll events, replace out-of-screen coordinates.

    Returns the cleaned frame (fresh 0..n-1 index, row order preserved) and the
    number of events whose coordinates were replaced.
    """
    # a) exact duplicate rows (all six fields), keep first occurrence
    df = df.drop_duplicates().reset_index(drop=True)

    # b) scroll events are not used by the paper
    is_scroll = (df["button"] == "Scroll") | (df["state"] == "Scroll")
    df = df.loc[~is_scroll].reset_index(drop=True)

    # c) out-of-screen -> previous valid coordinates (forward fill).
    #    If the very first event is out of screen there is no previous
    #    position, so that event is dropped.
    bad = (df["x"] < 0) | (df["x"] > max_coord) | (df["y"] < 0) | (df["y"] > max_coord)
    n_bad = int(bad.sum())
    if n_bad:
        df = df.astype({"x": float, "y": float})
        df.loc[bad, ["x", "y"]] = np.nan
        df[["x", "y"]] = df[["x", "y"]].ffill()
        df = df.dropna(subset=["x", "y"]).reset_index(drop=True)
    return df, n_bad


# --------------------------------------------------------------------------- #
# 2 + 3. Segmentation
# --------------------------------------------------------------------------- #
def _split_on_gap(t: np.ndarray, s: int, e: int, gap: float) -> list[tuple[int, int]]:
    """Split the inclusive index range [s, e] wherever t[i] - t[i-1] > gap."""
    if e <= s:
        return [(s, e)]
    new_piece_at = np.flatnonzero(np.diff(t[s : e + 1]) > gap) + s + 1
    starts = [s, *new_piece_at.tolist()]
    ends = [*(new_piece_at - 1).tolist(), e]
    return list(zip(starts, ends))


def segment_session(
    df: pd.DataFrame,
    gap: float = TIME_GAP_S,
    min_events: int = MIN_EVENTS,
    dd_prefix_as_mm: bool = True,
) -> list[tuple[str, int, int]]:
    """Return a list of (action_type, start_idx, end_idx), inclusive indices
    into the cleaned session frame, in chronological order.

    dd_prefix_as_mm
        A segment that ends in DD is [moves..., Pressed, Drag..., Released].
        The paper says a DD action *starts* with the Pressed event and that a
        segment may contain MM actions before its final PC/DD action, so the
        moves before the Pressed are treated as MM material (True, default)
        or discarded (False). The paper does not spell this out; compare the
        MM count against Table 3 to see which reading matches.
    """
    state = df["state"].to_numpy()
    t = df[TIME_COL].to_numpy(dtype=float)
    n = len(df)
    actions: list[tuple[str, int, int]] = []

    def emit(kind: str, s: int, e: int) -> None:
        if e - s + 1 >= min_events:
            actions.append((kind, s, e))

    # ---- pass 1: cut after every Released ---------------------------------
    segments: list[tuple[int, int, bool]] = []  # (start, end, ends_with_release)
    start = 0
    for r in np.flatnonzero(state == "Released"):
        segments.append((start, int(r), True))
        start = int(r) + 1
    if start < n:
        segments.append((start, n - 1, False))  # trailing events, no click

    for s, e, ends_with_release in segments:
        # type of the action the segment ends in
        if not ends_with_release:
            end_type = "MM"
        elif e - 1 >= 0 and state[e - 1] == "Pressed":
            end_type = "PC"
        else:
            end_type = "DD"

        if end_type == "DD":
            # [pre-moves][Pressed Drag... Released]: the DD part is never gap-split
            pressed = np.flatnonzero(state[s:e] == "Pressed")
            if pressed.size:
                p = s + int(pressed[-1])
                if dd_prefix_as_mm and p > s:
                    for a, b in _split_on_gap(t, s, p - 1, gap):
                        emit("MM", a, b)
                s = p
            emit("DD", s, e)
            continue

        # ---- pass 2: MM isolation via the time gap ------------------------
        pieces = _split_on_gap(t, s, e, gap)
        for i, (a, b) in enumerate(pieces):
            emit(end_type if i == len(pieces) - 1 else "MM", a, b)

    return actions


# --------------------------------------------------------------------------- #
# Event table
# --------------------------------------------------------------------------- #
def actions_to_events(
    df: pd.DataFrame,
    actions: list[tuple[str, int, int]],
    user_id: str,
    session_id: str,
    split: str,
    is_illegal: float,
    keep_types: tuple[str, ...] = KEEP_TYPES,
) -> pd.DataFrame:
    """One row per event of every kept action (first event included)."""
    kept = [(k, s, e) for k, s, e in actions if k in keep_types]
    if not kept:
        return pd.DataFrame()

    idx = np.concatenate([np.arange(s, e + 1) for _, s, e in kept])
    lengths = [e - s + 1 for _, s, e in kept]

    out = pd.DataFrame({
        "seq_id": np.repeat(np.arange(1, len(kept) + 1), lengths),
        "action_type": np.repeat([k for k, _, _ in kept], lengths),
        "event_idx": np.concatenate([np.arange(n) for n in lengths]),
        "state": df["state"].to_numpy()[idx],
        "x": df["x"].to_numpy(dtype=float)[idx],
        "y": df["y"].to_numpy(dtype=float)[idx],
        "t": df[TIME_COL].to_numpy(dtype=float)[idx],
    })
    out["user_id"] = user_id
    out["session_id"] = session_id
    out["split"] = split
    out["is_illegal"] = is_illegal
    out["traj_id"] = (
        user_id + "_" + session_id + "_" + out["seq_id"].astype(str).str.zfill(5)
    )
    cols = ["traj_id", "user_id", "session_id", "split", "is_illegal",
            "action_type", "seq_id", "event_idx", "state", "x", "y", "t"]
    return out[cols]


# --------------------------------------------------------------------------- #
# Dataset driver
# --------------------------------------------------------------------------- #
def load_labels(path: Path) -> dict[str, int]:
    if not path.exists():
        print(f"[WARN] label file not found: {path}")
        return {}
    lab = pd.read_csv(path)
    return dict(zip(lab["filename"], lab["is_illegal"]))


def session_files(raw_root: Path, split: str) -> list[Path]:
    return sorted(p for p in (raw_root / f"{split}_files").rglob("session*") if p.is_file())


def build_dataset(
    raw_root: Path,
    splits: list[str],
    labels_csv: Path,
    max_coord: int,
    dd_prefix_as_mm: bool,
) -> pd.DataFrame:
    labels = load_labels(labels_csv)
    frames: list[pd.DataFrame] = []
    totals = {s: Counter() for s in splits}

    for split in splits:
        for path in session_files(raw_root, split):
            user_id = path.parent.name
            session_id = path.stem.split("_")[1]

            df, n_bad = clean_session(pd.read_csv(path), max_coord)
            actions = segment_session(df, dd_prefix_as_mm=dd_prefix_as_mm)
            per_type = Counter(a[0] for a in actions)
            totals[split].update(per_type)

            # training sessions are all genuine; test sessions come from public_labels.csv
            if split == "training":
                is_illegal = 0
            else:
                is_illegal = labels.get(path.stem, np.nan)
                if np.isnan(is_illegal):
                    print(f"[WARN] no label for {path.stem}")

            print(f"{user_id} {session_id} [{split}] events={len(df)} "
                  f"coords_replaced={n_bad} MM={per_type['MM']} PC={per_type['PC']} DD={per_type['DD']}")

            events = actions_to_events(df, actions, user_id, session_id, split, is_illegal)
            if not events.empty:
                frames.append(events)

    # ---- sanity check against Table 3 of the paper ------------------------
    for split in splits:
        c, ref = totals[split], PAPER_COUNTS[split]
        print(f"\n[CHECK] {split}: ours MM={c['MM']} PC={c['PC']} DD={c['DD']} "
              f"| paper MM={ref['MM']} PC={ref['PC']} DD={ref['DD']}")

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def main() -> None:
    ap = argparse.ArgumentParser(description="Segment Balabit sessions into MM / PC actions.")
    ap.add_argument("--raw-root", type=Path, default=RAW_ROOT)
    ap.add_argument("--labels", type=Path, default=LABELS_CSV)
    ap.add_argument("--out", type=Path, default=OUT_CSV)
    ap.add_argument("--splits", nargs="+", default=["training"], choices=["training", "test"],
                    help="Which parts of the dataset to process (default: training only).")
    ap.add_argument("--max-coord", type=int, default=MAX_COORD,
                    help="x/y above this (or below 0) counts as out-of-screen.")
    ap.add_argument("--drop-dd-prefix", action="store_true",
                    help="Discard the moves before a Pressed in DD segments instead of "
                         "keeping them as MM actions.")
    args = ap.parse_args()

    dataset = build_dataset(args.raw_root, args.splits, args.labels,
                            args.max_coord, dd_prefix_as_mm=not args.drop_dd_prefix)
    if dataset.empty:
        print("No actions produced.")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(args.out, index=False)
    print(f"\nSaved {len(dataset)} events from {dataset['traj_id'].nunique()} actions -> {args.out}")
    print(dataset.groupby("action_type")["traj_id"].nunique().rename("actions"))


if __name__ == "__main__":
    main()