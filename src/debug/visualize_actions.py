"""
debug/visualize_action.py
=========================
Plots one mouse action from the CSV written by process_balabit.py in the style
of Fig. 1 of Antal & Egyed-Zsigmond (arXiv:1810.04668):

    * screen coordinates (origin top-left, Y pointing down, X axis on top)
    * green squares for the events P2..Pn-1, red squares for P1 and Pn
    * P1..P5 and Pn labelled
    * dotted guide lines from P1, P2 and Pn to the axes (x1, x2, xn / y1, y2, yn)

Which action
------------
    (nothing)             a random action
    --seed 7              a reproducible random action
    --index 1234          the 1234th action of the (filtered) file, 0-based
    --traj-id user7_0123456789_00042

Filters (applied before random / index selection)
    --type MM|PC    --user user7    --session 0123456789    --min-events 10

Output
    shown in a window by default; --save out.png saves it instead (add --show
    to do both).

Examples (from the project root)
    python debug/visualize_action.py
    python debug/visualize_action.py --type PC --user user12 --seed 3
    python debug/visualize_action.py --index 100 --save debug/a100.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEFAULT_CSV = Path("data/processed/balabit_actions.csv")
GREEN, RED = "#4c9a2a", "#e0201b"


# --------------------------------------------------------------------------- #
# Selection
# --------------------------------------------------------------------------- #
def load_actions(csv: Path) -> pd.DataFrame:
    cols = ["traj_id", "user_id", "session_id", "action_type", "event_idx",
            "state", "x", "y", "t"]
    return pd.read_csv(csv, usecols=lambda c: c in cols or c == "is_illegal")


def pick_action(df: pd.DataFrame, args: argparse.Namespace) -> str:
    """Return the traj_id of the action to draw."""
    if args.traj_id:
        if args.traj_id not in set(df["traj_id"].unique()):
            raise SystemExit(f"traj_id not found: {args.traj_id}")
        return args.traj_id

    sel = df
    if args.type:
        sel = sel[sel["action_type"] == args.type]
    if args.user:
        sel = sel[sel["user_id"] == args.user]
    if args.session:
        sel = sel[sel["session_id"].astype(str) == args.session]

    sizes = sel.groupby("traj_id", sort=False).size()        # file order kept
    sizes = sizes[sizes >= args.min_events]
    if sizes.empty:
        raise SystemExit("No action matches the filters.")

    if args.index is not None:
        if not 0 <= args.index < len(sizes):
            raise SystemExit(f"--index must be in [0, {len(sizes) - 1}] for these filters")
        return sizes.index[args.index]

    rng = np.random.default_rng(args.seed)
    return sizes.index[rng.integers(len(sizes))]


# --------------------------------------------------------------------------- #
# Plot
# --------------------------------------------------------------------------- #
def _merged_ticks(pairs: list[tuple[float, str]]) -> tuple[list[float], list[str]]:
    """Merge labels that fall on the same pixel value: 'x1', 'x2' -> 'x1=x2'."""
    merged: dict[float, list[str]] = {}
    for value, label in pairs:
        merged.setdefault(value, []).append(label)
    values = sorted(merged)
    return values, ["=".join(merged[v]) for v in values]


def plot_action(a: pd.DataFrame, n_labelled: int = 5, guides: bool = True):
    a = a.sort_values("event_idx")
    x, y, t = a["x"].to_numpy(), a["y"].to_numpy(), a["t"].to_numpy()
    n = len(a)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(x, y, marker="s", s=28, color=GREEN, zorder=3)
    ax.scatter([x[0], x[-1]], [y[0], y[-1]], marker="s", s=70, color=RED, zorder=4)

    # screen coordinates: Y down, X axis drawn on top (as in the paper)
    ax.invert_yaxis()
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_aspect("equal", adjustable="datalim")
    ax.margins(0.12)
    ax.grid(alpha=0.15)

    # point labels: P1..P5 (or fewer), then Pn
    first = list(range(min(n_labelled, n - 1)))
    for i in first:
        ax.annotate(rf"$P_{{{i + 1}}}$", (x[i], y[i]), xytext=(-12, 8) if i == 0 else (6, 6),
                    textcoords="offset points", fontsize=11, zorder=5)
    ax.annotate(rf"$P_{{n}}$", (x[-1], y[-1]), xytext=(8, -4),
                textcoords="offset points", fontsize=11, zorder=5)

    # dotted guide lines to the axes (x1, x2, xn / y1, y2, yn)
    if guides and n >= 2:
        x_top, y_left = ax.get_ylim()[1], ax.get_xlim()[0]   # top / left edge values
        xticks = [(x[0], "$x_1$"), (x[1], "$x_2$"), (x[-1], "$x_n$")]
        yticks = [(y[0], "$y_1$"), (y[1], "$y_2$"), (y[-1], "$y_n$")]
        for idx in (0, 1, n - 1):
            ax.vlines(x[idx], x_top, y[idx], colors="k", linestyles=":", linewidth=0.8, zorder=1)
            ax.hlines(y[idx], y_left, x[idx], colors="k", linestyles=":", linewidth=0.8, zorder=1)
        xv, xl = _merged_ticks(xticks)
        yv, yl = _merged_ticks(yticks)
        ax.set_xticks(xv, xl)
        ax.set_yticks(yv, yl)

    dist = float(np.hypot(x[-1] - x[0], y[-1] - y[0]))
    ends_click = a["state"].iloc[-1] == "Released"
    ax.set_title(
        f"{a['traj_id'].iloc[0]}   |   {a['action_type'].iloc[0]}"
        f"{' (ends with click)' if ends_click else ''}\n"
        f"n = {n} events, duration = {t[-1] - t[0]:.2f} s, end-to-end = {dist:.0f} px",
        pad=34, fontsize=10,
    )
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="Visualise one segmented mouse action.")
    ap.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    ap.add_argument("--traj-id", help="exact action id, e.g. user7_0123456789_00042")
    ap.add_argument("--index", type=int, help="0-based index among the (filtered) actions")
    ap.add_argument("--seed", type=int, help="seed for the random pick")
    ap.add_argument("--type", choices=["MM", "PC", "DD"], help="only this action type")
    ap.add_argument("--user", help="only this user, e.g. user12")
    ap.add_argument("--session", help="only this session id (digits)")
    ap.add_argument("--min-events", type=int, default=4, help="only actions with >= this many events")
    ap.add_argument("--labelled", type=int, default=5, help="how many leading points get a P_i label")
    ap.add_argument("--no-guides", action="store_true", help="hide the dotted x1/x2/xn, y1/y2/yn guides")
    ap.add_argument("--save", type=Path, help="save the figure to this path")
    ap.add_argument("--show", action="store_true", help="open a window even when --save is used")
    args = ap.parse_args()

    df = load_actions(args.csv)
    traj_id = pick_action(df, args)
    action = df[df["traj_id"] == traj_id]
    print(f"Selected {traj_id}: {action['action_type'].iloc[0]}, {len(action)} events")

    fig = plot_action(action, n_labelled=args.labelled, guides=not args.no_guides)
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.save, dpi=150)
        print(f"Saved -> {args.save}")
    if args.show or not args.save:
        plt.show()


if __name__ == "__main__":
    main()