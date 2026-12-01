import argparse
from pathlib import Path
import numpy as np


def check_split(name: str, x: np.ndarray, mask: np.ndarray, users: np.ndarray) -> None:
    assert x.ndim == 3, f"{name}: expected 3D x, got {x.shape}"
    assert mask.ndim == 2, f"{name}: expected 2D mask, got {mask.shape}"
    assert x.shape[:2] == mask.shape, f"{name}: shape mismatch {x.shape} vs {mask.shape}"
    assert len(users) == len(x), f"{name}: users length mismatch {len(users)} vs {len(x)}"
    assert np.isfinite(x).all(), f"{name}: non-finite values found in x"
    assert mask.dtype == bool, f"{name}: mask must be bool, got {mask.dtype}"

    lengths = mask.sum(axis=1)
    assert (lengths >= 1).all(), f"{name}: found empty window"

    padded_vals = x[~mask]
    max_pad_abs = float(np.max(np.abs(padded_vals))) if padded_vals.size > 0 else 0.0
    assert max_pad_abs == 0.0, f"{name}: padded steps not zeroed (max abs={max_pad_abs})"

    valid_vals = x[mask]
    means = valid_vals.mean(axis=0)
    stds = valid_vals.std(axis=0)
    mins = valid_vals.min(axis=0)
    maxs = valid_vals.max(axis=0)

    unique_users, counts = np.unique(users, return_counts=True)
    print(f"=== {name} ===")
    print(f"Windows: {x.shape}, valid steps/win min/mean/max: {lengths.min()}/{lengths.mean():.1f}/{lengths.max()}")
    print("Windows per user:", dict(zip(unique_users.tolist(), counts.tolist())))
    for i in range(x.shape[2]):
        print(
            f"  feat[{i:02d}]: mean={means[i]:+6.3f}  std={stds[i]:6.3f}  "
            f"min={mins[i]:+7.3f}  max={maxs[i]:+7.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Sanity check prepared window arrays.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/windows"))
    args = parser.parse_args()

    train_x = np.load(args.data_dir / "train_x.npy")
    train_mask = np.load(args.data_dir / "train_mask.npy")
    train_users = np.load(args.data_dir / "train_users.npy")

    val_x = np.load(args.data_dir / "val_x.npy")
    val_mask = np.load(args.data_dir / "val_mask.npy")
    val_users = np.load(args.data_dir / "val_users.npy")

    check_split("train", train_x, train_mask, train_users)
    check_split("val", val_x, val_mask, val_users)
    print("All sanity checks passed.")


if __name__ == "__main__":
    main()