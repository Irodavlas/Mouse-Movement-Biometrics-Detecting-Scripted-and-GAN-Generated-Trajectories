import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from src.features.transform import KinematicsTransformer
from src.features.windowing import build_fixed_windows, split_users

#
'''
Reads the balabit train steps file we create from process_balabit.py, splits by user, fits the transform KinematicsTransformer on the training split
Then builds the fixed windows and saves everything
'''

def load_steps(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare fixed-length trajectory windows.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/balabit_train_steps.csv"),
        help="Path to processed Balabit step table (.csv or .parquet).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/processed/windows"),
        help="Directory to save window tensors and masks.",
    )
    parser.add_argument(
        "--scaler-path",
        type=Path,
        default=Path("artifacts/kinematics_transformer.joblib"),
        help="Where to save fitted KinematicsTransformer.",
    )
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--stride", type=int, default=32)
    parser.add_argument("--min-valid-steps", type=int, default=16)
    parser.add_argument("--min-dt", type=float, default=0.005)
    parser.add_argument("--clip-quantile", type=float, default=0.999)
    parser.add_argument("--val-users", nargs="*", default=None)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = load_steps(args.input)
    sort_cols = [c for c in ["user_id", "session_id", "traj_id", "seq_id", "t"] if c in df.columns]
    if sort_cols:
        df = df.sort_values(sort_cols).reset_index(drop=True)

    train_df, val_df, train_users, val_users = split_users(
        df, val_users=args.val_users, val_ratio=args.val_ratio, seed=args.seed
    )

    transformer = KinematicsTransformer(
        min_dt=args.min_dt, clip_quantile=args.clip_quantile
    ).fit(train_df)

    train_feat = transformer.transform(train_df)
    val_feat = transformer.transform(val_df)

    train_x, train_mask, train_w_users = build_fixed_windows(
        train_df,
        train_feat,
        seq_len=args.seq_len,
        stride=args.stride,
        min_valid_steps=args.min_valid_steps,
    )
    val_x, val_mask, val_w_users = build_fixed_windows(
        val_df,
        val_feat,
        seq_len=args.seq_len,
        stride=args.stride,
        min_valid_steps=args.min_valid_steps,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.scaler_path.parent.mkdir(parents=True, exist_ok=True)

    np.save(args.out_dir / "train_x.npy", train_x)
    np.save(args.out_dir / "train_mask.npy", train_mask)
    np.save(args.out_dir / "train_users.npy", train_w_users)
    np.save(args.out_dir / "val_x.npy", val_x)
    np.save(args.out_dir / "val_mask.npy", val_mask)
    np.save(args.out_dir / "val_users.npy", val_w_users)
    transformer.save(str(args.scaler_path))

    print(f"Train users ({len(train_users)}): {train_users}")
    print(f"Val users   ({len(val_users)}): {val_users}")
    print(f"Train windows: {train_x.shape}, Val windows: {val_x.shape}")
    print(f"Features ({len(transformer.feature_cols)}): {transformer.feature_cols}")


if __name__ == "__main__":
    main()