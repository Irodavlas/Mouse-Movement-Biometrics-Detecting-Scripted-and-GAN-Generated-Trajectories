import numpy as np
import pandas as pd


def split_users(
    df: pd.DataFrame,
    val_users: list[str] | None = None,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    users = sorted(df["user_id"].astype(str).unique())
    if val_users is not None:
        val_set = set(val_users)
    else:
        rng = np.random.default_rng(seed)
        n_val = max(1, int(round(len(users) * val_ratio)))
        val_set = set(rng.choice(users, size=n_val, replace=False).tolist())

    train_list = [u for u in users if u not in val_set]
    val_list = [u for u in users if u in val_set]

    train_df = df[df["user_id"].astype(str).isin(train_list)].copy()
    val_df = df[df["user_id"].astype(str).isin(val_list)].copy()
    return train_df, val_df, train_list, val_list


def build_fixed_windows(
    df: pd.DataFrame,
    features: np.ndarray,
    seq_len: int = 64,
    stride: int = 32,
    min_valid_steps: int = 16,
    group_col: str = "traj_id",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_features = features.shape[1]
    windows: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    user_ids: list[str] = []

    user_col = df["user_id"].astype(str).to_numpy()
    for _, idx in df.groupby(group_col, sort=False).indices.items():
        pos = np.asarray(idx)
        seq = features[pos]
        user = user_col[pos[0]]
        length = len(seq)

        if length < min_valid_steps:
            continue

        starts = (
            [0]
            if length <= seq_len
            else list(range(0, length - min_valid_steps + 1, stride))
        )
        for start in starts:
            chunk = seq[start : start + seq_len]
            valid_len = len(chunk)
            win = np.zeros((seq_len, n_features), dtype=np.float32)
            mask = np.zeros(seq_len, dtype=bool)
            win[:valid_len] = chunk
            mask[:valid_len] = True
            windows.append(win)
            masks.append(mask)
            user_ids.append(user)

            if start + seq_len >= length:
                break

    if not windows:
        return (
            np.empty((0, seq_len, n_features), dtype=np.float32),
            np.empty((0, seq_len), dtype=bool),
            np.empty((0,), dtype=str),
        )

    return np.stack(windows), np.stack(masks), np.asarray(user_ids)