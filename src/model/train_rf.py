"""
src/model/train_rf.py
=====================
Train one binary Random Forest per user (genuine vs. impostor), as in
Section 4.2 and 5 of Antal & Egyed-Zsigmond (arXiv:1810.04668).

Training set of user i (balanced, Section 4.2)
----------------------------------------------
    * positives : all N_i genuine actions of user i (training part of Balabit)
    * negatives : N_i / (n-1) actions randomly drawn from EACH of the other
                  n-1 users  ->  about N_i impostor actions in total

What the script does for every user
-----------------------------------
    1. Scenario A  - 10-fold cross-validation on the balanced training set
                     (paper Table 5: ACC, AUC, FNR, FPR; threshold 0.5)
    2. Fit the final forest on the whole balanced training set and save it to
       model/rf_<user>[_<type>].joblib
    3. Scenario B  - if test actions are available, score them with the saved
                     model (paper Table 9).  For user u, the test actions of
                     u's own sessions are positives when is_illegal == 0 and
                     negatives when is_illegal == 1.
    4. Write model/metrics_A.csv and model/metrics_B.csv with per-user rows
       plus mean / std.

Which rows are "training" and which are "test"?
-----------------------------------------------
    * if the features CSV has a column `split` with values train / test, it is used
      (change the name with --split-col);
    * otherwise, if `is_illegal` exists and contains NaN, rows with NaN are
      training (legal by construction) and the rest are test;
    * otherwise everything is treated as training and only Scenario A runs.
    The detected counts are printed - check them.

Run (from the project root)
    python src/model/train_rf.py
    python src/model/train_rf.py --users user7 user9 --folds 5       # quick test
    python src/model/train_rf.py --action-type PC                    # PC-only models (Sec. 5.3.2)
    python src/model/train_rf.py --skip-cv                           # only fit + save + Scenario B

Load a saved model later
    bundle = joblib.load("model/rf_user7.joblib")
    bundle["model"].predict_proba(X[bundle["features"]])[:, 1]       # P(genuine)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "features"))
from mouse_features import FEATURE_NAMES, TYPE_CODES      # noqa: E402

DEFAULT_IN = Path("data/processed/balabit_features.csv")
DEFAULT_OUT = Path("model")
META_COLS = ["traj_id", "user_id", "session_id", "is_illegal", "split"]


# --------------------------------------------------------------------------- #
# Data preparation
# --------------------------------------------------------------------------- #
def load_features(csv: Path, action_type: str | None) -> tuple[pd.DataFrame, list[str]]:
    """Read the features CSV, make `type_of_action` numeric, return (df, feature columns)."""
    df = pd.read_csv(csv)
    missing = {"user_id", *FEATURE_NAMES} - set(df.columns)
    if missing:
        sys.exit(f"Missing columns in {csv}: {sorted(missing)}")

    toa = df["type_of_action"]                       # string or already 0/1/2
    if pd.api.types.is_numeric_dtype(toa):
        toa = toa.map({v: k for k, v in TYPE_CODES.items()})
    df["type_of_action"] = toa

    feats = list(FEATURE_NAMES)
    if action_type:
        df = df[df["type_of_action"] == action_type].copy()
        feats.remove("type_of_action")               # constant -> useless
        print(f"Using only {action_type} actions: {len(df):,}")
    else:
        feats_type = df["type_of_action"].map(TYPE_CODES)
        df["type_of_action"] = feats_type
    return df, feats


def split_train_test(df: pd.DataFrame, split_col: str) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Return (train, test); test is None when it cannot be identified."""
    if split_col in df.columns:
        s = df[split_col].astype(str).str.strip().str.lower()
        train = df[s.isin(["train", "training"])]
        test = df[s.isin(["test", "testing"])]
        how = f"column '{split_col}'"
    elif "is_illegal" in df.columns and df["is_illegal"].isna().any():
        mask = df["is_illegal"].isna()
        train, test = df[mask], df[~mask]
        how = "is_illegal (NaN = training)"
    else:
        print("WARNING: cannot tell train from test rows -> all rows are used as training, "
              "Scenario B skipped. Add a 'split' column to the features CSV to enable it.")
        return df, None
    print(f"Train/test split from {how}: {len(train):,} train, {len(test):,} test actions")
    return train, (test if len(test) else None)


def balanced_set(train: pd.DataFrame, user: str, rng: np.random.Generator):
    """Genuine actions of `user` + N_i/(n-1) impostor actions from every other user."""
    genuine = train[train["user_id"] == user]
    others = sorted(set(train["user_id"]) - {user})
    per_user = int(round(len(genuine) / len(others)))
    parts = [genuine.assign(_y=1)]
    for u in others:
        pool = train[train["user_id"] == u]
        k = min(per_user, len(pool))                  # a user with too few actions gives all
        parts.append(pool.sample(n=k, random_state=int(rng.integers(2**31 - 1))).assign(_y=0))
    data = pd.concat(parts, ignore_index=True)
    return data, int((data["_y"] == 1).sum()), int((data["_y"] == 0).sum())


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def metrics(y_true: np.ndarray, p_genuine: np.ndarray, thr: float = 0.5) -> dict:
    """ACC (%), AUC, FNR, FPR  -  positive class = genuine user."""
    pred = p_genuine >= thr
    pos, neg = y_true == 1, y_true == 0
    return dict(
        ACC=100.0 * float(np.mean(pred == pos)),
        AUC=float(roc_auc_score(y_true, p_genuine)) if pos.any() and neg.any() else np.nan,
        FNR=float(np.mean(~pred[pos])) if pos.any() else np.nan,    # genuine rejected
        FPR=float(np.mean(pred[neg])) if neg.any() else np.nan,     # impostor accepted
    )


def add_summary(rows: list[dict]) -> pd.DataFrame:
    tab = pd.DataFrame(rows)
    num = tab.select_dtypes("number")
    summary = pd.DataFrame([num.mean().rename("Avg"), num.std().rename("Std")])
    summary.insert(0, "user", summary.index)
    return pd.concat([tab, summary], ignore_index=True)


def make_rf(args) -> RandomForestClassifier:
    # Weka's RandomForest default is 100 trees, unlimited depth, ~log2(F)+1 features
    return RandomForestClassifier(n_estimators=args.trees, max_features="sqrt",
                                  n_jobs=-1, random_state=args.seed)


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="Train per-user Random Forests (genuine vs impostor).")
    ap.add_argument("--features", type=Path, default=DEFAULT_IN, help="features CSV")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="directory for models + metrics")
    ap.add_argument("--users", nargs="+", help="only these users, e.g. user7 user9")
    ap.add_argument("--action-type", choices=["MM", "PC", "DD"], help="train on one action type only")
    ap.add_argument("--split-col", default="split", help="column with train/test labels")
    ap.add_argument("--folds", type=int, default=10, help="CV folds for Scenario A")
    ap.add_argument("--trees", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-cv", action="store_true", help="skip the Scenario A cross-validation")
    args = ap.parse_args()

    if not args.features.exists():
        sys.exit(f"Features file not found: {args.features} (run extract_features.py first)")
    args.out.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.action_type}" if args.action_type else ""

    df, feats = load_features(args.features, args.action_type)
    train, test = split_train_test(df, args.split_col)
    users = args.users or sorted(train["user_id"].unique())
    print(f"{len(feats)} features, {train['user_id'].nunique()} users in training part\n")

    rng = np.random.default_rng(args.seed)
    rows_a, rows_b = [], []

    for user in users:
        data, n_pos, n_neg = balanced_set(train, user, rng)
        X, y = data[feats].to_numpy(), data["_y"].to_numpy()
        info = dict(user=user, n_genuine=n_pos, n_impostor=n_neg)

        # Scenario A: k-fold CV on the balanced training set
        if not args.skip_cv:
            cv = StratifiedKFold(args.folds, shuffle=True, random_state=args.seed)
            p = cross_val_predict(make_rf(args), X, y, cv=cv, method="predict_proba")[:, 1]
            m = metrics(y, p)
            rows_a.append({**info, **m})
            print(f"[A] {user:8s} ACC {m['ACC']:6.2f}  AUC {m['AUC']:.4f}  "
                  f"FNR {m['FNR']:.4f}  FPR {m['FPR']:.4f}   (+{n_pos} / -{n_neg})")

        # final model on the whole balanced training set
        model = make_rf(args).fit(X, y)
        path = args.out / f"rf_{user}{suffix}.joblib"
        joblib.dump({"model": model, "features": feats, "user": user,
                     "action_type": args.action_type, "type_codes": TYPE_CODES}, path)

        # Scenario B: this user's test sessions (is_illegal 0 = genuine, 1 = impostor)
        if test is not None and "is_illegal" in test.columns:
            t = test[(test["user_id"] == user) & test["is_illegal"].notna()]
            if len(t):
                yt = (1 - t["is_illegal"].astype(int)).to_numpy()
                m = metrics(yt, model.predict_proba(t[feats].to_numpy())[:, 1])
                rows_b.append({"user": user, "n_genuine": int(yt.sum()),
                               "n_impostor": int((yt == 0).sum()), **m})
                print(f"[B] {user:8s} ACC {m['ACC']:6.2f}  AUC {m['AUC']:.4f}  "
                      f"FNR {m['FNR']:.4f}  FPR {m['FPR']:.4f}")

    for name, rows in (("A", rows_a), ("B", rows_b)):
        if rows:
            tab = add_summary(rows)
            tab.to_csv(args.out / f"metrics_{name}{suffix}.csv", index=False)
            print(f"\nScenario {name} summary:\n"
                  f"{tab.tail(2)[['user', 'ACC', 'AUC', 'FNR', 'FPR']].round(4).to_string(index=False)}")
    print(f"\nModels saved in {args.out}/")


if __name__ == "__main__":
    main()