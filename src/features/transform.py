from dataclasses import dataclass
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


LOG1P_POS_COLS = ["dt_eff", "speed"]
SIGNED_LOG1P_COLS = ["dx", "dy", "acceleration", "jerk"]
PASSTHROUGH_COLS = ["is_zero_dt", "dir_sin", "dir_cos", "ang_sin", "ang_cos"]


@dataclass
class KinematicsTransformer:
    min_dt: float = 0.005
    clip_quantile: float = 0.999
    scaler: StandardScaler | None = None
    clip_bounds_: dict[str, tuple[float, float]] | None = None

    @property
    def feature_cols(self) -> list[str]:
        return LOG1P_POS_COLS + SIGNED_LOG1P_COLS + PASSTHROUGH_COLS
    
    def _grouped_diff_rate(
        self, df: pd.DataFrame, values: np.ndarray, dt_eff: np.ndarray, dt_raw: np.ndarray
    ) -> np.ndarray:
        rate = np.zeros_like(values, dtype=np.float64)
        if "traj_id" not in df.columns:
            diff = np.diff(values, prepend=values[0])
            rate = diff / dt_eff
            return np.where(dt_raw <= 0.0, 0.0, rate)

        for _, idx in df.groupby("traj_id", sort=False).indices.items():
            pos = np.asarray(idx)
            v = values[pos]
            d = np.diff(v, prepend=v[0])
            r = d / dt_eff[pos]
            r = np.where(dt_raw[pos] <= 0.0, 0.0, r)
            rate[pos] = r
        return rate
    
    def compute_clean_features(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        dt_raw = df["dt_raw"].to_numpy(dtype=np.float64)

        out["is_zero_dt"] = (dt_raw <= 0.0).astype(np.float32)
        dt_eff = np.maximum(dt_raw, self.min_dt)
        out["dt_eff"] = dt_eff

        dx = df["dx"].to_numpy(dtype=np.float64)
        dy = df["dy"].to_numpy(dtype=np.float64)
        dist = np.hypot(dx, dy)

        speed = dist / dt_eff
        # Zero out instantaneous rate spikes on duplicate timestamps
        speed = np.where(dt_raw <= 0.0, 0.0, speed)

        acc = self._grouped_diff_rate(df, speed, dt_eff, dt_raw)
        acc = np.where(dt_raw <= 0.0, 0.0, acc)

        jerk = self._grouped_diff_rate(df, acc, dt_eff, dt_raw)
        jerk = np.where(dt_raw <= 0.0, 0.0, jerk)

        out["dx"] = dx
        out["dy"] = dy
        out["speed"] = speed
        out["acceleration"] = acc
        out["jerk"] = jerk

        direction = df["direction"].to_numpy(dtype=np.float64)
        angle_change = df["angle_change"].to_numpy(dtype=np.float64)
        out["dir_sin"] = np.sin(direction)
        out["dir_cos"] = np.cos(direction)
        out["ang_sin"] = np.sin(angle_change)
        out["ang_cos"] = np.cos(angle_change)

        return out

    def _nonlinear_transform(self, feat_df: pd.DataFrame) -> pd.DataFrame:
        t = feat_df.copy()
        for col in LOG1P_POS_COLS:
            t[col] = np.log1p(np.maximum(t[col].to_numpy(), 0.0))
        for col in SIGNED_LOG1P_COLS:
            x = t[col].to_numpy()
            t[col] = np.sign(x) * np.log1p(np.abs(x))
        return t

    def fit(self, df_train: pd.DataFrame) -> "KinematicsTransformer":
        clean = self.compute_clean_features(df_train)
        trans = self._nonlinear_transform(clean)

        scale_cols = LOG1P_POS_COLS + SIGNED_LOG1P_COLS
        self.clip_bounds_ = {}
        low_q = 1.0 - self.clip_quantile

        for col in scale_cols:
            lo, hi = np.quantile(trans[col], [low_q, self.clip_quantile])
            self.clip_bounds_[col] = (float(lo), float(hi))
            trans[col] = np.clip(trans[col], lo, hi)

        self.scaler = StandardScaler()
        self.scaler.fit(trans[scale_cols])
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if self.scaler is None or self.clip_bounds_ is None:
            raise RuntimeError("Transformer must be fitted before calling transform.")

        clean = self.compute_clean_features(df)
        trans = self._nonlinear_transform(clean)

        scale_cols = LOG1P_POS_COLS + SIGNED_LOG1P_COLS
        for col in scale_cols:
            lo, hi = self.clip_bounds_[col]
            trans[col] = np.clip(trans[col], lo, hi)

        trans[scale_cols] = self.scaler.transform(trans[scale_cols])
        return trans[self.feature_cols].to_numpy(dtype=np.float32)

    def save(self, path: str) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: str) -> "KinematicsTransformer":
        return joblib.load(path)