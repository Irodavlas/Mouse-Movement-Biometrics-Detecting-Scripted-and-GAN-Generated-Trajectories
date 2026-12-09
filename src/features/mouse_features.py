"""
src/features/mouse_features.py
==============================
Feature computation for ONE mouse action (MM / PC / DD), following Section 4.1
and Table 4 of Antal & Egyed-Zsigmond, "Intrusion Detection Using Mouse
Dynamics" (arXiv:1810.04668).

This module is pure numpy: no file I/O.  `extract_features.py` is the CLI that
applies it to every action of the CSV written by process_balabit.py.

Input of the main function
--------------------------
    x, y : pixel coordinates of the n events of the action (P_1 ... P_n)
    t    : client time stamps (seconds) of the same events
    action_type : "MM", "PC" or "DD"

Time series (paper eq. 1-4, 1-based in the paper, index 0 here)
---------------------------------------------------------------
    delta_x_i, delta_y_i, delta_t_i = differences w.r.t. the previous event
    theta_i  = atan2(delta_y_i, delta_x_i)          theta_1 = 0
    vx_i     = delta_x_i / delta_t_i
    vy_i     = delta_y_i / delta_t_i
    v_i      = sqrt(vx_i^2 + vy_i^2)
    a_i      = delta_v_i     / delta_t_i            (acceleration)
    jerk_i   = delta_a_i     / delta_t_i
    omega_i  = delta_theta_i / delta_t_i            (angular velocity)
    curv_i   = delta_theta_i / delta_s_i            (curvature)
    s_i      = travelled distance from P_1 to P_i

    The first element of every series is 0 (the paper defines
    v_1 = a_1 = j_1 = omega_1 = c_1 = 0).  The 4 statistics (mean, std, min,
    max) are computed over the whole series of length n.

Output: 39 features, named as in Table 8 of the paper
-----------------------------------------------------
    28  mean_/sd_/min_/max_  x  {vx, vy, v, a, jerk, omega, curv}
     1  type_of_action          MM / PC / DD
     1  elapsed_time            t_n - t_1
     1  travelled_distance_pixel s_n
     1  dist_end_to_end_line    |P_1 P_n|
     1  direction_of_movement   1..8 (see `direction_of_movement`)
     1  straightness            |P_1 P_n| / s_n
     1  num_points              n
     1  sum_of_angles           sum_i theta_i
     1  largest_deviation       max_i distance(P_i, line P_1 P_n)
     1  num_critical_points     # {theta_i < 0.0005}   ("sharp angles")
     1  a_beg_time              duration of the initial accelerating phase

Interpretation choices (the paper is not 100% explicit)
-------------------------------------------------------
    * delta_t = 0 (two events with the same time stamp) or delta_s = 0 would
      give a division by zero; the corresponding sample is set to 0.
    * std is the population std (numpy default, ddof=0).
    * delta_theta is NOT unwrapped (a jump from +pi to -pi counts as 2*pi),
      exactly as written in eq. (3)-(4).
    * largest_deviation uses the perpendicular distance to the infinite line
      through P_1 and P_n.  If P_1 == P_n it is the distance to P_1.
    * direction_of_movement: the end-to-end vector angle atan2(dy, dx), mapped
      to [0, 360) degrees, is split in 8 sectors of 45 degrees; [0, 45) -> 1,
      [45, 90) -> 2, ... [315, 360) -> 8 (Fig. 6).  NOTE: image Y points down,
      so angles grow clockwise on screen.  0 means "undefined" (P_1 == P_n).
    * num_critical_points counts theta_i < 0.0005 literally (signed angle,
      whole sequence incl. theta_1 = 0, which only adds a constant +1).
      Pass sharp_use_abs=True to count |theta_i| < threshold instead.
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np

SHARP_ANGLE_TH = 0.0005                         # TH of the "sharp angles" feature
TYPE_CODES = {"MM": 0, "PC": 1, "DD": 2}        # used with numeric_type=True

# time series -> prefix used in the feature names (Table 8 of the paper)
_SERIES = ["vx", "vy", "v", "a", "jerk", "omega", "curv"]
_STATS = [("mean", np.mean), ("sd", np.std), ("min", np.min), ("max", np.max)]

FEATURE_NAMES: list[str] = (
    [f"{stat}_{s}" for s in _SERIES for stat, _ in _STATS]
    + ["type_of_action", "elapsed_time", "travelled_distance_pixel",
       "dist_end_to_end_line", "direction_of_movement", "straightness",
       "num_points", "sum_of_angles", "largest_deviation",
       "num_critical_points", "a_beg_time"]
)
assert len(FEATURE_NAMES) == 39          # Table 4 of the paper


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _safe_div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """num / den, with 0 wherever den == 0 (no warnings, no inf/nan)."""
    out = np.zeros_like(num, dtype=float)
    np.divide(num, den, out=out, where=den != 0)
    return out


def _diff0(a: np.ndarray) -> np.ndarray:
    """Consecutive differences, same length as `a`, first element = 0."""
    return np.diff(a, prepend=a[0])


def compute_time_series(x: np.ndarray, y: np.ndarray, t: np.ndarray) -> dict:
    """All the per-event series of the paper (eq. 1-4). Each has length n."""
    dx, dy, dt = _diff0(x), _diff0(y), _diff0(t)

    theta = np.arctan2(dy, dx)                  # eq. (1)
    theta[0] = 0.0

    vx = _safe_div(dx, dt)                      # eq. (2)
    vy = _safe_div(dy, dt)
    v = np.hypot(vx, vy)

    a = _safe_div(_diff0(v), dt)                # eq. (3)
    jerk = _safe_div(_diff0(a), dt)
    d_theta = _diff0(theta)
    omega = _safe_div(d_theta, dt)

    ds = np.hypot(dx, dy)                       # eq. (4)
    s = np.cumsum(ds)                           # s_1 = 0, s_n = path length
    curv = _safe_div(d_theta, ds)

    return dict(dt=dt, theta=theta, s=s, vx=vx, vy=vy, v=v, a=a,
                jerk=jerk, omega=omega, curv=curv)


def direction_of_movement(dx: float, dy: float) -> int:
    """Main direction 1..8 of the end-to-end vector (0 if the vector is null)."""
    if dx == 0 and dy == 0:
        return 0
    angle = np.degrees(np.arctan2(dy, dx)) % 360.0
    return int(angle // 45) + 1


def largest_deviation(x: np.ndarray, y: np.ndarray) -> float:
    """max_i distance(P_i, line(P_1, P_n))."""
    ex, ey = x[-1] - x[0], y[-1] - y[0]
    length = np.hypot(ex, ey)
    if length == 0:                             # closed path: distance to P_1
        return float(np.max(np.hypot(x - x[0], y - y[0])))
    return float(np.max(np.abs(ex * (y - y[0]) - ey * (x - x[0])) / length))


def accel_begin_time(a: np.ndarray, t: np.ndarray) -> float:
    """
    a_beg_time = sum_{i=2..k} delta_t_i, where k+1 is the leftmost index with
    a_{k+1} <= 0, i.e. the time elapsed from P_1 until the acceleration first
    stops being positive.  If a > 0 for the whole action, it is t_n - t_1.
    """
    non_positive = np.flatnonzero(a[1:] <= 0)           # skip a_1 (= 0 by def.)
    first_bad = non_positive[0] + 1 if non_positive.size else len(a)
    last_accelerating = first_bad - 1                   # 0-based index "k"
    return float(t[last_accelerating] - t[0])


# --------------------------------------------------------------------------- #
# main entry point
# --------------------------------------------------------------------------- #
def compute_action_features(x, y, t, action_type: str, *,
                            numeric_type: bool = False,
                            sharp_th: float = SHARP_ANGLE_TH,
                            sharp_use_abs: bool = False) -> "OrderedDict[str, float]":
    """
    Compute the 39 features of one action.

    Parameters
    ----------
    x, y, t       : 1-D arrays (same length n >= 2), ordered by event index.
    action_type   : "MM", "PC" or "DD".
    numeric_type  : if True `type_of_action` is MM=0, PC=1, DD=2 instead of the
                    string (handy for scikit-learn).
    sharp_th      : threshold of the sharp-angle count (paper: 0.0005).
    sharp_use_abs : count |theta| < threshold instead of theta < threshold.

    Returns an OrderedDict {feature_name: value} in FEATURE_NAMES order.
    """
    x, y, t = (np.asarray(v, dtype=float) for v in (x, y, t))
    n = len(x)
    if n < 2:
        raise ValueError("an action needs at least 2 events")

    ts = compute_time_series(x, y, t)
    f: "OrderedDict[str, float]" = OrderedDict()

    # 28 statistical features -------------------------------------------------
    for name in _SERIES:
        for stat, fn in _STATS:
            f[f"{stat}_{name}"] = float(fn(ts[name]))

    # scalar features ---------------------------------------------------------
    travelled = float(ts["s"][-1])
    ex, ey = x[-1] - x[0], y[-1] - y[0]
    end_to_end = float(np.hypot(ex, ey))
    theta = np.abs(ts["theta"]) if sharp_use_abs else ts["theta"]

    f["type_of_action"] = TYPE_CODES[action_type] if numeric_type else action_type
    f["elapsed_time"] = float(t[-1] - t[0])
    f["travelled_distance_pixel"] = travelled
    f["dist_end_to_end_line"] = end_to_end
    f["direction_of_movement"] = direction_of_movement(ex, ey)
    f["straightness"] = end_to_end / travelled if travelled > 0 else 0.0
    f["num_points"] = n
    f["sum_of_angles"] = float(np.sum(ts["theta"]))
    f["largest_deviation"] = largest_deviation(x, y)
    f["num_critical_points"] = int(np.sum(theta < sharp_th))
    f["a_beg_time"] = accel_begin_time(ts["a"], t)

    assert list(f) == FEATURE_NAMES
    return f


# --------------------------------------------------------------------------- #
# tiny sanity check:  python src/features/mouse_features.py
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    # perfectly straight horizontal line, constant speed of 100 px/s
    xs = np.array([0, 10, 20, 30, 40, 50.0])
    ys = np.zeros(6)
    ts = np.arange(6) * 0.1
    feats = compute_action_features(xs, ys, ts, "MM")
    for k, v in feats.items():
        print(f"{k:28s} {v}")
    assert abs(feats["straightness"] - 1.0) < 1e-12
    assert feats["largest_deviation"] == 0.0
    assert feats["direction_of_movement"] == 1
    print("\nOK: straight line -> straightness 1, deviation 0")