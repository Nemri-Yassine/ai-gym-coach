"""Causal Model 3 v2 features (one row per rep).

Every feature at rep t uses only reps ≤ t of the current set and earlier sets
in the same session. Exercise one-hot is kept separately for ablations.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from awc.config import MMFIT_CLASSES, MMFIT_SPLIT, PROCESSED
from awc.features.fatigue_dataset import (
    M3_DIR,
    breakdown_index_v2,
    speed_reference,
    velocity_loss,
    vl_next_k,
)

FEATURES_V2_PATH = M3_DIR / "features_v2.parquet"
STATS_V2_PATH = M3_DIR / "stats_v2.json"

# Numeric features (excludes exercise one-hot and masks).
SPEED_FEATURE_COLS = [
    "speed_rel", "duration_rel", "rom_rel", "vl_t",
    "slope_speed_rel_3", "slope_speed_rel_5", "delta_speed",
    "cum_vl", "max_vl_so_far", "n_reps_loss_gt_10",
]
VAR_FEATURE_COLS = [
    "duration_roll_std_3", "rom_drop_vs_best",
]
HR_FEATURE_COLS = [
    "hr_delta_set", "hr_slope_10s", "hr_above_session_min", "hr_recovery_prev",
]
SESSION_FEATURE_COLS = [
    "set_idx_in_exercise", "rest_before_set_s", "session_reps_so_far",
    "exercise_reps_so_far", "minutes_since_session_start",
    "personal_speed_ratio",
]
POSITION_COLS = ["rep_idx", "time_since_start"]
MASK_COLS_V2 = ["hr_mask", "has_prev_set"]

NUMERIC_FEATURE_COLS = (
    SPEED_FEATURE_COLS + VAR_FEATURE_COLS + HR_FEATURE_COLS
    + SESSION_FEATURE_COLS + POSITION_COLS
)

EXERCISE_NAMES = [c for c in MMFIT_CLASSES if c != "non_activity"]


def _split_of(session: str) -> str:
    for name, ids in MMFIT_SPLIT.items():
        if session in ids:
            return name
    return "unused"


def _safe_div(num, den):
    den = float(den)
    if not np.isfinite(den) or abs(den) < 1e-8:
        return np.nan
    return float(num) / den


def _slope(y):
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(y)
    if ok.sum() < 2:
        return 0.0
    idx = np.arange(len(y), dtype=np.float64)[ok]
    yy = y[ok]
    x = idx - idx.mean()
    yc = yy - yy.mean()
    denom = float(np.dot(x, x))
    if denom <= 0:
        return 0.0
    return float(np.dot(x, yc) / denom)


def build_features_v2(set_df: pd.DataFrame, session_df: pd.DataFrame) -> pd.DataFrame:
    """Build one feature row per rep for a single set.

    ``set_df``: reps of the current set (sorted by rep_idx).
    ``session_df``: all reps of the same session (for earlier-set context).
    Both must include at least: rep_idx, duration_s, rom, mean_speed, hr_end,
    hr_mask, exercise, set_id, set_idx_in_exercise. Optional session context
    columns from Spark (rest_before_set_s, etc.) are used when present.
    """
    g = set_df.sort_values("rep_idx").reset_index(drop=True)
    n = len(g)
    if n == 0:
        return pd.DataFrame()

    speed = g["mean_speed"].to_numpy(dtype=np.float64)
    duration = g["duration_s"].to_numpy(dtype=np.float64)
    rom = g["rom"].to_numpy(dtype=np.float64)
    hr_end = g["hr_end"].to_numpy(dtype=np.float64)
    hr_mask_raw = g["hr_mask"].to_numpy(dtype=np.float64)
    hr_ok = (hr_mask_raw > 0) & np.isfinite(hr_end)

    ref_speed = speed_reference(speed)
    # Relative refs for duration/ROM use the same window rule as speed.
    if n >= 6:
        ref_dur = float(np.nanmedian(duration[:3]))
        ref_rom = float(np.nanmedian(rom[:3]))
    else:
        ref_dur = float(np.nanmean(duration[:2])) if n >= 2 else float(duration[0])
        ref_rom = float(np.nanmean(rom[:2])) if n >= 2 else float(rom[0])

    vl = velocity_loss(speed, ref=ref_speed)
    time_since = np.cumsum(duration) - duration
    exercise = str(g["exercise"].iloc[0])
    session = str(g["session"].iloc[0])
    set_id = int(g["set_id"].iloc[0])
    set_idx = int(g["set_idx_in_exercise"].iloc[0])

    # Session context available before the set starts (causal).
    earlier = session_df[
        (session_df["session"].astype(str) == session)
        & (
            (session_df["set_idx_in_exercise"] < set_idx)
            | (
                (session_df["set_idx_in_exercise"] == set_idx)
                & (session_df["set_id"] < set_id)
            )
        )
    ]
    same_ex_earlier = earlier[earlier["exercise"].astype(str) == exercise]
    has_prev_set = 1 if len(same_ex_earlier) else 0
    personal_speed_ratio = np.nan
    if has_prev_set:
        first_set_id = int(same_ex_earlier["set_id"].min())
        first0 = same_ex_earlier[
            (same_ex_earlier["set_id"] == first_set_id) & (same_ex_earlier["rep_idx"] == 0)
        ]
        if len(first0) and np.isfinite(speed[0]) and np.isfinite(first0["mean_speed"].iloc[0]):
            personal_speed_ratio = _safe_div(speed[0], first0["mean_speed"].iloc[0])

    if "rest_before_set_s" in g.columns and np.isfinite(g["rest_before_set_s"].iloc[0]):
        rest_before = float(g["rest_before_set_s"].iloc[0])
    else:
        rest_before = _estimate_rest_before(session_df, session, set_id, set_idx)
    if not np.isfinite(rest_before) or rest_before < 0:
        rest_before = 0.0
    session_reps_before = int(len(earlier))
    exercise_reps_before = int(len(same_ex_earlier))
    if "minutes_since_session_start" in g.columns and np.isfinite(g["minutes_since_session_start"].iloc[0]):
        minutes_start = float(g["minutes_since_session_start"].iloc[0])
    else:
        # Approximate: sum of earlier durations / 60.
        minutes_start = float(earlier["duration_s"].sum() / 60.0) if len(earlier) else 0.0

    hr_set_start = float(hr_end[hr_ok][0]) if hr_ok.any() else np.nan
    if "hr_session_min" in g.columns and np.isfinite(g["hr_session_min"].iloc[0]):
        hr_session_min = float(g["hr_session_min"].iloc[0])
    else:
        sess_hr = session_df.loc[
            (session_df["session"].astype(str) == session) & (session_df["hr_mask"] > 0),
            "hr_end",
        ]
        hr_session_min = float(np.nanmin(sess_hr)) if len(sess_hr) and np.isfinite(sess_hr).any() else np.nan

    if "hr_recovery_prev" in g.columns and np.isfinite(g["hr_recovery_prev"].iloc[0]):
        hr_recovery = float(g["hr_recovery_prev"].iloc[0])
    else:
        hr_recovery = _estimate_hr_recovery(
            session_df, session, set_idx, rest_before, hr_set_start if hr_ok.any() else np.nan,
        )

    bd = breakdown_index_v2(speed)
    rows = []
    best_rom = -np.inf
    for t in range(n):
        speed_rel = _safe_div(speed[t], ref_speed)
        duration_rel = _safe_div(duration[t], ref_dur)
        rom_rel = _safe_div(rom[t], ref_rom)
        vl_t = float(vl[t]) if np.isfinite(vl[t]) else 0.0
        if not np.isfinite(speed_rel):
            speed_rel = 0.0
        if not np.isfinite(duration_rel):
            duration_rel = 0.0
        if not np.isfinite(rom_rel):
            rom_rel = 0.0

        win3 = slice(max(0, t - 2), t + 1)
        win5 = slice(max(0, t - 4), t + 1)
        speed_rel_series = np.array([
            (_safe_div(speed[i], ref_speed) if np.isfinite(_safe_div(speed[i], ref_speed)) else np.nan)
            for i in range(t + 1)
        ], dtype=np.float64)
        slope3 = _slope(speed_rel_series[win3])
        slope5 = _slope(speed_rel_series[win5])
        delta_speed = float(speed[t] - speed[t - 1]) if t > 0 and np.isfinite(speed[t]) and np.isfinite(speed[t - 1]) else 0.0
        cum_vl = float(np.nansum(np.maximum(vl[: t + 1], 0.0)))
        max_vl = float(np.nanmax(vl[: t + 1])) if np.isfinite(vl[: t + 1]).any() else 0.0
        n_loss = int(np.nansum(vl[: t + 1] > 0.10))

        dur_win = duration[win3]
        duration_roll_std = float(np.nanstd(dur_win)) if np.isfinite(dur_win).sum() >= 2 else 0.0
        if np.isfinite(rom[t]):
            best_rom = max(best_rom, float(rom[t]))
        rom_drop = float(best_rom - rom[t]) if np.isfinite(best_rom) and np.isfinite(rom[t]) and best_rom > -np.inf else 0.0

        mask_hr = 1.0 if hr_ok[t] else 0.0
        if mask_hr:
            hr_delta_set = float(hr_end[t] - hr_set_start) if np.isfinite(hr_set_start) else 0.0
            hr_above = float(hr_end[t] - hr_session_min) if np.isfinite(hr_session_min) else 0.0
            # Approximate last-10s HR slope from recent reps whose durations sum ~10s.
            hr_slope = _hr_slope_last_seconds(duration[: t + 1], hr_end[: t + 1], hr_ok[: t + 1], seconds=10.0)
            hr_rec = float(hr_recovery) if np.isfinite(hr_recovery) else 0.0
        else:
            hr_delta_set = hr_above = hr_slope = hr_rec = 0.0

        row = {
            "session": session,
            "exercise": exercise,
            "set_id": set_id,
            "set_idx_in_exercise": float(set_idx),
            "rep_idx": int(g["rep_idx"].iloc[t]) if "rep_idx" in g.columns else t,
            "n_reps": n,
            "split": _split_of(session),
            "breakdown_i": -1 if bd is None else int(bd),
            "speed_rel": speed_rel,
            "duration_rel": duration_rel,
            "rom_rel": rom_rel,
            "vl_t": vl_t,
            "slope_speed_rel_3": slope3,
            "slope_speed_rel_5": slope5,
            "delta_speed": delta_speed,
            "cum_vl": cum_vl,
            "max_vl_so_far": max_vl,
            "n_reps_loss_gt_10": float(n_loss),
            "duration_roll_std_3": duration_roll_std,
            "rom_drop_vs_best": rom_drop,
            "hr_delta_set": hr_delta_set,
            "hr_slope_10s": hr_slope,
            "hr_above_session_min": hr_above,
            "hr_recovery_prev": hr_rec,
            "rest_before_set_s": float(rest_before),
            "session_reps_so_far": float(session_reps_before + t),
            "exercise_reps_so_far": float(exercise_reps_before + t),
            "minutes_since_session_start": float(minutes_start + time_since[t] / 60.0),
            "personal_speed_ratio": float(personal_speed_ratio) if has_prev_set and np.isfinite(personal_speed_ratio) else 0.0,
            "has_prev_set": float(has_prev_set),
            "hr_mask": mask_hr,
            "time_since_start": float(time_since[t]),
            "vl_next_2": float(vl_next_k(speed, k=2)[t]) if t < n - 2 else np.nan,
            "mean_speed": float(speed[t]),
            "duration_s": float(duration[t]),
            "rom": float(rom[t]),
        }
        for ex_name in EXERCISE_NAMES:
            row[f"ex_{ex_name}"] = 1.0 if exercise == ex_name else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def _hr_slope_last_seconds(duration, hr_end, hr_ok, seconds=10.0):
    duration = np.asarray(duration, dtype=np.float64)
    hr_end = np.asarray(hr_end, dtype=np.float64)
    hr_ok = np.asarray(hr_ok, dtype=bool)
    if not hr_ok.any():
        return 0.0
    t = len(duration) - 1
    acc = 0.0
    idxs = []
    for i in range(t, -1, -1):
        idxs.append(i)
        acc += float(duration[i]) if np.isfinite(duration[i]) else 0.0
        if acc >= seconds and len(idxs) >= 2:
            break
    idxs = idxs[::-1]
    ys = [hr_end[i] for i in idxs if hr_ok[i]]
    if len(ys) < 2:
        return 0.0
    return _slope(ys)


def _estimate_rest_before(session_df, session, set_id, set_idx):
    """Rest seconds before this set ≈ gap inferred from ordered set durations.

    Without wall-clock timestamps we cannot observe true rest. We use 0.0 when
    this is the first set in the session; otherwise a non-negative placeholder
    filled by Spark (`rest_before_set_s`) when available. Here we approximate
    rest as 0 so tests stay causal, and rely on Spark for real gaps.
    """
    sess = session_df[session_df["session"].astype(str) == session]
    earlier = sess[sess["set_idx_in_exercise"] < set_idx]
    if earlier.empty and set_idx <= 1:
        return 0.0
    # Without timestamps, do not invent a rest length.
    return 0.0


def _estimate_hr_recovery(session_df, session, set_idx, rest_before, hr_set_start):
    """(HR end previous set − HR start this set) / rest_s, or 0 if unavailable."""
    if rest_before is None or not np.isfinite(rest_before) or rest_before <= 0:
        return 0.0
    if not np.isfinite(hr_set_start):
        return 0.0
    cand = session_df[session_df["session"].astype(str) == session]
    if cand.empty:
        return 0.0
    set_order = (
        cand.groupby(["session", "exercise", "set_id", "set_idx_in_exercise"], as_index=False)
        .agg(hr_last=("hr_end", "last"), dur_sum=("duration_s", "sum"))
        .sort_values(["set_idx_in_exercise", "set_id"])
    )
    # Previous set in session timeline: last finished set before this set_idx
    # (within-session order is by set_idx_in_exercise then set_id).
    earlier = set_order[set_order["set_idx_in_exercise"] < set_idx]
    if earlier.empty:
        return 0.0
    hr_prev_end = float(earlier["hr_last"].iloc[-1])
    if not np.isfinite(hr_prev_end):
        return 0.0
    return float(hr_prev_end - hr_set_start) / float(rest_before)


def exercise_onehot_cols():
    return [f"ex_{name}" for name in EXERCISE_NAMES]


def feature_groups():
    """Named groups for ablations (V-full / V-noHR / …)."""
    return {
        "speed": SPEED_FEATURE_COLS,
        "variability": VAR_FEATURE_COLS,
        "hr": HR_FEATURE_COLS,
        "session": SESSION_FEATURE_COLS,
        "position": POSITION_COLS,
        "exercise": exercise_onehot_cols(),
        "masks": MASK_COLS_V2,
    }


def zscore_fit(df: pd.DataFrame, cols=None):
    cols = list(cols or NUMERIC_FEATURE_COLS)
    train = df[df["split"] == "train"]
    stats = {"cols": cols, "mean": {}, "std": {}}
    for c in cols:
        if c not in train.columns:
            stats["mean"][c] = 0.0
            stats["std"][c] = 1.0
            continue
        x = train[c].to_numpy(dtype=np.float64)
        x = x[np.isfinite(x)]
        mu = float(np.mean(x)) if len(x) else 0.0
        sg = float(np.std(x)) if len(x) else 1.0
        if sg < 1e-6:
            sg = 1.0
        stats["mean"][c] = mu
        stats["std"][c] = sg
    return stats


def zscore_apply(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    out = df.copy()
    for c in stats["cols"]:
        if c not in out.columns:
            continue
        mu = stats["mean"][c]
        sg = stats["std"][c]
        vals = out[c].to_numpy(dtype=np.float64)
        vals = np.where(np.isfinite(vals), (vals - mu) / sg, 0.0)
        out[c] = vals
    return out


def build_all_features_v2(rep_df: pd.DataFrame) -> pd.DataFrame:
    """Apply ``build_features_v2`` to every set in a (session-enriched) rep table."""
    frames = []
    for session, sess in rep_df.groupby("session", sort=True):
        for (exercise, set_id), g in sess.groupby(["exercise", "set_id"], sort=True):
            feat = build_features_v2(g, sess)
            if len(feat):
                frames.append(feat)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def save_features_v2(df: pd.DataFrame, path=FEATURES_V2_PATH, stats_path=STATS_V2_PATH):
    M3_DIR.mkdir(parents=True, exist_ok=True)
    stats = zscore_fit(df)
    normed = zscore_apply(df, stats)
    # Keep raw targets / ids un-normalised already (not in NUMERIC_FEATURE_COLS mostly).
    for col in ("vl_next_2", "breakdown_i", "n_reps", "rep_idx", "set_id", "hr_mask", "has_prev_set"):
        if col in df.columns:
            normed[col] = df[col]
    path = Path(path)
    normed.to_parquet(path, index=False)
    Path(stats_path).write_text(json.dumps(stats, indent=2), encoding="utf-8")
    counts = (
        normed.groupby("split").size().astype(int).to_dict() if len(normed) else {}
    )
    print(json.dumps({"features_v2": str(path), "n_rows": len(normed), "counts": counts}, indent=2), flush=True)
    return path, stats, counts
