"""Model 3 v2 evaluation. Definitions are frozen in docs/PLAN.md (2026-11-22).

Headline metric: macro within-exercise AUC of the early-warning target EW-2.
Scores at rep t may use only information from reps ≤ t. Set length n is never
an input (the old v1 control used rep_idx / (n − 1)).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PRED_COLUMNS = (
    "session", "exercise", "set_id", "rep_idx", "n_reps", "breakdown_i",
    "score", "split", "model", "seed", "fold",
)

_SET_KEYS = ("session", "exercise", "set_id")


def _missing_breakdown(b) -> bool:
    if b is None:
        return True
    try:
        if pd.isna(b):
            return True
    except (TypeError, ValueError):
        pass
    try:
        return int(b) < 0
    except (TypeError, ValueError):
        return True


def ew_targets(n, b, h):
    """EW-h labels for one set. 1 positive, 0 negative, nan excluded.

    Reps 0 and 1 are always excluded (they define the speed reference).
    On a breakdown at b: b-h ≤ t < b are positive, t < b-h are negative,
    t ≥ b are excluded. A set with no breakdown is all negative.
    """
    n = int(n)
    h = int(h)
    y = np.full(n, np.nan, dtype=np.float64)
    no_bd = _missing_breakdown(b)
    bi = None if no_bd else int(b)
    for t in range(n):
        if t < 2:
            continue
        if no_bd:
            y[t] = 0.0
            continue
        if t >= bi:
            continue
        if bi - h <= t < bi:
            y[t] = 1.0
        elif t < bi - h:
            y[t] = 0.0
    return y


def v1_risk_targets(n, b, horizon=2):
    """v1 risk label: 1 from breakdown−horizon through the end of the set."""
    y = np.zeros(int(n), dtype=np.float64)
    if _missing_breakdown(b):
        return y
    start = max(0, int(b) - int(horizon))
    y[start:] = 1.0
    return y


def b1_speed_loss(speeds):
    """1 − speed_t / mean(speed_0, speed_1). NaN when the reference is unusable."""
    speeds = np.asarray(speeds, dtype=np.float64)
    out = np.full(len(speeds), np.nan, dtype=np.float64)
    if len(speeds) < 2:
        return out
    base = np.nanmean(speeds[:2])
    if not np.isfinite(base) or base <= 0:
        return out
    finite = np.isfinite(speeds)
    out[finite] = 1.0 - speeds[finite] / base
    return out


def speed_slope_last_k(speeds, window=3):
    """Least-squares slope of speed on rep index over the last `window` reps (≤ t)."""
    speeds = np.asarray(speeds, dtype=np.float64)
    out = np.zeros(len(speeds), dtype=np.float64)
    for t in range(len(speeds)):
        lo = max(0, t - int(window) + 1)
        idx = np.arange(lo, t + 1)
        y = speeds[idx]
        ok = np.isfinite(y)
        idx, y = idx[ok], y[ok]
        if len(y) < 2:
            continue
        x = idx.astype(np.float64)
        x = x - x.mean()
        yc = y - y.mean()
        denom = float(np.dot(x, x))
        if denom > 0:
            out[t] = float(np.dot(x, yc) / denom)
    return out


def _set_key_frame(df: pd.DataFrame) -> pd.Series:
    return (
        df["session"].astype(str) + "|"
        + df["exercise"].astype(str) + "|"
        + df["set_id"].astype(str)
    )


def attach_ew(df: pd.DataFrame, h=2) -> pd.DataFrame:
    """Copy of df with an `ew` column (1 / 0 / nan) for horizon h."""
    parts = []
    for _, g in df.groupby(list(_SET_KEYS), sort=False):
        gg = g.copy()
        n = int(max(int(gg["n_reps"].iloc[0]), int(gg["rep_idx"].max()) + 1))
        y = ew_targets(n, gg["breakdown_i"].iloc[0], h)
        idx = gg["rep_idx"].to_numpy(dtype=int)
        valid = (idx >= 0) & (idx < n)
        ew = np.full(len(gg), np.nan, dtype=np.float64)
        ew[valid] = y[idx[valid]]
        gg["ew"] = ew
        parts.append(gg)
    if not parts:
        out = df.copy()
        out["ew"] = np.nan
        return out
    return pd.concat(parts, ignore_index=True)


def attach_v1_risk(df: pd.DataFrame, horizon=2) -> pd.DataFrame:
    parts = []
    for _, g in df.groupby(list(_SET_KEYS), sort=False):
        gg = g.copy()
        n = int(max(int(gg["n_reps"].iloc[0]), int(gg["rep_idx"].max()) + 1))
        y = v1_risk_targets(n, gg["breakdown_i"].iloc[0], horizon=horizon)
        idx = gg["rep_idx"].to_numpy(dtype=int)
        valid = (idx >= 0) & (idx < n)
        risk = np.zeros(len(gg), dtype=np.float64)
        risk[valid] = y[idx[valid]]
        gg["v1_risk"] = risk
        parts.append(gg)
    if not parts:
        out = df.copy()
        out["v1_risk"] = np.nan
        return out
    return pd.concat(parts, ignore_index=True)


def _safe_auc(y, score):
    y = np.asarray(y, dtype=np.float64)
    score = np.asarray(score, dtype=np.float64)
    ok = np.isfinite(y) & np.isfinite(score)
    y, score = y[ok], score[ok]
    if len(y) == 0 or len(np.unique(y)) < 2:
        return None
    if len(np.unique(np.round(score, 8))) < 2:
        return 0.5
    return float(roc_auc_score(y, score))


def macro_within_exercise_auc(df: pd.DataFrame, h=2, min_count=5):
    """Headline EW AUC: unweighted mean of per-exercise AUCs.

    An exercise is skipped when it has fewer than `min_count` positives or
    negatives. Returns a dict with macro_auc, pooled_auc, per_exercise.
    """
    labeled = df if "ew" in df.columns else attach_ew(df, h=h)
    ew = labeled["ew"].to_numpy(dtype=np.float64)
    score = labeled["score"].to_numpy(dtype=np.float64)
    ok = np.isfinite(ew) & np.isfinite(score)
    if not ok.any():
        return {"macro_auc": None, "pooled_auc": None, "per_exercise": {}, "n_exercises": 0}
    ew_ok = ew[ok]
    score_ok = score[ok]
    exercises = labeled["exercise"].astype(str).to_numpy()[ok]
    per = {}
    values = []
    for exercise in sorted(set(exercises.tolist())):
        mask = exercises == exercise
        y = ew_ok[mask]
        s = score_ok[mask]
        n_pos = int((y == 1).sum())
        n_neg = int((y == 0).sum())
        if n_pos < min_count or n_neg < min_count:
            continue
        auc = _safe_auc(y, s)
        if auc is None:
            continue
        per[exercise] = {"auc": auc, "n_pos": n_pos, "n_neg": n_neg, "n": int(mask.sum())}
        values.append(auc)
    pooled = _safe_auc(ew_ok, score_ok)
    macro = float(np.mean(values)) if values else None
    return {
        "macro_auc": macro,
        "pooled_auc": pooled,
        "per_exercise": per,
        "n_exercises": len(values),
    }


def pooled_v1_auc(df: pd.DataFrame):
    """Pooled AUC of `score` against the v1 risk label (all reps)."""
    labeled = df if "v1_risk" in df.columns else attach_v1_risk(df)
    return _safe_auc(labeled["v1_risk"], labeled["score"])


def set_level_alerts(df: pd.DataFrame, thr, h=2):
    """Operating-point counts. At most one false alarm per set.

    Warned: first alert is at least 1 rep before breakdown (t < b).
    False alarm: first alert on a no-breakdown set, or first alert at t < b−h
    on a breakdown set. Median lead is over warned breakdown sets only.
    """
    thr = float(thr)
    h = int(h)
    group_cols = ["_draw"] if "_draw" in df.columns else list(_SET_KEYS)
    n_bd = 0
    n_warned = 0
    leads = []
    fa_sets = 0
    sessions = set()
    for _, g in df.groupby(group_cols, sort=False):
        g = g.sort_values("rep_idx")
        sessions.add(str(g["session"].iloc[0]))
        scores = g["score"].to_numpy(dtype=np.float64)
        reps = g["rep_idx"].to_numpy(dtype=int)
        alert = np.isfinite(scores) & (scores >= thr)
        first = int(reps[alert][0]) if alert.any() else None
        raw_b = g["breakdown_i"].iloc[0]
        if _missing_breakdown(raw_b):
            if first is not None:
                fa_sets += 1
            continue
        b = int(raw_b)
        n_bd += 1
        if first is not None and first < b:
            n_warned += 1
            leads.append(b - first)
        if first is not None and first < (b - h):
            fa_sets += 1
    n_sess = max(len(sessions), 1)
    return {
        "n_breakdown_sets": n_bd,
        "n_warned": n_warned,
        "pct_warned_1plus": (n_warned / n_bd) if n_bd else None,
        "median_lead_reps": float(np.median(leads)) if leads else None,
        "false_alarms_per_session": fa_sets / n_sess,
        "n_false_alarm_sets": fa_sets,
        "n_sessions": n_sess,
        "threshold": thr,
        "h": h,
    }


def _prepare_bootstrap(df: pd.DataFrame):
    work = df.copy().reset_index(drop=True)
    work["_set"] = _set_key_frame(work)
    slices = {}
    for key, g in work.groupby("_set", sort=False):
        slices[key] = g.index.to_numpy()
    keys = np.array(list(slices.keys()))
    return work, keys, slices


def _resample(work, keys, slices, rng):
    chosen = rng.integers(0, len(keys), size=len(keys))
    return _draw_from(work, keys, slices, chosen)


def _call_metric(metric_fn, sample):
    value = metric_fn(sample)
    if isinstance(value, dict):
        value = value.get("macro_auc", value.get("estimate"))
    if value is None:
        return np.nan
    return float(value)


def bootstrap_ci(df: pd.DataFrame, metric_fn, n=1000, seed=0):
    """95% percentile CI, resampling sets with replacement (seed 0 by default)."""
    # Attach EW once so metric_fn does not rebuild labels on every resample.
    work0 = df if "ew" in df.columns else attach_ew(df)
    work, keys, slices = _prepare_bootstrap(work0)
    point = _call_metric(metric_fn, work)
    if len(keys) == 0:
        return {"estimate": point, "ci_low": None, "ci_high": None, "n": 0, "n_sets": 0}
    rng = np.random.default_rng(seed)
    stats = np.empty(n, dtype=np.float64)
    for i in range(n):
        stats[i] = _call_metric(metric_fn, _resample(work, keys, slices, rng))
    finite = stats[np.isfinite(stats)]
    if len(finite) == 0:
        low = high = None
    else:
        low, high = (float(x) for x in np.quantile(finite, [0.025, 0.975]))
    return {
        "estimate": None if not np.isfinite(point) else float(point),
        "ci_low": low,
        "ci_high": high,
        "n": int(len(finite)),
        "n_sets": int(len(keys)),
    }


def bootstrap_macro_ew_auc(df: pd.DataFrame, h=2, min_count=5, n=1000, seed=0):
    """Fast set-bootstrap for macro within-exercise EW AUC (avoids pandas per draw)."""
    labeled = df if "ew" in df.columns else attach_ew(df, h=h)
    point_info = macro_within_exercise_auc(labeled, h=h, min_count=min_count)
    point = point_info["macro_auc"]
    set_packs = []
    for _, g in labeled.groupby(list(_SET_KEYS), sort=False):
        ok = np.isfinite(g["ew"].to_numpy()) & np.isfinite(g["score"].to_numpy())
        if not ok.any():
            continue
        set_packs.append((
            str(g["exercise"].iloc[0]),
            g["ew"].to_numpy(dtype=np.float64)[ok],
            g["score"].to_numpy(dtype=np.float64)[ok],
        ))
    if not set_packs:
        return {"estimate": point, "ci_low": None, "ci_high": None, "n": 0, "n_sets": 0}
    rng = np.random.default_rng(seed)
    n_sets = len(set_packs)
    stats = np.empty(n, dtype=np.float64)
    for i in range(n):
        picks = rng.integers(0, n_sets, size=n_sets)
        by_ex = {}
        for j in picks:
            ex, y, s = set_packs[j]
            bucket = by_ex.setdefault(ex, [[], []])
            bucket[0].append(y)
            bucket[1].append(s)
        values = []
        for ex, (ys, ss) in by_ex.items():
            y = np.concatenate(ys)
            s = np.concatenate(ss)
            n_pos = int((y == 1).sum())
            n_neg = int((y == 0).sum())
            if n_pos < min_count or n_neg < min_count:
                continue
            auc = _safe_auc(y, s)
            if auc is not None:
                values.append(auc)
        stats[i] = float(np.mean(values)) if values else np.nan
    finite = stats[np.isfinite(stats)]
    if len(finite) == 0:
        low = high = None
    else:
        low, high = (float(x) for x in np.quantile(finite, [0.025, 0.975]))
    return {
        "estimate": None if point is None or not np.isfinite(point) else float(point),
        "ci_low": low,
        "ci_high": high,
        "n": int(len(finite)),
        "n_sets": int(n_sets),
    }


def paired_bootstrap(df_a: pd.DataFrame, df_b: pd.DataFrame, metric_fn, n=1000, seed=0):
    """Δ = metric(A) − metric(B) on identical resampled sets.

    Returns delta, its 95% CI, and the fraction of resamples with Δ ≤ 0.
    """
    a = df_a.copy()
    b = df_b.copy()
    a["_set"] = _set_key_frame(a)
    b["_set"] = _set_key_frame(b)
    common = [k for k in a["_set"].drop_duplicates() if k in set(b["_set"])]
    a = a[a["_set"].isin(common)]
    b = b[b["_set"].isin(common)]
    work_a, keys, slices_a = _prepare_bootstrap(a)
    work_b, _, slices_b = _prepare_bootstrap(b)
    # Same key order as work_a.
    point_a = _call_metric(metric_fn, work_a)
    point_b = _call_metric(metric_fn, work_b)
    delta = point_a - point_b
    rng = np.random.default_rng(seed)
    diffs = np.empty(n, dtype=np.float64)
    for i in range(n):
        chosen = rng.integers(0, len(keys), size=len(keys))
        sample_a = _draw_from(work_a, keys, slices_a, chosen)
        sample_b = _draw_from(work_b, keys, slices_b, chosen)
        diffs[i] = _call_metric(metric_fn, sample_a) - _call_metric(metric_fn, sample_b)
    finite = diffs[np.isfinite(diffs)]
    if len(finite) == 0:
        low = high = None
        p_le = None
    else:
        low, high = (float(x) for x in np.quantile(finite, [0.025, 0.975]))
        p_le = float(np.mean(finite <= 0))
    return {
        "estimate_a": None if not np.isfinite(point_a) else float(point_a),
        "estimate_b": None if not np.isfinite(point_b) else float(point_b),
        "delta": None if not np.isfinite(delta) else float(delta),
        "ci_low": low,
        "ci_high": high,
        "p_delta_le_0": p_le,
        "n": int(len(finite)),
        "n_sets": int(len(keys)),
    }


def _draw_from(work, keys, slices, chosen):
    parts, draws = [], []
    for draw_i, pick in enumerate(chosen):
        sl = slices[keys[pick]]
        parts.append(sl)
        draws.append(np.full(len(sl), draw_i, dtype=np.int32))
    sample = work.iloc[np.concatenate(parts)].copy()
    sample["_draw"] = np.concatenate(draws)
    return sample


def session_group_folds(sessions, n_splits=5, n_inner_val=3, seed=42):
    """GroupKFold by session, then hold out `n_inner_val` train sessions as inner val.

    Test sessions are disjoint across folds and cover every session once.
    """
    sessions = sorted({str(s) for s in sessions})
    if len(sessions) < n_splits:
        raise ValueError(f"need at least {n_splits} sessions, got {len(sessions)}")
    if len(sessions) - int(np.ceil(len(sessions) / n_splits)) < n_inner_val:
        raise ValueError("not enough train sessions to hold out an inner val")
    groups = np.array(sessions)
    dummy = np.zeros((len(sessions), 1))
    splitter = GroupKFold(n_splits=n_splits)
    rng = np.random.default_rng(seed)
    folds = []
    for fold, (tr, te) in enumerate(splitter.split(dummy, groups=groups)):
        pool = [sessions[i] for i in tr]
        test = [sessions[i] for i in te]
        pick = rng.choice(len(pool), size=n_inner_val, replace=False)
        val_set = {pool[i] for i in pick}
        val = [s for s in pool if s in val_set]
        train = [s for s in pool if s not in val_set]
        folds.append({"fold": int(fold), "train": train, "val": val, "test": test})
    return folds


def _fit_balanced_lr(x_train, y_train, x_score):
    if len(y_train) == 0 or len(np.unique(y_train)) < 2:
        return np.full(len(x_score), 0.5, dtype=np.float64)
    scaler = StandardScaler()
    xtr = scaler.fit_transform(x_train)
    xs = scaler.transform(x_score)
    clf = LogisticRegression(max_iter=500, class_weight="balanced")
    clf.fit(xtr, y_train)
    return clf.predict_proba(xs)[:, 1]


def _per_set_b1_and_slope(df: pd.DataFrame):
    """Return b1 and last-3 speed slope aligned to df's row order. Causal within each set."""
    b1 = np.full(len(df), np.nan, dtype=np.float64)
    slope = np.zeros(len(df), dtype=np.float64)
    positions = {idx: i for i, idx in enumerate(df.index)}
    for _, g in df.groupby(list(_SET_KEYS), sort=False):
        g = g.sort_values("rep_idx")
        speeds = g["speed"].to_numpy(dtype=np.float64)
        loss = b1_speed_loss(speeds)
        sl = speed_slope_last_k(speeds, window=3)
        for row_i, (idx, _) in enumerate(g.iterrows()):
            dest = positions[idx]
            b1[dest] = loss[row_i]
            slope[dest] = sl[row_i]
    return b1, slope


def fit_protocol_controls(df: pd.DataFrame, h=2):
    """Fit C-pos, C-ex, B1-trend on train EW-h labels. Also emit B1 and C-ex-leaky.

    `df` is one row per rep and must include speed and time_since_start.
    C-ex-leaky is the v1 control (exercise one-hot + rep_idx/(n−1), trained on
    the v1 risk label). It is diagnostic only: it uses the future set length.
    Fitting uses split == 'train' only.
    """
    needed = {"speed", "time_since_start", "split", "rep_idx", "n_reps", "exercise", "breakdown_i"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"fit_protocol_controls missing columns: {sorted(missing)}")
    work = df.reset_index(drop=True).copy()
    labeled = attach_ew(work, h=h)
    v1 = attach_v1_risk(work)
    train_mask = labeled["split"].astype(str) == "train"
    y_ew = labeled["ew"].to_numpy(dtype=np.float64)
    train_ew = train_mask.to_numpy() & np.isfinite(y_ew)
    y_v1 = v1["v1_risk"].to_numpy(dtype=np.float64)

    b1, slope = _per_set_b1_and_slope(work)
    pos = np.column_stack([
        work["rep_idx"].to_numpy(dtype=np.float64),
        work["time_since_start"].to_numpy(dtype=np.float64),
    ])
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    exercise = work["exercise"].astype(str).to_numpy().reshape(-1, 1)
    if train_mask.any():
        enc.fit(exercise[train_mask.to_numpy()])
    else:
        enc.fit(exercise)
    one_hot = enc.transform(exercise)
    n = work["n_reps"].to_numpy(dtype=np.float64)
    leaky_pos = work["rep_idx"].to_numpy(dtype=np.float64) / np.maximum(n - 1.0, 1.0)
    leaky_x = np.column_stack([one_hot, leaky_pos])

    c_pos = _fit_balanced_lr(pos[train_ew], y_ew[train_ew], pos)
    c_ex = _fit_balanced_lr(
        np.column_stack([one_hot, pos])[train_ew], y_ew[train_ew], np.column_stack([one_hot, pos]),
    )
    trend_x = np.column_stack([b1, slope])
    trend_train = train_ew & np.isfinite(b1)
    b1_trend = _fit_balanced_lr(trend_x[trend_train], y_ew[trend_train], np.nan_to_num(trend_x, nan=0.0))
    leaky_train = train_mask.to_numpy() & np.isfinite(y_v1)
    c_leaky = _fit_balanced_lr(leaky_x[leaky_train], y_v1[leaky_train], leaky_x)

    blocks = {
        "B1": b1,
        "B1-trend": b1_trend,
        "C-pos": c_pos,
        "C-ex": c_ex,
        "C-ex-leaky": c_leaky,
    }
    frames = []
    base_cols = [c for c in PRED_COLUMNS if c in work.columns and c not in ("score", "model", "seed", "fold")]
    for name, scores in blocks.items():
        block = work[base_cols].copy()
        block["score"] = scores
        block["model"] = name
        block["seed"] = 42
        block["fold"] = -1 if "fold" not in work.columns else work["fold"].to_numpy()
        frames.append(block)
    out = pd.concat(frames, ignore_index=True)
    for col in PRED_COLUMNS:
        if col not in out.columns:
            out[col] = -1 if col in ("seed", "fold") else np.nan
    return out[list(PRED_COLUMNS)]


def session_group_folds_from_config(sessions=None):
    """Folds over the MM-Fit session ids (all 21 official sessions by default)."""
    if sessions is None:
        from awc.config import MMFIT_SPLIT
        sessions = [s for ids in MMFIT_SPLIT.values() for s in ids]
    return session_group_folds(sessions)
