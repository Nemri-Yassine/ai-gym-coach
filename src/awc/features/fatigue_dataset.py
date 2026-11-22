"""Model 3 sequences: one sample = one set = sequence of reps (MM-Fit only).

Normalisations: general (global train z-score) vs personal (within-session baseline
from step 2.5, fallback to global when has_baseline = 0).

Labels
------
- ``label_v1`` / ``breakdown_index`` (legacy): first rep with speed drop ≥ threshold
  vs mean of reps 0–1 (optional form gate, off by default).
- ``label_v2`` / ``breakdown_index_v2`` (**headline**): robust breakdown — speed loss
  ≥ 20 % vs the reference **and** it persists (rep b+1 also ≥ 15 % loss, or b is the
  last rep). Reference speed = median of reps 0–2 when the set has ≥ 6 reps, else
  mean of reps 0–1. Single slow reps (pause / hesitation) no longer count.
- ``vl_next_k`` (auxiliary forecast): velocity loss of rep t+k relative to the same
  reference; NaN when t+k does not exist. The model at t may only use reps ≤ t.

Features at rep t use only reps ≤ t (causal). form_score remains an *input* with its mask.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from awc.config import MMFIT_SPLIT, PROCESSED

REP_TABLE = PROCESSED / "rep_table.parquet"
BASELINES = PROCESSED / "baselines.parquet"
M3_DIR = PROCESSED / "m3"
FEATURE_COLS = [
    "duration_s", "rom", "mean_speed", "form_score", "hr_end", "hr_rise",
    "rep_frac", "time_since_start",
]
MASK_COLS = ["form_mask", "hr_feat_mask"]
SPEED_DROP_GRID = (0.15, 0.20, 0.25)


def _split_of(session: str) -> str:
    for name, ids in MMFIT_SPLIT.items():
        if session in ids:
            return name
    return "unused"


def speed_reference(speeds):
    """Reference speed for velocity-loss labels.

    Sets with ≥ 6 reps: median of reps 0–2. Shorter sets: mean of reps 0–1.
    """
    speeds = np.asarray(speeds, dtype=np.float64)
    n = len(speeds)
    if n < 2:
        return np.nan
    if n >= 6:
        ref = np.nanmedian(speeds[:3])
    else:
        ref = np.nanmean(speeds[:2])
    if not np.isfinite(ref) or ref <= 0:
        return np.nan
    return float(ref)


def velocity_loss(speeds, ref=None):
    """vl_t = 1 − speed_t / ref. Same length as speeds; NaN where speed or ref bad."""
    speeds = np.asarray(speeds, dtype=np.float64)
    if ref is None:
        ref = speed_reference(speeds)
    out = np.full(len(speeds), np.nan, dtype=np.float64)
    if not np.isfinite(ref) or ref <= 0:
        return out
    ok = np.isfinite(speeds)
    out[ok] = 1.0 - speeds[ok] / float(ref)
    return out


def breakdown_index(speeds, form_scores=None, speed_drop=0.20, form_thresh=0.5, use_form=False):
    """label_v1: first rep where speed dropped ≥ speed_drop vs mean of first 2.

    use_form=False (default): speed only. EC3D-trained Model 2 does not carry over to
    MM-Fit, so form_score must not define the label. When use_form=True, also fire if
    form_score < form_thresh (legacy / ablation only).
    """
    speeds = np.asarray(speeds, dtype=np.float64)
    n = len(speeds)
    if n < 3:
        return None
    base = np.nanmean(speeds[:2])
    if not np.isfinite(base) or base <= 0:
        return None
    form_scores = np.asarray(form_scores if form_scores is not None else [np.nan] * n, dtype=np.float64)
    for i in range(2, n):
        speed_hit = np.isfinite(speeds[i]) and speeds[i] <= (1.0 - speed_drop) * base
        form_hit = use_form and np.isfinite(form_scores[i]) and form_scores[i] < form_thresh
        if speed_hit or form_hit:
            return int(i)
    return None


def breakdown_index_v2(
    speeds,
    speed_drop=0.20,
    persist_drop=0.15,
):
    """label_v2 (headline): robust breakdown with persistence.

    Breakdown at rep b only if velocity loss ≥ ``speed_drop`` (default 20 %)
    **and** it persists: either b is the last rep, or rep b+1 also has loss
    ≥ ``persist_drop`` (default 15 %). Reference = ``speed_reference(speeds)``.
    Scanning starts at rep 2 (reps 0–1 define / help the reference).
    """
    speeds = np.asarray(speeds, dtype=np.float64)
    n = len(speeds)
    if n < 3:
        return None
    vl = velocity_loss(speeds)
    for i in range(2, n):
        if not np.isfinite(vl[i]) or vl[i] < speed_drop:
            continue
        if i == n - 1:
            return int(i)
        if np.isfinite(vl[i + 1]) and vl[i + 1] >= persist_drop:
            return int(i)
    return None


def vl_next_k(speeds, k=2, ref=None):
    """Forecast target: velocity loss of rep t+k. NaN on the last k reps.

    Causal: the value at t is a property of future speed, never used as a
    feature at t. Labels never read reps beyond t+k for this target.
    """
    speeds = np.asarray(speeds, dtype=np.float64)
    k = int(k)
    n = len(speeds)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0 or k < 1:
        return out
    if ref is None:
        ref = speed_reference(speeds)
    vl = velocity_loss(speeds, ref=ref)
    for t in range(n - k):
        out[t] = vl[t + k]
    return out


def risk_labels(n, breakdown_i, horizon=2):
    """risk[t] = 1 from (breakdown_i − horizon) through the end of the set.

    Once the set has broken down, the right call stays "stop", so risk stays 1
    after the breakdown as well as in the warning window before it.
    """
    risk = np.zeros(n, dtype=np.float32)
    if breakdown_i is None:
        return risk
    start = max(0, int(breakdown_i) - int(horizon))
    risk[start:] = 1.0
    return risk


def fatigue_labels(n):
    if n <= 1:
        return np.zeros(n, dtype=np.float32)
    return (np.arange(n, dtype=np.float32) / float(n - 1))


def build_set_records(
    rep_df: pd.DataFrame,
    base_df: pd.DataFrame,
    speed_drop=0.20,
    use_form=False,
    label_version="v1",
):
    """List of set dicts with raw features and labels (before normalisation).

    ``label_version``:
      - ``v1``: ``breakdown_i`` = label_v1 (legacy). Also stores ``breakdown_i_v2``.
      - ``v2``: ``breakdown_i`` = label_v2 (headline). Also stores ``breakdown_i_v1``.
    Both versions always compute ``vl_next_2``.
    """
    base_key = base_df.set_index(["session", "exercise", "set_id"])
    records = []
    for (session, exercise, set_id), g in rep_df.groupby(["session", "exercise", "set_id"]):
        g = g.sort_values("rep_idx")
        n = len(g)
        if n < 2:
            continue
        duration = g["duration_s"].to_numpy(dtype=np.float64)
        rom = g["rom"].to_numpy(dtype=np.float64)
        speed = g["mean_speed"].to_numpy(dtype=np.float64)
        form = g["form_score"].to_numpy(dtype=np.float64)
        hr_end = g["hr_end"].to_numpy(dtype=np.float64)
        hr_rise = g["hr_rise"].to_numpy(dtype=np.float64)
        hr_mask = g["hr_mask"].to_numpy(dtype=np.float64)
        time_since = np.cumsum(duration) - duration
        rep_frac = np.arange(n, dtype=np.float64) / max(n - 1, 1)
        bd_v1 = breakdown_index(speed, form, speed_drop=speed_drop, use_form=use_form)
        bd_v2 = breakdown_index_v2(speed, speed_drop=speed_drop)
        bd = bd_v2 if label_version == "v2" else bd_v1
        feats = np.column_stack([
            duration, rom, speed, form, hr_end, hr_rise, rep_frac, time_since,
        ]).astype(np.float32)
        form_mask = np.isfinite(form).astype(np.float32)
        hr_feat_mask = (hr_mask > 0).astype(np.float32)
        masks = np.column_stack([form_mask, hr_feat_mask]).astype(np.float32)
        feats = np.nan_to_num(feats, nan=0.0)
        try:
            brow = base_key.loc[(session, exercise, set_id)]
            if isinstance(brow, pd.DataFrame):
                brow = brow.iloc[0]
            has_baseline = int(brow.get("has_baseline", 0))
            personal = {
                "duration_s": (brow.get("base_duration_mean"), brow.get("base_duration_std")),
                "rom": (brow.get("base_rom_mean"), brow.get("base_rom_std")),
                "mean_speed": (brow.get("base_speed_mean"), brow.get("base_speed_std")),
                "hr_rise": (brow.get("base_hr_rise_mean"), brow.get("base_hr_rise_std")),
            }
        except KeyError:
            has_baseline = 0
            personal = {}
        records.append({
            "session": session,
            "exercise": exercise,
            "set_id": int(set_id),
            "set_idx_in_exercise": int(g["set_idx_in_exercise"].iloc[0]),
            "split": _split_of(session),
            "X": feats,
            "masks": masks,
            "fatigue": fatigue_labels(n),
            "risk": risk_labels(n, bd),
            "breakdown_i": bd,
            "breakdown_i_v1": bd_v1,
            "breakdown_i_v2": bd_v2,
            "label_v1": bd_v1,
            "label_v2": bd_v2,
            "vl_next_2": vl_next_k(speed, k=2).astype(np.float32),
            "vl_t": velocity_loss(speed).astype(np.float32),
            "has_baseline": has_baseline,
            "personal": personal,
            "raw_speed": speed.astype(np.float32),
            "n": n,
            "label_version": label_version,
        })
    return records


def _global_stats(records, feature_idx):
    """Mean/std over all train reps for selected feature columns."""
    chunks = [r["X"][:, feature_idx] for r in records if r["split"] == "train"]
    if not chunks:
        return np.zeros(len(feature_idx)), np.ones(len(feature_idx))
    flat = np.concatenate(chunks, axis=0)
    mean = flat.mean(axis=0)
    std = flat.std(axis=0)
    std[std < 1e-6] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def normalize_records(records, mode="general", stats=None):
    """Return new list with X normalised. mode in {general, personal}."""
    # indices in FEATURE_COLS
    idx = {name: i for i, name in enumerate(FEATURE_COLS)}
    z_cols = ["duration_s", "rom", "mean_speed", "form_score", "hr_end", "hr_rise"]
    z_idx = [idx[c] for c in z_cols]
    if stats is None:
        mean, std = _global_stats(records, z_idx)
        stats = {"mean": mean.tolist(), "std": std.tolist(), "cols": z_cols}
    else:
        mean = np.asarray(stats["mean"], dtype=np.float32)
        std = np.asarray(stats["std"], dtype=np.float32)

    out = []
    for r in records:
        x = r["X"].copy()
        if mode == "general" or r["has_baseline"] == 0:
            x[:, z_idx] = (x[:, z_idx] - mean) / std
        else:
            # personal for duration/rom/speed/hr_rise; form/hr_end stay global
            pers_map = {
                "duration_s": "duration_s",
                "rom": "rom",
                "mean_speed": "mean_speed",
                "hr_rise": "hr_rise",
            }
            for j, col in enumerate(z_cols):
                if col in pers_map and col in r["personal"]:
                    mu, sg = r["personal"][col]
                    if mu is not None and np.isfinite(mu):
                        s = sg if sg is not None and np.isfinite(sg) and sg > 1e-6 else 1.0
                        x[:, idx[col]] = (x[:, idx[col]] - float(mu)) / float(s)
                        continue
                x[:, idx[col]] = (x[:, idx[col]] - mean[j]) / std[j]
        nr = dict(r)
        nr["X"] = x.astype(np.float32)
        nr["norm"] = mode
        out.append(nr)
    return out, stats


def _bd_to_arr(records, key="breakdown_i"):
    return np.array(
        [-1 if r.get(key) is None else int(r[key]) for r in records],
        dtype=np.int32,
    )


def save_dataset(records, stats, out_dir=M3_DIR, name="general"):
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"sets_{name}.npz"
    # ragged: store as object arrays
    payload = {
        "session": np.array([r["session"] for r in records], dtype=object),
        "exercise": np.array([r["exercise"] for r in records], dtype=object),
        "set_id": np.array([r["set_id"] for r in records], dtype=np.int32),
        "set_idx_in_exercise": np.array([r["set_idx_in_exercise"] for r in records], dtype=np.int32),
        "split": np.array([r["split"] for r in records], dtype=object),
        "has_baseline": np.array([r["has_baseline"] for r in records], dtype=np.int32),
        "breakdown_i": _bd_to_arr(records, "breakdown_i"),
        "breakdown_i_v1": _bd_to_arr(records, "breakdown_i_v1"),
        "breakdown_i_v2": _bd_to_arr(records, "breakdown_i_v2"),
        "X": np.array([r["X"] for r in records], dtype=object),
        "masks": np.array([r["masks"] for r in records], dtype=object),
        "fatigue": np.array([r["fatigue"] for r in records], dtype=object),
        "risk": np.array([r["risk"] for r in records], dtype=object),
        "vl_next_2": np.array([r.get("vl_next_2", np.full(r["n"], np.nan)) for r in records], dtype=object),
        "vl_t": np.array([r.get("vl_t", np.full(r["n"], np.nan)) for r in records], dtype=object),
        "raw_speed": np.array([r["raw_speed"] for r in records], dtype=object),
        "feature_cols": np.array(FEATURE_COLS),
        "label_version": np.array([r.get("label_version", "v1") for r in records], dtype=object),
    }
    np.savez_compressed(path, **payload)
    (out_dir / f"stats_{name}.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    counts = {s: int((payload["split"] == s).sum()) for s in ("train", "val", "test_seen", "test_unseen", "unused")}
    (out_dir / f"counts_{name}.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    return path, counts


def breakdown_stats(records, key="breakdown_i"):
    """Per-exercise: n sets, breakdown rate, median breakdown rep index."""
    rows = []
    for ex in sorted({r["exercise"] for r in records}):
        subset = [r for r in records if r["exercise"] == ex]
        bds = [r[key] for r in subset if r.get(key) is not None]
        rate = len(bds) / max(len(subset), 1)
        med = float(np.median(bds)) if bds else None
        rows.append({
            "exercise": ex,
            "n_sets": len(subset),
            "breakdown_rate": float(rate),
            "median_breakdown_rep": med,
        })
    return rows


def sensitivity_breakdown_stats(rep_df, base_df, drops=SPEED_DROP_GRID):
    """Breakdown rate per exercise for speed-drop thresholds 15 / 20 / 25 % (label_v1)."""
    out = {"by_drop": {}, "label_v2": None}
    for drop in drops:
        raw = build_set_records(rep_df, base_df, speed_drop=float(drop), use_form=False, label_version="v1")
        out["by_drop"][f"{int(round(drop * 100))}pct"] = breakdown_stats(raw, key="breakdown_i_v1")
    raw_v2 = build_set_records(rep_df, base_df, speed_drop=0.20, use_form=False, label_version="v2")
    out["label_v2"] = breakdown_stats(raw_v2, key="breakdown_i_v2")
    out["rule"] = {
        "label_v1": "first rep with speed loss ≥ drop vs mean(reps 0–1)",
        "label_v2": (
            "speed loss ≥ 20% vs ref AND persists (b+1 ≥ 15% or b last); "
            "ref = median(reps 0–2) if n≥6 else mean(reps 0–1)"
        ),
    }
    return out


def build_all(speed_drop=0.20, use_form=False, label_version="v1"):
    rep_df = pd.read_parquet(REP_TABLE)
    base_df = pd.read_parquet(BASELINES)
    sens = sensitivity_breakdown_stats(rep_df, base_df)
    (M3_DIR).mkdir(parents=True, exist_ok=True)
    (M3_DIR / "breakdown_stats_v2.json").write_text(json.dumps(sens, indent=2), encoding="utf-8")

    raw = build_set_records(
        rep_df, base_df, speed_drop=speed_drop, use_form=use_form, label_version=label_version,
    )
    stats_rows = breakdown_stats(raw)
    (M3_DIR / "breakdown_stats.json").write_text(json.dumps(stats_rows, indent=2), encoding="utf-8")
    for row in stats_rows:
        print(
            f"{row['exercise']}: sets={row['n_sets']} "
            f"breakdown_rate={row['breakdown_rate']:.3f} "
            f"median_bd_rep={row['median_breakdown_rep']}",
            flush=True,
        )
    print("label_v2 rates:", flush=True)
    for row in sens["label_v2"]:
        print(
            f"  {row['exercise']}: rate={row['breakdown_rate']:.3f} "
            f"(n={row['n_sets']})",
            flush=True,
        )
    general, stats = normalize_records(raw, mode="general")
    personal, _ = normalize_records(raw, mode="personal", stats=stats)
    p1, c1 = save_dataset(general, stats, name="general")
    p2, c2 = save_dataset(personal, stats, name="personal")
    return {
        "general": (str(p1), c1),
        "personal": (str(p2), c2),
        "n_raw": len(raw),
        "breakdown_stats": stats_rows,
        "breakdown_stats_v2": sens,
        "use_form": use_form,
        "label_version": label_version,
    }


def features_are_causal(record) -> bool:
    """Sanity: X[t] must not depend on future reps (rep_frac and time_since are non-decreasing)."""
    x = record["X"]
    rep_frac = x[:, FEATURE_COLS.index("rep_frac")]
    tss = x[:, FEATURE_COLS.index("time_since_start")]
    return bool(np.all(np.diff(rep_frac) >= -1e-6) and np.all(np.diff(tss) >= -1e-6))
