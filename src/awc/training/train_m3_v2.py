"""Model 3 v2 benchmark: LR / HGB / GRU / TCN on causal features + EW-2 labels.

    python -m awc.training.train_m3_v2 --quick
    python -m awc.training.train_m3_v2 --all
"""
from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import StandardScaler

from awc.config import MMFIT_SPLIT, REPORTS, models_dir
from awc.evaluation.m3_eval import (
    PRED_COLUMNS,
    attach_ew,
    b1_speed_loss,
    bootstrap_macro_ew_auc,
    ew_targets,
    fit_protocol_controls,
    macro_within_exercise_auc,
    paired_bootstrap,
    session_group_folds,
    speed_slope_last_k,
)
from awc.features.fatigue_features_v2 import (
    FEATURES_V2_PATH,
    HR_FEATURE_COLS,
    NUMERIC_FEATURE_COLS,
    SESSION_FEATURE_COLS,
    SPEED_FEATURE_COLS,
    exercise_onehot_cols,
    feature_groups,
)
from awc.models.m3_fatigue import M3GRUv2, M3TCN, pad_batch
from awc.training.tracking import RunTracker, new_run, save_metrics, seed_everything

SEEDS = (42, 43, 44)
VARIANTS = {
    "V-full": "all",
    "V-noHR": "no_hr",
    "V-noPersonal": "no_personal",
    "V-noEx": "no_ex",
    "V-speedOnly": "speed_only",
}
# Continuity with v1 report names.
VARIANT_TO_V1 = {
    "V-full": "≈ B2 (general + HR) / B4 (with personal)",
    "V-noHR": "≈ B5 / B3 (no HR)",
    "V-noPersonal": "RQ3 ablation",
    "V-noEx": "cross-exercise generalisation",
    "V-speedOnly": "≈ speed rule features only",
}
PERSONAL_COLS = ["personal_speed_ratio", "set_idx_in_exercise"]


def load_features(path=None):
    path = Path(path) if path else FEATURES_V2_PATH
    if not path.is_file():
        from awc.bigdata.history import run_m3_v2_features
        run_m3_v2_features(use_spark=False)
    df = pd.read_parquet(path)
    # Attach EW-2 from label_v2 breakdown already stored as breakdown_i.
    parts = []
    for _, g in df.groupby(["session", "exercise", "set_id"], sort=False):
        gg = g.copy()
        n = int(gg["n_reps"].iloc[0])
        b = int(gg["breakdown_i"].iloc[0])
        y = ew_targets(n, None if b < 0 else b, h=2)
        idx = gg["rep_idx"].to_numpy(dtype=int)
        ew = np.full(len(gg), np.nan)
        ok = (idx >= 0) & (idx < n)
        ew[ok] = y[idx[ok]]
        gg["ew"] = ew
        parts.append(gg)
    return pd.concat(parts, ignore_index=True)


def cols_for_variant(variant: str):
    groups = feature_groups()
    if variant == "V-full":
        cols = list(NUMERIC_FEATURE_COLS) + groups["exercise"] + groups["masks"]
    elif variant == "V-noHR":
        cols = [c for c in NUMERIC_FEATURE_COLS if c not in HR_FEATURE_COLS]
        cols += groups["exercise"] + ["has_prev_set"]
    elif variant == "V-noPersonal":
        cols = [c for c in NUMERIC_FEATURE_COLS if c not in PERSONAL_COLS]
        cols += groups["exercise"] + groups["masks"]
    elif variant == "V-noEx":
        cols = list(NUMERIC_FEATURE_COLS) + groups["masks"]
    elif variant == "V-speedOnly":
        cols = list(SPEED_FEATURE_COLS) + ["rep_idx", "time_since_start"]
    else:
        raise ValueError(variant)
    return cols


def _matrix(df, cols):
    x = df[cols].to_numpy(dtype=np.float64)
    return np.nan_to_num(x, nan=0.0)


def _usable(df):
    return df[np.isfinite(df["ew"])].copy()


def train_lr(train, val, cols, seed=42):
    seed_everything(seed)
    tr, va = _usable(train), _usable(val)
    best_c, best_auc, best_clf, best_scaler = 1.0, -1.0, None, None
    for c in (0.1, 1.0, 10.0):
        scaler = StandardScaler()
        xtr = scaler.fit_transform(_matrix(tr, cols))
        xva = scaler.transform(_matrix(va, cols))
        clf = LogisticRegression(
            C=c, max_iter=500, class_weight="balanced", random_state=seed,
        )
        if len(np.unique(tr["ew"])) < 2:
            continue
        clf.fit(xtr, tr["ew"].to_numpy())
        proba = clf.predict_proba(xva)[:, 1]
        tmp = va.copy()
        tmp["score"] = proba
        m = macro_within_exercise_auc(tmp, h=2)
        auc = m["macro_auc"] if m["macro_auc"] is not None else (m["pooled_auc"] or 0.0)
        if auc >= best_auc:
            best_c, best_auc, best_clf, best_scaler = c, auc, clf, scaler
    return {"model": best_clf, "scaler": best_scaler, "C": best_c, "val_auc": best_auc, "cols": cols}


def train_hgb(train, val, cols, seed=42, quick=False):
    seed_everything(seed)
    tr, va = _usable(train), _usable(val)
    grid = {
        "max_depth": [3, 5],
        "learning_rate": [0.05, 0.1],
        "max_iter": [50] if quick else [200, 400],
    }
    if quick:
        grid = {"max_depth": [3], "learning_rate": [0.1], "max_iter": [50]}
    best, best_auc = None, -1.0
    xtr, ytr = _matrix(tr, cols), tr["ew"].to_numpy()
    xva = _matrix(va, cols)
    if len(np.unique(ytr)) < 2:
        return {"model": None, "val_auc": None, "cols": cols, "params": {}}
            # class weight via sample_weight
    pos = (ytr == 1).sum()
    neg = (ytr == 0).sum()
    w = np.where(ytr == 1, neg / max(pos, 1), 1.0)
    for params in ParameterGrid(grid):
        clf = HistGradientBoostingClassifier(
            random_state=seed, early_stopping=True, validation_fraction=0.15, **params,
        )
        clf.fit(xtr, ytr, sample_weight=w)
        proba = clf.predict_proba(xva)[:, 1]
        tmp = va.copy()
        tmp["score"] = proba
        m = macro_within_exercise_auc(tmp, h=2)
        auc = m["macro_auc"] if m["macro_auc"] is not None else (m["pooled_auc"] or 0.0)
        if auc >= best_auc:
            best_auc = auc
            best = {"model": clf, "params": params, "val_auc": auc, "cols": cols}
    return best


def _sets_as_sequences(df, cols):
    seqs = []
    for keys, g in df.groupby(["session", "exercise", "set_id"], sort=False):
        g = g.sort_values("rep_idx")
        x = _matrix(g, cols)
        ew = g["ew"].to_numpy(dtype=np.float64)
        vl = g["vl_next_2"].to_numpy(dtype=np.float64) if "vl_next_2" in g.columns else np.full(len(g), np.nan)
        meta = {
            "session": keys[0], "exercise": keys[1], "set_id": int(keys[2]),
            "n_reps": int(g["n_reps"].iloc[0]),
            "breakdown_i": int(g["breakdown_i"].iloc[0]),
            "split": str(g["split"].iloc[0]),
            "rep_idx": g["rep_idx"].to_numpy(dtype=int),
            "mean_speed": g["mean_speed"].to_numpy(dtype=np.float64) if "mean_speed" in g.columns else np.zeros(len(g)),
            "time_since_start": g["time_since_start"].to_numpy(dtype=np.float64),
        }
        seqs.append({"X": x.astype(np.float32), "ew": ew, "vl": vl, "meta": meta})
    return seqs


def _train_seq_model(arch, train_df, val_df, cols, seed=42, epochs=30, quick=False, vl_weight=0.3):
    seed_everything(seed)
    torch.set_num_threads(1)
    if quick:
        epochs = min(epochs, 3)
    train_s = _sets_as_sequences(train_df, cols)
    val_s = _sets_as_sequences(val_df, cols)
    if quick:
        train_s = train_s[:64]
        val_s = val_s[:32]
    in_dim = len(cols)
    model = M3GRUv2(in_dim) if arch == "gru_v2" else M3TCN(in_dim)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-3)
    # pos_weight from train EW labels
    y_all = np.concatenate([s["ew"][np.isfinite(s["ew"])] for s in train_s]) if train_s else np.array([0.0])
    n_pos = max(1.0, float((y_all == 1).sum()))
    n_neg = max(1.0, float((y_all == 0).sum()))
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32)
    bce = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight)
    # model already has sigmoid — use BCELoss with manual pos weight
    bce = nn.BCELoss(reduction="none")
    mse = nn.MSELoss(reduction="none")
    best_state, best_auc = None, -1.0
    for epoch in range(epochs):
        model.train()
        np.random.shuffle(train_s)
        for start in range(0, len(train_s), 16):
            batch = train_s[start:start + 16]
            x, lengths, _ = pad_batch([b["X"] for b in batch])
            risk, vl_pred = model(x, lengths)
            loss = 0.0
            for i, b in enumerate(batch):
                n = len(b["X"])
                y = torch.as_tensor(np.nan_to_num(b["ew"][:n], nan=-1.0), dtype=torch.float32)
                mask = torch.as_tensor(np.isfinite(b["ew"][:n]), dtype=torch.float32)
                w = torch.where(y > 0.5, torch.full_like(y, float(n_neg / n_pos)), torch.ones_like(y))
                loss = loss + ((bce(risk[i, :n], y.clamp(0, 1)) * w * mask).sum() / mask.sum().clamp_min(1))
                vl_t = torch.as_tensor(b["vl"][:n], dtype=torch.float32)
                vl_m = torch.isfinite(vl_t).float()
                if vl_m.sum() > 0:
                    loss = loss + vl_weight * ((mse(vl_pred[i, :n], torch.nan_to_num(vl_t, nan=0.0)) * vl_m).sum() / vl_m.sum())
            opt.zero_grad()
            loss.backward()
            opt.step()
        # val macro EW
        scores = _predict_seq(model, val_s)
        tmp = _scores_to_df(val_s, scores, model_name=arch, seed=seed)
        m = macro_within_exercise_auc(tmp, h=2)
        auc = m["macro_auc"] if m["macro_auc"] is not None else (m["pooled_auc"] or 0.0)
        if auc >= best_auc:
            best_auc = auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return {"model": model, "val_auc": best_auc, "cols": cols, "arch": arch}


def _predict_seq(model, seqs):
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(seqs), 32):
            batch = seqs[start:start + 32]
            x, lengths, _ = pad_batch([b["X"] for b in batch])
            risk, vl = model(x, lengths)
            for i, b in enumerate(batch):
                n = len(b["X"])
                out.append({
                    "risk": risk[i, :n].cpu().numpy(),
                    "vl": vl[i, :n].cpu().numpy(),
                })
    return out


def _scores_to_df(seqs, preds, model_name, seed=42, fold=-1):
    rows = []
    for s, p in zip(seqs, preds):
        m = s["meta"]
        for t, rep in enumerate(m["rep_idx"]):
            rows.append({
                "session": m["session"],
                "exercise": m["exercise"],
                "set_id": m["set_id"],
                "rep_idx": int(rep),
                "n_reps": m["n_reps"],
                "breakdown_i": m["breakdown_i"],
                "score": float(p["risk"][t]),
                "split": m["split"],
                "model": model_name,
                "seed": int(seed),
                "fold": int(fold),
                "vl_pred": float(p["vl"][t]),
                "vl_next_2": float(s["vl"][t]) if t < len(s["vl"]) else np.nan,
                "mean_speed": float(m["mean_speed"][t]),
                "time_since_start": float(m["time_since_start"][t]),
            })
    return pd.DataFrame(rows)


def predict_tabular(pack, df, model_name, seed=42, fold=-1):
    cols = pack["cols"]
    usable_idx = df.index
    x = _matrix(df, cols)
    if pack.get("scaler") is not None:
        x = pack["scaler"].transform(x)
    if pack["model"] is None:
        proba = np.full(len(df), 0.5)
    else:
        proba = pack["model"].predict_proba(x)[:, 1]
    out = df.copy()
    out["score"] = proba
    out["model"] = model_name
    out["seed"] = seed
    out["fold"] = fold
    keep = [c for c in PRED_COLUMNS if c in out.columns]
    extra = [c for c in ("vl_next_2", "mean_speed", "time_since_start", "ew") if c in out.columns]
    return out[keep + extra]


def _unit_job(payload):
    """Worker: train one (family, variant, seed[, fold]) and return metrics + preds."""
    torch.set_num_threads(1)
    family = payload["family"]
    variant = payload["variant"]
    seed = payload["seed"]
    fold = payload.get("fold", -1)
    quick = payload["quick"]
    train = payload["train"]
    val = payload["val"]
    test = payload["test"]
    cols = [c for c in cols_for_variant(variant) if c in train.columns]
    name = f"{family}:{variant}:seed{seed}:fold{fold}"
    print(f"[m3v2] start {name} cols={len(cols)} train={len(train)}", flush=True)
    try:
        if family == "lr":
            pack = train_lr(train, val, cols, seed=seed)
            pred_val = predict_tabular(pack, val, f"{family}_{variant}", seed, fold)
            pred_test = predict_tabular(pack, test, f"{family}_{variant}", seed, fold)
            model_obj = {"kind": "lr", "clf": pack["model"], "scaler": pack["scaler"], "cols": cols, "C": pack.get("C")}
        elif family == "hgb":
            pack = train_hgb(train, val, cols, seed=seed, quick=quick)
            pred_val = predict_tabular(pack, val, f"{family}_{variant}", seed, fold)
            pred_test = predict_tabular(pack, test, f"{family}_{variant}", seed, fold)
            model_obj = {"kind": "hgb", "clf": pack["model"], "cols": cols, "params": pack.get("params")}
        else:
            pack = _train_seq_model(family, train, val, cols, seed=seed, epochs=(3 if quick else 30), quick=quick)
            val_s = _sets_as_sequences(val, cols)
            test_s = _sets_as_sequences(test, cols)
            pred_val = _scores_to_df(val_s, _predict_seq(pack["model"], val_s), f"{family}_{variant}", seed, fold)
            pred_test = _scores_to_df(test_s, _predict_seq(pack["model"], test_s), f"{family}_{variant}", seed, fold)
            model_obj = {
                "kind": family, "state_dict": pack["model"].state_dict(),
                "cols": cols, "in_dim": len(cols),
            }
        val_m = macro_within_exercise_auc(pred_val, h=2)
        test_m = macro_within_exercise_auc(pred_test, h=2)
        # label_v2 leaves few EW positives on val → macro often undefined; fall back to pooled.
        val_auc = val_m["macro_auc"] if val_m["macro_auc"] is not None else val_m["pooled_auc"]
        test_auc = test_m["macro_auc"] if test_m["macro_auc"] is not None else test_m["pooled_auc"]
        return {
            "ok": True, "name": name, "family": family, "variant": variant,
            "seed": seed, "fold": fold,
            "val_macro_ew_auc": val_auc, "test_macro_ew_auc": test_auc,
            "val_pooled_ew_auc": val_m["pooled_auc"], "test_pooled_ew_auc": test_m["pooled_auc"],
            "pred_val": pred_val, "pred_test": pred_test, "model_obj": model_obj,
        }
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "name": name, "error": traceback.format_exc(), "exc": str(exc)}


def _forecast_metrics(pred_df):
    if "vl_pred" not in pred_df.columns or "vl_next_2" not in pred_df.columns:
        return {}
    y = pred_df["vl_next_2"].to_numpy(dtype=np.float64)
    p = pred_df["vl_pred"].to_numpy(dtype=np.float64)
    ok = np.isfinite(y) & np.isfinite(p)
    if ok.sum() < 5:
        return {}
    # persistence / trend baselines need mean_speed
    out = {
        "spearman": float(spearmanr(y[ok], p[ok]).correlation),
        "mae": float(mean_absolute_error(y[ok], p[ok])),
        "n": int(ok.sum()),
    }
    return out


def _persistence_forecast(df):
    """Predict vl_t as vl_next_2 (persistence)."""
    if "vl_t" not in df.columns or "vl_next_2" not in df.columns:
        return {}
    y = df["vl_next_2"].to_numpy(dtype=np.float64)
    p = df["vl_t"].to_numpy(dtype=np.float64)
    ok = np.isfinite(y) & np.isfinite(p)
    if ok.sum() < 5:
        return {}
    return {
        "spearman": float(spearmanr(y[ok], p[ok]).correlation),
        "mae": float(mean_absolute_error(y[ok], p[ok])),
        "n": int(ok.sum()),
    }


def run_benchmark(quick=False, all_variants=True, do_cv=True, n_jobs=-1):
    df = load_features()
    run = new_run(
        "m3v2_benchmark" + ("_quick" if quick else ""),
        {"quick": quick, "variants": list(VARIANTS), "seeds": list(SEEDS)},
    )
    families = ["lr", "hgb", "gru_v2"] if quick else ["lr", "hgb", "gru_v2", "tcn"]
    variants = ["V-full", "V-speedOnly"] if quick else list(VARIANTS)
    seeds = (42,) if quick else SEEDS
    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]
    test = df[df["split"] == "test_unseen"]

    jobs = []
    for fam in families:
        for var in variants:
            for seed in seeds:
                jobs.append({
                    "family": fam, "variant": var, "seed": seed, "fold": -1,
                    "quick": quick, "train": train, "val": val, "test": test,
                })

    # controls counted as units too
    total = len(jobs) + 1
    tracker = RunTracker(run, total_units=total, unit_name="job", tag="m3v2")
    results = []
    try:
        with tracker:
            tracker.set_phase("train")
            print(f"[m3v2] {len(jobs)} train jobs + controls", flush=True)
            pred_frames = []
            mdir = models_dir()
            mdir.mkdir(parents=True, exist_ok=True)
            # Sequential: call unit_done after each job so watch_run stays live.
            for i, job in enumerate(jobs, start=1):
                print(f"[m3v2] job {i}/{len(jobs)}", flush=True)
                r = _unit_job(job)
                if not r.get("ok"):
                    tracker.log(error=r.get("error", "fail"), unit=r.get("name"))
                    print(r.get("error"), flush=True)
                    continue
                results.append(r)
                tracker.unit_done(
                    r["name"],
                    val_macro_ew_auc=r["val_macro_ew_auc"] or 0.0,
                    test_macro_ew_auc=r["test_macro_ew_auc"] or 0.0,
                )
                pred_frames.append(r["pred_test"])
                stem = f"m3v2_{r['family']}_{r['variant']}_s{r['seed']}" + ("_quick" if quick else "")
                obj = r["model_obj"]
                if obj["kind"] in ("lr", "hgb"):
                    joblib.dump(obj, mdir / f"{stem}.joblib")
                else:
                    torch.save(obj, mdir / f"{stem}.pt")

            tracker.set_phase("controls")
            # Build control table from test+train using speed / position.
            ctrl_src = df[df["split"].isin(["train", "val", "test_unseen"])][
                ["session", "exercise", "set_id", "rep_idx", "n_reps", "breakdown_i",
                 "split", "mean_speed", "time_since_start"]
            ].rename(columns={"mean_speed": "speed"})
            ctrl_src["score"] = np.nan
            ctrl_src["model"] = "raw"
            ctrl_src["seed"] = 42
            ctrl_src["fold"] = -1
            controls = fit_protocol_controls(ctrl_src, h=2)
            pred_frames.append(controls[controls["split"] == "test_unseen"])
            tracker.unit_done("controls")

            tracker.set_phase("evaluate")
            all_preds = pd.concat(pred_frames, ignore_index=True)
            all_preds.to_parquet(run / "predictions.parquet", index=False)

            # Aggregate official-split table (mean over seeds).
            rows = []
            for (family, variant), g in pd.DataFrame([
                {k: r[k] for k in ("family", "variant", "seed", "val_macro_ew_auc", "test_macro_ew_auc")}
                for r in results
            ]).groupby(["family", "variant"]):
                model_name = f"{family}_{variant}"
                test_pred = all_preds[all_preds["model"] == model_name]
                if "seed" in test_pred.columns and test_pred["seed"].nunique() > 1:
                    keys = ["session", "exercise", "set_id", "rep_idx", "n_reps", "breakdown_i", "split"]
                    test_pred = (
                        test_pred.groupby(keys, as_index=False)
                        .agg(score=("score", "mean"), seed=("seed", "first"), fold=("fold", "first"))
                    )
                    test_pred["model"] = model_name
                macro = macro_within_exercise_auc(test_pred, h=2)
                ci = bootstrap_macro_ew_auc(test_pred, h=2, n=(50 if quick else 1000), seed=0)
                val_vals = pd.to_numeric(g["val_macro_ew_auc"], errors="coerce")
                rows.append({
                    "model": model_name,
                    "family": family,
                    "variant": variant,
                    "val_macro_ew_auc_mean": None if val_vals.isna().all() else float(val_vals.mean()),
                    "val_macro_ew_auc_std": None if val_vals.isna().all() else float(val_vals.std(ddof=0)),
                    "test_macro_ew_auc": macro["macro_auc"],
                    "test_pooled_ew_auc": macro["pooled_auc"],
                    "test_ci": ci,
                    "per_exercise": macro["per_exercise"],
                    "n_exercises": macro["n_exercises"],
                })

            for model in sorted(controls["model"].unique()):
                tp = controls[(controls["model"] == model) & (controls["split"] == "test_unseen")]
                macro = macro_within_exercise_auc(tp, h=2)
                ci = bootstrap_macro_ew_auc(tp, h=2, n=(50 if quick else 1000), seed=0)
                rows.append({
                    "model": model,
                    "family": "control",
                    "variant": model,
                    "val_macro_ew_auc_mean": None,
                    "val_macro_ew_auc_std": None,
                    "test_macro_ew_auc": macro["macro_auc"],
                    "test_pooled_ew_auc": macro["pooled_auc"],
                    "test_ci": ci,
                    "per_exercise": macro["per_exercise"],
                })

            # Paired bootstrap: best vs B1-trend / C-ex; V-full vs ablations
            best = max(
                (r for r in rows if r["family"] != "control" and r["test_macro_ew_auc"] is not None),
                key=lambda r: r["test_macro_ew_auc"],
                default=None,
            )
            paired = {}
            if best is not None:
                best_pred = all_preds[all_preds["model"] == best["model"]]
                for ctrl in ("B1-trend", "C-ex", "B1"):
                    cp = controls[(controls["model"] == ctrl) & (controls["split"] == "test_unseen")]
                    if len(cp) and len(best_pred):
                        paired[f"{best['model']}_vs_{ctrl}"] = paired_bootstrap(
                            best_pred, cp,
                            lambda s: macro_within_exercise_auc(s, h=2)["macro_auc"],
                            n=(50 if quick else 1000), seed=0,
                        )

            # Feature importance for hgb / lr on val (best variant by val)
            importance = {}
            hgb_res = [r for r in results if r["family"] == "hgb"]
            if hgb_res:
                top = max(hgb_res, key=lambda r: r["val_macro_ew_auc"] or 0)
                pack = top["model_obj"]
                if pack.get("clf") is not None:
                    va = _usable(val)
                    cols = pack["cols"]
                    xva, yva = _matrix(va, cols), va["ew"].to_numpy()
                    r = permutation_importance(pack["clf"], xva, yva, n_repeats=5, random_state=42, scoring="roc_auc")
                    importance["hgb"] = sorted(
                        [{"feature": c, "importance": float(v)} for c, v in zip(cols, r.importances_mean)],
                        key=lambda d: -d["importance"],
                    )[:20]
            lr_res = [r for r in results if r["family"] == "lr"]
            if lr_res:
                top = max(lr_res, key=lambda r: r["val_macro_ew_auc"] or 0)
                pack = top["model_obj"]
                if pack.get("clf") is not None:
                    coefs = pack["clf"].coef_.ravel()
                    importance["lr"] = sorted(
                        [{"feature": c, "coef": float(v)} for c, v in zip(pack["cols"], coefs)],
                        key=lambda d: -abs(d["coef"]),
                    )[:20]

            forecast = {}
            for fam in ("gru_v2", "tcn"):
                for r in results:
                    if r["family"] == fam and r["variant"] == "V-full" and r["seed"] == seeds[0]:
                        forecast[fam] = _forecast_metrics(r["pred_test"])
            forecast["persistence"] = _persistence_forecast(test)

            metrics = {
                "rows": rows,
                "paired": paired,
                "importance": importance,
                "forecast": forecast,
                "variant_to_v1": VARIANT_TO_V1,
                "best": best,
            }
            save_metrics(run, metrics)
            report = write_benchmark_report(metrics, run, quick=quick)
            tracker.finish(ok=True)
            return {"run_dir": str(run), "report": str(report), "metrics": metrics}
    except Exception:
        tracker.finish(ok=False, error=traceback.format_exc())
        raise


def _fmt_ci(ci):
    if not ci or ci.get("estimate") is None:
        return "n/a"
    if ci.get("ci_low") is None:
        return f"{ci['estimate']:.3f}"
    return f"{ci['estimate']:.3f} [{ci['ci_low']:.3f}, {ci['ci_high']:.3f}]"


def write_benchmark_report(metrics, run_dir, quick=False):
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / "m3_v2_benchmark.md"
    old = {
        "B1": 0.664, "B4": 0.432, "B5": 0.401, "C-ex": 0.629, "C-ex-leaky": 0.383,
        "B1-trend": 0.528, "C-pos": 0.607,
    }
    lines = [
        "# Model 3 v2 benchmark",
        "",
        f"Run: `{run_dir}`" + (" · **quick**" if quick else "") + ".",
        "Headline: **macro within-exercise EW-2 AUC** on `test_unseen` (protocol frozen 2026-11-22).",
        "Old numbers are Step 1 re-scored v1 macro EW-2 where available.",
        "",
        "## Mapping to v1 variants",
        "",
        "| v2 | v1 story |",
        "|---|---|",
    ]
    for k, v in VARIANT_TO_V1.items():
        lines.append(f"| {k} | {v} |")
    lines += [
        "",
        "## Main table",
        "",
        "| Model | Val macro EW-2 | Test macro EW-2 [95% CI] | Pooled EW-2 | Old (v1 re-score) |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in sorted(metrics["rows"], key=lambda x: (-(x["test_macro_ew_auc"] or -1), x["model"])):
        val = "—" if r["val_macro_ew_auc_mean"] is None else (
            f"{r['val_macro_ew_auc_mean']:.3f}"
            + (f" ± {r['val_macro_ew_auc_std']:.3f}" if r.get("val_macro_ew_auc_std") else "")
        )
        test = _fmt_ci(r.get("test_ci"))
        pooled = "—" if r["test_pooled_ew_auc"] is None else f"{r['test_pooled_ew_auc']:.3f}"
        old_v = old.get(r["model"])
        if old_v is None and r["model"] in ("B1", "B1-trend", "C-ex", "C-pos", "C-ex-leaky"):
            old_v = old.get(r["model"])
        old_s = "—" if old_v is None else f"{old_v:.3f}"
        lines.append(f"| {r['model']} | {val} | {test} | {pooled} | {old_s} |")

    lines += ["", "## Paired bootstrap", ""]
    for name, p in (metrics.get("paired") or {}).items():
        lines.append(
            f"- **{name}**: Δ={p.get('delta')} CI=[{p.get('ci_low')}, {p.get('ci_high')}] "
            f"p(Δ≤0)={p.get('p_delta_le_0')}"
        )
    lines += ["", "## Forecasting `vl_next_2`", ""]
    for name, f in (metrics.get("forecast") or {}).items():
        if not f:
            continue
        lines.append(f"- **{name}**: Spearman={f.get('spearman')}, MAE={f.get('mae')}, n={f.get('n')}")
    lines += ["", "## Feature importance (top)", ""]
    for kind, rows in (metrics.get("importance") or {}).items():
        lines.append(f"### {kind}")
        for row in rows[:10]:
            lines.append(f"- `{row.get('feature')}`: {row.get('importance', row.get('coef'))}")
    lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--all", action="store_true", help="full official-split benchmark")
    p.add_argument("--n-jobs", type=int, default=1, help="joblib workers (1 = safer on Windows)")
    args = p.parse_args(argv)
    out = run_benchmark(quick=args.quick, all_variants=True, do_cv=not args.quick, n_jobs=args.n_jobs)
    print(json.dumps({"run_dir": out["run_dir"], "report": out["report"], "best": out["metrics"].get("best")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
