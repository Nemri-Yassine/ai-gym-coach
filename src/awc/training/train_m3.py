"""Train / evaluate Model 3 variants B1–B5 on MM-Fit (no fine-tune stage).

Fair B1 uses a continuous speed-loss score for AUC (not a 0/1 step).
Alert thresholds for B2–B5 are chosen on val (Youden or ≤1 FA/session).
Never tune on test_unseen.

    python -m awc.training.train_m3 --all
    python -m awc.training.train_m3 --all --quick
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import OneHotEncoder

import pandas as pd

from awc.config import MMFIT_CLASSES, PROCESSED, models_dir
from awc.evaluation.m3_eval import (
    PRED_COLUMNS,
    b1_speed_loss,
    bootstrap_macro_ew_auc,
    fit_protocol_controls,
    macro_within_exercise_auc,
    pooled_v1_auc,
)
from awc.features.fatigue_dataset import FEATURE_COLS, M3_DIR, build_all
from awc.models.m3_fatigue import M3Model, pad_batch, rule_baseline_alert
from awc.training.tracking import RunTracker, new_run, save_metrics, seed_everything

IN_DIM = len(FEATURE_COLS) + 2
SEEDS = (42, 43, 44)


def load_npz(name="general"):
    path = M3_DIR / f"sets_{name}.npz"
    if not path.is_file():
        build_all(use_form=False)
    z = np.load(path, allow_pickle=True)
    return {k: z[k] for k in z.files}


def _records(pack, split):
    idx = [i for i, s in enumerate(pack["split"]) if s == split]
    out = []
    for i in idx:
        x = pack["X"][i]
        m = pack["masks"][i]
        xm = np.concatenate([x, m], axis=1).astype(np.float32)
        raw_speed = pack["raw_speed"][i] if "raw_speed" in pack else pack["X"][i][:, FEATURE_COLS.index("mean_speed")]
        out.append({
            "X": xm,
            "fatigue": pack["fatigue"][i].astype(np.float32),
            "risk": pack["risk"][i].astype(np.float32),
            "session": str(pack["session"][i]),
            "exercise": str(pack["exercise"][i]),
            "set_id": int(pack["set_id"][i]),
            "set_idx": int(pack["set_idx_in_exercise"][i]),
            "breakdown_i": int(pack["breakdown_i"][i]),
            "speed": np.asarray(raw_speed, dtype=np.float64),
            "n": int(len(xm)),
            "hr_mask": pack["masks"][i][:, 1].astype(np.float32),
        })
    return out


def _apply_hr(records, hr_on: bool):
    out = []
    for r in records:
        x = r["X"].copy()
        if not hr_on:
            hr_end_i = FEATURE_COLS.index("hr_end")
            hr_rise_i = FEATURE_COLS.index("hr_rise")
            x[:, hr_end_i] = 0.0
            x[:, hr_rise_i] = 0.0
            x[:, len(FEATURE_COLS) + 1] = 0.0
        nr = dict(r)
        nr["X"] = x
        out.append(nr)
    return out


def _batches(records, batch=32, shuffle=False):
    order = np.arange(len(records))
    if shuffle:
        np.random.shuffle(order)
    for start in range(0, len(order), batch):
        sl = [records[i] for i in order[start:start + batch]]
        x, lengths, _ = pad_batch([s["X"] for s in sl])
        fat, _, _ = pad_batch([s["fatigue"][:, None] for s in sl])
        risk, _, _ = pad_batch([s["risk"][:, None] for s in sl])
        yield x, lengths, fat.squeeze(-1), risk.squeeze(-1), sl


def train_model(records_train, records_val, epochs=30, lr=1e-3, batch=32, quick=False, pos_weight=3.0, seed=42):
    seed_everything(seed)
    if quick:
        epochs = 1
        records_train = records_train[:min(64, len(records_train))]
        records_val = records_val[:min(32, len(records_val))]
    model = M3Model(in_dim=IN_DIM, hidden=32)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCELoss(reduction="none")
    mse = nn.MSELoss(reduction="none")
    best_state, best_auc = None, -1.0
    for _epoch in range(epochs):
        model.train()
        for x, lengths, fat, risk, _sl in _batches(records_train, batch=batch, shuffle=True):
            pred_f, pred_r = model(x, lengths)
            mask = torch.arange(x.shape[1])[None, :] < lengths[:, None]
            loss_f = (mse(pred_f, fat) * mask).sum() / mask.sum().clamp_min(1)
            w = torch.where(risk > 0.5, torch.full_like(risk, pos_weight), torch.ones_like(risk))
            loss_r = (bce(pred_r, risk) * w * mask).sum() / mask.sum().clamp_min(1)
            loss = loss_f + loss_r
            opt.zero_grad()
            loss.backward()
            opt.step()
        metrics = evaluate_scores(*_predict(model, records_val), records_val, thresh=0.7)
        if metrics["risk_auc"] is not None and metrics["risk_auc"] >= best_auc:
            best_auc = metrics["risk_auc"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def _predict(model, records):
    model.eval()
    fats, risks = [], []
    with torch.no_grad():
        for x, lengths, _f, _r, sl in _batches(records, batch=64, shuffle=False):
            pf, pr = model(x, lengths)
            for i, s in enumerate(sl):
                n = len(s["X"])
                fats.append(pf[i, :n].cpu().numpy())
                risks.append(pr[i, :n].cpu().numpy())
    return fats, risks


def speed_loss_scores(speeds):
    """Continuous score per rep: max(0, 1 - speed / mean(first 2))."""
    speeds = np.asarray(speeds, dtype=np.float64)
    n = len(speeds)
    out = np.zeros(n, dtype=np.float64)
    if n < 2:
        return out
    base = np.nanmean(speeds[:2])
    if not np.isfinite(base) or base <= 0:
        return out
    for i in range(n):
        if np.isfinite(speeds[i]):
            out[i] = max(0.0, 1.0 - float(speeds[i]) / base)
    return out


def warning_lead_time(risk_pred, breakdown_i, thresh=0.7):
    if breakdown_i is None or breakdown_i < 0:
        return None
    alerts = np.where(np.asarray(risk_pred) >= thresh)[0]
    if len(alerts) == 0:
        return 0.0
    first = int(alerts[0])
    if first > breakdown_i:
        return 0.0
    return float(breakdown_i - first)


def false_alarms_per_session(records, risk_preds, thresh=0.7):
    by_sess = {}
    for r, pred in zip(records, risk_preds):
        bd = r["breakdown_i"]
        if bd is not None and bd >= 0:
            continue
        alerts = int(np.sum(np.asarray(pred) >= thresh))
        by_sess.setdefault(r["session"], 0)
        by_sess[r["session"]] += alerts
    if not by_sess:
        return 0.0
    return float(np.mean(list(by_sess.values())))


def _set_speed_loss(r):
    """Measured end-of-set speed loss vs first-2 mean (for Spearman)."""
    sp = r["speed"]
    if len(sp) < 3:
        return np.nan
    base = np.nanmean(sp[:2])
    if not np.isfinite(base) or base <= 0:
        return np.nan
    return float(1.0 - sp[-1] / base)


def evaluate_scores(fats, risks, records, thresh=0.7):
    if not records:
        return {
            "risk_auc": None, "lead_time": None, "pct_warned_1plus": None,
            "false_alarms": None, "spearman_set_idx": None, "spearman_speed_loss": None,
            "n_sets": 0, "thresh": thresh,
        }
    y_true = np.concatenate([r["risk"] for r in records])
    y_pred = np.concatenate(risks)
    auc = float(roc_auc_score(y_true, y_pred)) if len(np.unique(y_true)) > 1 else None
    leads, warned = [], []
    for r, pred in zip(records, risks):
        bd = r["breakdown_i"] if r["breakdown_i"] >= 0 else None
        lt = warning_lead_time(pred, bd, thresh=thresh)
        if lt is not None:
            leads.append(lt)
            warned.append(1.0 if lt >= 1.0 else 0.0)
    last_fat = [float(f[-1]) for f in fats]
    set_idx = [r["set_idx"] for r in records]
    speed_losses = [_set_speed_loss(r) for r in records]
    spearman_idx = None
    if len(set_idx) >= 3 and len(set(set_idx)) > 1:
        spearman_idx = float(spearmanr(last_fat, set_idx).correlation)
    spearman_sl = None
    ok = np.isfinite(speed_losses)
    if ok.sum() >= 3:
        spearman_sl = float(spearmanr(np.asarray(last_fat)[ok], np.asarray(speed_losses)[ok]).correlation)
    return {
        "risk_auc": auc,
        "lead_time": float(np.mean(leads)) if leads else None,
        "pct_warned_1plus": float(np.mean(warned)) if warned else None,
        "false_alarms": false_alarms_per_session(records, risks, thresh=thresh),
        "spearman_set_idx": spearman_idx,
        "spearman_speed_loss": spearman_sl,
        "n_sets": len(records),
        "thresh": float(thresh),
    }


def evaluate_model(model, records, thresh=0.7):
    fats, risks = _predict(model, records)
    return evaluate_scores(fats, risks, records, thresh=thresh)


def pick_threshold_on_val(risks, records, mode="youden"):
    """Choose alert threshold on val only. mode: youden | fa1."""
    y_true = np.concatenate([r["risk"] for r in records])
    y_score = np.concatenate(risks)
    if len(np.unique(y_true)) < 2:
        return 0.7
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    if mode == "youden":
        j = tpr - fpr
        return float(thresholds[int(np.argmax(j))])
    # ≤ 1 false alarm per session: try descending thresholds
    cands = sorted({float(t) for t in thresholds if np.isfinite(t)}, reverse=True)
    cands = [t for t in cands if 0.05 <= t <= 0.95] or [0.7]
    best = cands[0]
    for t in cands:
        fa = false_alarms_per_session(records, risks, thresh=t)
        if fa <= 1.0:
            best = t
            break
    return best


def evaluate_rule(records, drop=0.25, alert_drop=None):
    """B1 with continuous speed-loss score for AUC; binary alert at alert_drop (default=drop)."""
    alert_drop = drop if alert_drop is None else alert_drop
    scores, binary = [], []
    for r in records:
        sc = speed_loss_scores(r["speed"])
        scores.append(sc.astype(np.float32))
        pred = (sc >= alert_drop).astype(np.float32)
        # once alerted, stay on (match "stop" through end of set)
        if pred.any():
            first = int(np.argmax(pred))
            pred[first:] = 1.0
        binary.append(pred)
    # AUC on continuous scores vs risk labels
    yt = np.concatenate([r["risk"] for r in records])
    ys = np.concatenate(scores)
    auc = float(roc_auc_score(yt, ys)) if len(np.unique(yt)) > 1 else None
    # lead / FA use the binary alerts at alert_drop
    # fabricate "fats" as zeros for spearman slots
    fats = [np.zeros(len(r["X"]), dtype=np.float32) for r in records]
    metrics = evaluate_scores(fats, binary, records, thresh=0.5)
    metrics["risk_auc"] = auc  # override with continuous-score AUC
    metrics["drop"] = float(drop)
    alert_rate = float(np.mean([1.0 if p.any() else 0.0 for p in binary]))
    metrics["alert_rate"] = alert_rate
    return metrics


def evaluate_exercise_control(train, test):
    """Logistic regression on one-hot exercise + rep_idx/n only."""
    def rows(recs):
        xs, ys = [], []
        for r in recs:
            n = r["n"]
            for t in range(n):
                xs.append([r["exercise"], t / max(n - 1, 1)])
                ys.append(float(r["risk"][t]))
        return xs, np.asarray(ys)

    x_tr, y_tr = rows(train)
    x_te, y_te = rows(test)
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    ex_tr = enc.fit_transform([[row[0]] for row in x_tr])
    ex_te = enc.transform([[row[0]] for row in x_te])
    Xtr = np.column_stack([ex_tr, [row[1] for row in x_tr]])
    Xte = np.column_stack([ex_te, [row[1] for row in x_te]])
    if len(np.unique(y_tr)) < 2:
        return {"risk_auc": None, "n_sets": len(test)}
    clf = LogisticRegression(max_iter=500, class_weight="balanced")
    clf.fit(Xtr, y_tr)
    proba = clf.predict_proba(Xte)[:, 1]
    auc = float(roc_auc_score(y_te, proba)) if len(np.unique(y_te)) > 1 else None
    return {"risk_auc": auc, "n_sets": len(test), "name": "exercise_only"}


def spearman_diagnostics(records):
    """Explain negative Spearman(fatigue, set_idx): fewer reps later? exercise order?"""
    n_reps = [r["n"] for r in records]
    set_idx = [r["set_idx"] for r in records]
    corr_n = float(spearmanr(n_reps, set_idx).correlation) if len(set(set_idx)) > 1 else None
    # exercise order: first occurrence index in session
    return {
        "spearman_n_reps_vs_set_idx": corr_n,
        "mean_n_reps_by_set_idx": {
            str(k): float(np.mean([r["n"] for r in records if r["set_idx"] == k]))
            for k in sorted(set(set_idx))
        },
    }


VARIANTS = {
    "B1": {"norm": None, "hr": None, "rule": True},
    "B2": {"norm": "general", "hr": True, "rule": False},
    "B3": {"norm": "personal", "hr": False, "rule": False},
    "B4": {"norm": "personal", "hr": True, "rule": False},
    "B5": {"norm": "general", "hr": False, "rule": False},
}


def _mean_std(values):
    arr = np.asarray([v for v in values if v is not None], dtype=np.float64)
    if len(arr) == 0:
        return None, None
    return float(arr.mean()), float(arr.std(ddof=0))


def _rep_rows_from_records(records, scores, model, seed=42, fold=-1):
    """One prediction row per rep (protocol schema)."""
    rows = []
    for r, score in zip(records, scores):
        score = np.asarray(score, dtype=np.float64)
        n = int(r["n"])
        tss = r["X"][:, FEATURE_COLS.index("time_since_start")]
        for t in range(n):
            rows.append({
                "session": r["session"],
                "exercise": r["exercise"],
                "set_id": int(r["set_id"]),
                "rep_idx": int(t),
                "n_reps": n,
                "breakdown_i": int(r["breakdown_i"]) if r["breakdown_i"] is not None else -1,
                "score": float(score[t]) if t < len(score) and np.isfinite(score[t]) else float("nan"),
                "split": r.get("split", "unused"),
                "model": model,
                "seed": int(seed),
                "fold": int(fold),
                "speed": float(r["speed"][t]) if t < len(r["speed"]) else float("nan"),
                "time_since_start": float(tss[t]) if t < len(tss) else float(t),
            })
    return rows


def _records_all_splits(pack, hr_on):
    out = []
    for split in ("train", "val", "test_seen", "test_unseen"):
        for r in _apply_hr(_records(pack, split), hr_on):
            nr = dict(r)
            nr["split"] = split
            out.append(nr)
    return out


def save_predictions_parquet(run_dir, rows):
    """Write predictions.parquet with the frozen protocol columns (+ helpers)."""
    df = pd.DataFrame(rows)
    for col in PRED_COLUMNS:
        if col not in df.columns:
            df[col] = -1 if col in ("seed", "fold") else np.nan
    path = Path(run_dir) / "predictions.parquet"
    df.to_parquet(path, index=False)
    return path


def run_variant(name, quick=False, epochs=30, seeds=SEEDS, thresh_mode="youden", save_preds=False):
    cfg = VARIANTS[name]
    run_name = f"m3_{name.lower()}_v2" + ("_quick" if quick else "")
    run = new_run(run_name, {"variant": name, **cfg, "quick": quick, "seeds": list(seeds), "save_preds": save_preds})
    if cfg["rule"]:
        pack = load_npz("general")
        test = _records(pack, "test_unseen")
        for r in test:
            r["split"] = "test_unseen"
        m25 = evaluate_rule(test, drop=0.25)
        m20 = evaluate_rule(test, drop=0.20)
        metrics = {
            "variant": "B1",
            "b1_drop_25": m25,
            "b1_drop_20": m20,
            "risk_auc": m25["risk_auc"],
            "lead_time": m25["lead_time"],
            "pct_warned_1plus": m25["pct_warned_1plus"],
            "false_alarms": m25["false_alarms"],
            "alert_rate_25": m25["alert_rate"],
            "alert_rate_20": m20["alert_rate"],
            "spearman_diagnostics": spearman_diagnostics(test),
            "run_dir": str(run),
        }
        if save_preds:
            all_recs = _records_all_splits(pack, hr_on=True)
            scores = [b1_speed_loss(r["speed"]) for r in all_recs]
            rows = _rep_rows_from_records(all_recs, scores, model="B1", seed=42)
            save_predictions_parquet(run, rows)
            metrics["predictions"] = str(run / "predictions.parquet")
        save_metrics(run, metrics)
        return metrics

    pack = load_npz(cfg["norm"])
    train = _apply_hr(_records(pack, "train"), cfg["hr"])
    val = _apply_hr(_records(pack, "val"), cfg["hr"])
    test = _apply_hr(_records(pack, "test_unseen"), cfg["hr"])
    for r in train:
        r["split"] = "train"
    for r in val:
        r["split"] = "val"
    for r in test:
        r["split"] = "test_unseen"

    seed_metrics = []
    best_model = None
    chosen_thresh = 0.7
    pred_rows = []
    use_seeds = seeds if not quick else (42,)
    for seed in use_seeds:
        model = train_model(train, val, epochs=epochs, quick=quick, seed=seed)
        _, val_risks = _predict(model, val)
        thresh = pick_threshold_on_val(val_risks, val, mode=thresh_mode)
        m_val_tuned = evaluate_model(model, test, thresh=thresh)
        m_07 = evaluate_model(model, test, thresh=0.7)
        seed_metrics.append({
            "seed": seed,
            "thresh_val": thresh,
            "val_tuned": m_val_tuned,
            "thresh_0.7": m_07,
        })
        best_model = model
        chosen_thresh = thresh
        if save_preds:
            all_recs = _records_all_splits(pack, cfg["hr"])
            _, risks = _predict(model, all_recs)
            pred_rows.extend(_rep_rows_from_records(all_recs, risks, model=name, seed=seed))

    # aggregate val-tuned
    keys = ["risk_auc", "lead_time", "pct_warned_1plus", "false_alarms", "spearman_set_idx", "spearman_speed_loss"]
    agg = {}
    for k in keys:
        mean, std = _mean_std([s["val_tuned"][k] for s in seed_metrics])
        agg[k] = mean
        agg[f"{k}_std"] = std
    agg_07 = {}
    for k in keys:
        mean, std = _mean_std([s["thresh_0.7"][k] for s in seed_metrics])
        agg_07[k] = mean
        agg_07[f"{k}_std"] = std

    control = evaluate_exercise_control(train, test)
    metrics = {
        "variant": name,
        "thresh_mode": thresh_mode,
        "thresh_val_mean": float(np.mean([s["thresh_val"] for s in seed_metrics])),
        "val_tuned": agg,
        "thresh_0.7": agg_07,
        "seeds": seed_metrics,
        "exercise_only_auc": control.get("risk_auc"),
        "spearman_diagnostics": spearman_diagnostics(test),
        "risk_auc": agg["risk_auc"],
        "lead_time": agg["lead_time"],
        "pct_warned_1plus": agg["pct_warned_1plus"],
        "false_alarms": agg["false_alarms"],
        "spearman_set_idx": agg["spearman_set_idx"],
        "spearman_speed_loss": agg["spearman_speed_loss"],
        "run_dir": str(run),
    }
    if name == "B4":
        w05 = [r for r in test if r["session"] == "w05"]
        if w05 and best_model is not None:
            metrics["w05_no_hr"] = evaluate_model(best_model, w05, thresh=chosen_thresh)
    if best_model is not None:
        out = models_dir()
        out.mkdir(parents=True, exist_ok=True)
        ckpt_name = f"m3_{name.lower()}" + ("_quick" if quick else "") + ".pt"
        torch.save({
            "variant": name, "state_dict": best_model.state_dict(),
            "in_dim": IN_DIM, "thresh": chosen_thresh,
        }, out / ckpt_name)
    if save_preds and pred_rows:
        save_predictions_parquet(run, pred_rows)
        metrics["predictions"] = str(run / "predictions.parquet")
    save_metrics(run, metrics)
    return metrics


def _feature_table_from_pack(pack):
    """Per-rep table with speed / time_since_start for protocol controls."""
    rows = []
    for split in ("train", "val", "test_seen", "test_unseen"):
        for r in _records(pack, split):
            tss = r["X"][:, FEATURE_COLS.index("time_since_start")]
            n = int(r["n"])
            for t in range(n):
                rows.append({
                    "session": r["session"],
                    "exercise": r["exercise"],
                    "set_id": int(r["set_id"]),
                    "rep_idx": int(t),
                    "n_reps": n,
                    "breakdown_i": int(r["breakdown_i"]) if r["breakdown_i"] is not None else -1,
                    "split": split,
                    "speed": float(r["speed"][t]),
                    "time_since_start": float(tss[t]),
                    "score": np.nan,
                    "model": "raw",
                    "seed": 42,
                    "fold": -1,
                })
    return pd.DataFrame(rows)


def _fmt_ci(ci):
    if ci.get("estimate") is None:
        return "n/a"
    low = ci.get("ci_low")
    high = ci.get("ci_high")
    if low is None or high is None:
        return f"{ci['estimate']:.3f}"
    return f"{ci['estimate']:.3f} [{low:.3f}, {high:.3f}]"


def rescore_v1_protocol(quick=False, n_boot=1000, seeds=SEEDS):
    """Retrain B1–B5 with --save-preds semantics and score under the frozen protocol."""
    from awc.config import REPORTS

    run = new_run(
        "m3_v1_protocol_rescore" + ("_quick" if quick else ""),
        {"quick": quick, "n_boot": n_boot, "seeds": list(seeds if not quick else (42,))},
    )
    tracker = RunTracker(run, total_units=6, unit_name="variant", tag="m3v1")
    old_auc = {
        "B1": 0.751, "B2": 0.729, "B3": 0.689, "B4": 0.641, "B5": 0.760,
        "C-ex-leaky": 0.773,
    }
    try:
        with tracker:
            tracker.set_phase("train")
            frames = []
            train_metrics = {}
            use_seeds = (42,) if quick else seeds
            for name in ("B1", "B2", "B3", "B4", "B5"):
                m = run_variant(
                    name, quick=quick, epochs=(1 if quick else 30),
                    seeds=use_seeds, save_preds=True,
                )
                train_metrics[name] = m
                pred_path = Path(m["run_dir"]) / "predictions.parquet"
                if pred_path.is_file():
                    frames.append(pd.read_parquet(pred_path))
                tracker.unit_done(name, risk_auc=m.get("risk_auc"))

            tracker.set_phase("controls")
            pack = load_npz("general")
            feat = _feature_table_from_pack(pack)
            controls = fit_protocol_controls(feat, h=2)
            controls.to_parquet(run / "controls_predictions.parquet", index=False)
            frames.append(controls)
            tracker.unit_done("controls")

            tracker.set_phase("evaluate")
            all_preds = pd.concat(frames, ignore_index=True)
            all_preds.to_parquet(run / "predictions.parquet", index=False)

            rows = []
            model_names = sorted(all_preds["model"].unique().tolist())
            for i, model in enumerate(model_names, start=1):
                g = all_preds[all_preds["model"] == model]
                test = g[g["split"] == "test_unseen"].copy()
                if model in ("B2", "B3", "B4", "B5") and "seed" in test.columns:
                    # mean score across seeds for a single protocol table
                    keys = ["session", "exercise", "set_id", "rep_idx", "n_reps", "breakdown_i", "split"]
                    test = (
                        test.groupby(keys, as_index=False)
                        .agg(score=("score", "mean"), seed=("seed", "first"), fold=("fold", "first"))
                    )
                    test["model"] = model
                macro = macro_within_exercise_auc(test, h=2)
                pooled_ew = macro["pooled_auc"]
                v1 = pooled_v1_auc(test)
                tracker.log(phase="evaluate", model=model, macro_ew2=macro["macro_auc"])
                ci = bootstrap_macro_ew_auc(
                    test, h=2, n=(50 if quick else n_boot), seed=0,
                )
                rows.append({
                    "model": model,
                    "old_v1_pooled_auc": old_auc.get(model),
                    "new_v1_pooled_auc": v1,
                    "macro_ew2_auc": macro["macro_auc"],
                    "macro_ew2_ci": ci,
                    "pooled_ew2_auc": pooled_ew,
                    "per_exercise": macro["per_exercise"],
                    "n_exercises": macro["n_exercises"],
                })
                print(
                    f"[m3v1] eval {i}/{len(model_names)} {model} "
                    f"macro_ew2={macro['macro_auc']} {_fmt_ci(ci)}",
                    flush=True,
                )

            save_metrics(run, {"variants": train_metrics, "protocol": rows, "old_v1_pooled_auc": old_auc})
            report = _write_rescore_report(rows, run, quick=quick)
            tracker.finish(ok=True)
            return {"run_dir": str(run), "report": str(report), "rows": rows}
    except Exception:
        raise


def _write_rescore_report(rows, run_dir, quick=False):
    from awc.config import REPORTS

    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / "m3_v2_protocol_rescore.md"
    lines = [
        "# Model 3 v1 re-scored under the v2 early-warning protocol",
        "",
        f"Frozen definitions: `docs/PLAN.md` § Model 3 v2 evaluation protocol (2026-11-22).",
        f"Run folder: `{run_dir}`" + (" · **quick** (not the headline table)" if quick else "") + ".",
        "",
        "Headline metric is **macro within-exercise EW-2 AUC** on `test_unseen`.",
        "The old pooled risk AUC mixes post-breakdown positives and between-exercise differences;",
        "the v1 exercise-only control also used `rep_idx/(n−1)` (future set length).",
        "",
        "| Model | Old pooled risk AUC | Re-scored pooled v1-risk AUC | Macro EW-2 AUC [95% CI] | Pooled EW-2 AUC |",
        "|---|---:|---:|---:|---:|",
    ]
    order = ["B1", "B1-trend", "B2", "B3", "B4", "B5", "C-pos", "C-ex", "C-ex-leaky"]
    by_name = {r["model"]: r for r in rows}
    for name in order:
        r = by_name.get(name)
        if r is None:
            continue
        old = "—" if r["old_v1_pooled_auc"] is None else f"{r['old_v1_pooled_auc']:.3f}"
        v1 = "—" if r["new_v1_pooled_auc"] is None else f"{r['new_v1_pooled_auc']:.3f}"
        macro = _fmt_ci(r["macro_ew2_ci"]) if r.get("macro_ew2_ci") else "—"
        pooled = "—" if r["pooled_ew2_auc"] is None else f"{r['pooled_ew2_auc']:.3f}"
        lines.append(f"| {name} | {old} | {v1} | {macro} | {pooled} |")
    lines.extend([
        "",
        "## Notes",
        "",
        "- `C-ex-leaky` = v1 exercise one-hot + `rep_idx/(n−1)` trained on the v1 risk label (diagnostic).",
        "- `C-ex` / `C-pos` / `B1-trend` are the frozen causal controls (trained on EW-2, train split only).",
        "- B2–B5 scores are the mean over seeds when several seeds were trained.",
        "",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=list(VARIANTS), default="B4")
    p.add_argument("--all", action="store_true")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--thresh-mode", choices=["youden", "fa1"], default="youden")
    p.add_argument("--save-preds", action="store_true", help="write predictions.parquet in the run folder")
    p.add_argument("--rescore-protocol", action="store_true", help="retrain B1–B5 + controls and score under EW-2")
    args = p.parse_args(argv)
    if args.rebuild or not (M3_DIR / "sets_general.npz").is_file():
        print(build_all(use_form=False), flush=True)
    if args.rescore_protocol:
        out = rescore_v1_protocol(quick=args.quick)
        print(json.dumps({"run_dir": out["run_dir"], "report": out["report"]}, indent=2), flush=True)
        return
    names = list(VARIANTS) if args.all else [args.variant]
    results = [
        run_variant(
            n, quick=args.quick, epochs=args.epochs, thresh_mode=args.thresh_mode,
            save_preds=args.save_preds,
        )
        for n in names
    ]
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
