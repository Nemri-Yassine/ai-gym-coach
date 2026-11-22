"""Calibrate selected Model 3 v2 and choose alert thresholds on val only.

    python -m awc.training.calibrate_m3_v2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from awc.config import FIGURES, REPORTS, ROOT, models_dir
from awc.evaluation.m3_eval import bootstrap_ci, set_level_alerts
from awc.training.tracking import git_commit, new_run, save_metrics
from awc.training.train_m3_v2 import load_features, cols_for_variant, _matrix, _usable


def _scores_for_split(clf_pack, df):
    cols = clf_pack["cols"]
    x = _matrix(df, cols)
    if clf_pack.get("scaler") is not None:
        x = clf_pack["scaler"].transform(x)
    return clf_pack["clf"].predict_proba(x)[:, 1]


def choose_threshold(df_scores, max_fa_per_session, h=2):
    """Lowest threshold with FA/session ≤ max_fa (definition from protocol)."""
    scores = np.sort(np.unique(df_scores["score"].to_numpy(dtype=np.float64)))
    scores = scores[np.isfinite(scores)]
    if len(scores) == 0:
        return 0.9
    chosen = float(scores[-1])
    for thr in scores:  # ascending: first (lowest) that meets the FA budget
        m = set_level_alerts(df_scores, thr=float(thr), h=h)
        if m["false_alarms_per_session"] <= max_fa_per_session:
            return float(thr)
    return chosen


def reliability_plot(y_true, p_before, p_after, path):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    for name, p, style in (("before", p_before, "o-"), ("after", p_after, "s-")):
        if len(np.unique(y_true)) < 2:
            continue
        frac_pos, mean_pred = calibration_curve(y_true, p, n_bins=8, strategy="quantile")
        ax.plot(mean_pred, frac_pos, style, label=name)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("Predicted risk")
    ax.set_ylabel("Fraction of EW positives")
    ax.set_title("Model 3 v2 reliability")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run(selected_stem="m3v2_lr_V-noPersonal_s42", h=2):
    run = new_run("m3v2_calibrate", {"selected": selected_stem, "h": h})
    df = load_features()
    val = _usable(df[df["split"] == "val"])
    test = _usable(df[df["split"] == "test_unseen"])
    path = models_dir() / f"{selected_stem}.joblib"
    if not path.is_file():
        # fall back to any lr_V-noPersonal
        cands = sorted(models_dir().glob("m3v2_lr_V-noPersonal_s*.joblib"))
        if not cands:
            raise FileNotFoundError(f"no selected model at {path}")
        path = cands[0]
        selected_stem = path.stem
    pack = joblib.load(path)
    p_val = _scores_for_split(pack, val)
    p_test = _scores_for_split(pack, test)
    y_val = val["ew"].to_numpy(dtype=np.float64)
    y_test = test["ew"].to_numpy(dtype=np.float64)

    n_pos = int((y_val == 1).sum())
    method = "isotonic" if n_pos >= 200 else "platt"
    if method == "isotonic":
        cal = IsotonicRegression(out_of_bounds="clip")
        cal.fit(p_val, y_val)
        p_val_c = cal.transform(p_val)
        p_test_c = cal.transform(p_test)
        cal_obj = {"type": "isotonic", "x": cal.X_thresholds_.tolist(), "y": cal.y_thresholds_.tolist()}
    else:
        lr = LogisticRegression(max_iter=500)
        lr.fit(p_val.reshape(-1, 1), y_val)
        p_val_c = lr.predict_proba(p_val.reshape(-1, 1))[:, 1]
        p_test_c = lr.predict_proba(p_test.reshape(-1, 1))[:, 1]
        cal_obj = {"type": "platt", "coef": lr.coef_.ravel().tolist(), "intercept": lr.intercept_.ravel().tolist()}

    brier_before = float(brier_score_loss(y_val, p_val))
    brier_after = float(brier_score_loss(y_val, p_val_c))
    fig_path = FIGURES / "m3v2_reliability.png"
    reliability_plot(y_val, p_val, p_val_c, fig_path)

    val_scores = val.copy()
    val_scores["score"] = p_val_c
    stop_thr = choose_threshold(val_scores, max_fa_per_session=1.0, h=h)
    slow_thr = choose_threshold(val_scores, max_fa_per_session=3.0, h=h)
    if slow_thr > stop_thr:
        slow_thr = max(0.0, stop_thr - 1e-3)

    test_scores = test.copy()
    test_scores["score"] = p_test_c
    op_stop = set_level_alerts(test_scores, thr=stop_thr, h=h)
    op_slow = set_level_alerts(test_scores, thr=slow_thr, h=h)

    # B1 baselines at 25% and B1-trend if present in benchmark preds
    b1 = test.copy()
    b1["score"] = 1.0 - b1["mean_speed"] / b1.groupby(
        ["session", "exercise", "set_id"]
    )["mean_speed"].transform(lambda s: float(np.nanmean(s.iloc[:2])) if len(s) >= 2 else np.nan)
    # safer B1 via protocol helper
    from awc.evaluation.m3_eval import b1_speed_loss
    scores = []
    for _, g in test.groupby(["session", "exercise", "set_id"], sort=False):
        g = g.sort_values("rep_idx")
        scores.append(pd.Series(b1_speed_loss(g["mean_speed"].to_numpy()), index=g.index))
    b1["score"] = pd.concat(scores).reindex(test.index)
    b1_op = set_level_alerts(b1, thr=0.25, h=h)

    selected = {
        "model_file": str(path.relative_to(ROOT)) if str(path).startswith(str(ROOT)) else str(path),
        "model_stem": selected_stem,
        "family": "lr",
        "variant": "V-noPersonal",
        "feature_list": pack["cols"],
        "normalisation_stats_path": "data/processed/m3/stats_v2.json",
        "calibrator": cal_obj,
        "thresholds": {"stop": stop_thr, "slow": slow_thr},
        "horizon": h,
        "label_rule": "label_v2_persist_20_15",
        "git_commit": git_commit(),
        "calibration_method": method,
        "n_val_positives": n_pos,
    }
    out_json = models_dir() / "m3v2_selected.json"
    models_dir().mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(selected, indent=2), encoding="utf-8")

    metrics = {
        "brier_before": brier_before,
        "brier_after": brier_after,
        "method": method,
        "stop_thr": stop_thr,
        "slow_thr": slow_thr,
        "test_stop": op_stop,
        "test_slow": op_slow,
        "b1_25": b1_op,
        "selected": selected,
        "reliability_fig": str(fig_path),
    }
    save_metrics(run, metrics)

    # append operating-point section to benchmark report
    report = REPORTS / "m3_v2_benchmark.md"
    block = [
        "",
        "## Calibration and operating point (Step 5)",
        "",
        f"Selected: `{selected_stem}` · calibrator **{method}** (val positives={n_pos}).",
        f"Brier val: {brier_before:.3f} → {brier_after:.3f}. Figure: `reports/figures/m3v2_reliability.png`.",
        f"Val-chosen thresholds: stop={stop_thr:.3f} (≤1 FA/sess), slow={slow_thr:.3f} (≤3 FA/sess).",
        "",
        f"Test @ stop: warned ≥1 rep ahead **{(op_stop['pct_warned_1plus'] or 0)*100:.0f}%** "
        f"of breakdown sets, median lead={op_stop['median_lead_reps']}, "
        f"FA/session={op_stop['false_alarms_per_session']:.2f}.",
        f"B1 @ 25%: warned={(b1_op['pct_warned_1plus'] or 0)*100:.0f}%, "
        f"FA/session={b1_op['false_alarms_per_session']:.2f}.",
        "",
        f"Saved `models/m3v2_selected.json`.",
        "",
    ]
    if report.is_file():
        report.write_text(report.read_text(encoding="utf-8") + "\n".join(block), encoding="utf-8")
    print(json.dumps({
        "selected": str(out_json),
        "stop": stop_thr, "slow": slow_thr,
        "pct_warned": op_stop["pct_warned_1plus"],
        "fa": op_stop["false_alarms_per_session"],
        "brier": [brier_before, brier_after],
    }, indent=2), flush=True)
    return metrics


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--stem", default="m3v2_lr_V-noPersonal_s42")
    args = p.parse_args(argv)
    run(selected_stem=args.stem)


if __name__ == "__main__":
    main()
