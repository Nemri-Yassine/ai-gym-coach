"""Early-warning protocol metrics (Model 3 v2, frozen 2026-11-22)."""
import numpy as np
import pandas as pd

from awc.evaluation.m3_eval import (
    bootstrap_ci,
    ew_targets,
    macro_within_exercise_auc,
    set_level_alerts,
)


def _set_rows(session, exercise, set_id, n, breakdown_i, scores, split="test_unseen"):
    return pd.DataFrame({
        "session": [session] * n,
        "exercise": [exercise] * n,
        "set_id": [set_id] * n,
        "rep_idx": list(range(n)),
        "n_reps": [n] * n,
        "breakdown_i": [breakdown_i] * n,
        "score": scores,
        "split": [split] * n,
        "model": ["toy"] * n,
        "seed": [42] * n,
        "fold": [-1] * n,
    })


def test_ew_targets_hand_made():
    # b=5, h=2 → reps 3,4 positive; 2 negative; 0,1 and 5+ excluded
    y = ew_targets(n=8, b=5, h=2)
    assert np.isnan(y[0]) and np.isnan(y[1])
    assert y[2] == 0.0
    assert y[3] == 1.0 and y[4] == 1.0
    assert np.isnan(y[5]) and np.isnan(y[6]) and np.isnan(y[7])
    y_none = ew_targets(n=6, b=None, h=2)
    assert np.isnan(y_none[0]) and np.isnan(y_none[1])
    assert list(y_none[2:]) == [0.0, 0.0, 0.0, 0.0]


def test_macro_auc_perfect_and_constant():
    perfect = pd.concat([
        _set_rows("wA", "squats", 0, 8, 5, [0, 0, 0.1, 0.9, 0.95, 0.5, 0.5, 0.5]),
        _set_rows("wA", "squats", 1, 8, 5, [0, 0, 0.05, 0.8, 0.9, 0.4, 0.4, 0.4]),
        _set_rows("wA", "lunges", 0, 8, 5, [0, 0, 0.1, 0.85, 0.9, 0.3, 0.3, 0.3]),
        _set_rows("wA", "lunges", 1, 8, 5, [0, 0, 0.0, 0.7, 0.95, 0.2, 0.2, 0.2]),
        _set_rows("wA", "squats", 2, 6, -1, [0, 0, 0.05, 0.1, 0.1, 0.1]),
        _set_rows("wA", "lunges", 2, 6, -1, [0, 0, 0.02, 0.05, 0.08, 0.1]),
        _set_rows("wB", "squats", 0, 8, 5, [0, 0, 0.1, 0.9, 0.92, 0.5, 0.5, 0.5]),
        _set_rows("wB", "lunges", 0, 8, 5, [0, 0, 0.1, 0.88, 0.91, 0.4, 0.4, 0.4]),
        _set_rows("wB", "squats", 1, 6, -1, [0, 0, 0.0, 0.05, 0.05, 0.05]),
        _set_rows("wB", "lunges", 1, 6, -1, [0, 0, 0.0, 0.02, 0.03, 0.04]),
    ], ignore_index=True)
    m = macro_within_exercise_auc(perfect, h=2, min_count=5)
    assert m["macro_auc"] == 1.0
    assert m["n_exercises"] == 2

    constant = perfect.copy()
    constant["score"] = 0.42
    m0 = macro_within_exercise_auc(constant, h=2, min_count=5)
    assert m0["macro_auc"] == 0.5


def test_skips_exercise_with_too_few_positives():
    # only one exercise has enough positives
    df = pd.concat([
        _set_rows("wA", "squats", i, 8, 5, [0, 0, 0.1, 0.9, 0.9, 0.5, 0.5, 0.5], split="val")
        for i in range(6)
    ] + [
        _set_rows("wA", "jumping_jacks", 0, 8, 5, [0, 0, 0.1, 0.9, 0.9, 0.5, 0.5, 0.5], split="val"),
        _set_rows("wA", "jumping_jacks", 1, 6, -1, [0, 0, 0.0, 0.0, 0.0, 0.0], split="val"),
    ], ignore_index=True)
    m = macro_within_exercise_auc(df, h=2, min_count=5)
    assert "squats" in m["per_exercise"]
    assert "jumping_jacks" not in m["per_exercise"]


def test_bootstrap_ci_contains_point():
    df = pd.concat([
        _set_rows("wA", "squats", i, 8, 5, [0, 0, 0.2, 0.8, 0.9, 0.5, 0.5, 0.5])
        for i in range(8)
    ] + [
        _set_rows("wA", "squats", 100 + i, 6, -1, [0, 0, 0.05, 0.1, 0.1, 0.1])
        for i in range(8)
    ], ignore_index=True)

    def metric(sample):
        return macro_within_exercise_auc(sample, h=2, min_count=5)["macro_auc"]

    ci = bootstrap_ci(df, metric, n=200, seed=0)
    assert ci["estimate"] is not None
    assert ci["ci_low"] <= ci["estimate"] <= ci["ci_high"]


def test_set_level_alerts_false_alarm_definition():
    # breakdown at 5; early alert at t=2 (< b-h=3) is a false alarm; alert at 3 is a valid warn
    early = _set_rows("wA", "squats", 0, 7, 5, [0, 0, 0.9, 0.9, 0.9, 0.9, 0.9])
    ok = _set_rows("wA", "squats", 1, 7, 5, [0, 0, 0.1, 0.9, 0.9, 0.9, 0.9])
    clean = _set_rows("wA", "squats", 2, 6, -1, [0, 0, 0.1, 0.1, 0.1, 0.1])
    df = pd.concat([early, ok, clean], ignore_index=True)
    m = set_level_alerts(df, thr=0.5, h=2)
    assert m["n_breakdown_sets"] == 2
    assert m["n_warned"] == 2
    assert m["n_false_alarm_sets"] == 1  # the early set only
