"""Causal Model 3 v2 features."""
import numpy as np
import pandas as pd

from awc.features.fatigue_features_v2 import build_features_v2


def _fake_set(session="w01", exercise="squats", set_id=0, set_idx=1, n=6, hr=True):
    rows = []
    for t in range(n):
        rows.append({
            "session": session,
            "exercise": exercise,
            "set_id": set_id,
            "set_idx_in_exercise": set_idx,
            "rep_idx": t,
            "duration_s": 1.0 + 0.05 * t,
            "rom": 2.0 - 0.02 * t,
            "mean_speed": 2.0 - 0.1 * t,
            "hr_end": 100.0 + t if hr else np.nan,
            "hr_mask": 1 if hr else 0,
            "rest_before_set_s": 0.0 if set_idx == 1 else 90.0,
            "hr_session_min": 95.0 if hr else np.nan,
            "hr_recovery_prev": 0.0 if set_idx == 1 else 0.05,
            "minutes_since_session_start": 0.0 if set_idx == 1 else 3.0,
        })
    return pd.DataFrame(rows)


def test_features_causal_future_rep_ignored():
    base = _fake_set(n=6)
    session = base.copy()
    feat_a = build_features_v2(base, session)
    tweaked = base.copy()
    tweaked.loc[5, "mean_speed"] = 0.1
    tweaked.loc[5, "duration_s"] = 9.0
    tweaked.loc[5, "rom"] = 0.1
    tweaked.loc[5, "hr_end"] = 200.0
    feat_b = build_features_v2(tweaked, tweaked)
    # Changing rep t+1 must not change any feature at rep t (t = 0..4).
    compare_cols = [
        c for c in feat_a.columns
        if c not in ("vl_next_2",)  # forecast target may use future by design
    ]
    for t in range(5):
        for c in compare_cols:
            va, vb = feat_a.loc[t, c], feat_b.loc[t, c]
            if isinstance(va, float) or isinstance(vb, float):
                if np.isnan(va) and np.isnan(vb):
                    continue
                assert va == vb or (np.isfinite(va) and np.isfinite(vb) and abs(va - vb) < 1e-9), (
                    f"rep {t} col {c}: {va} vs {vb}"
                )
            else:
                assert va == vb, f"rep {t} col {c}: {va} vs {vb}"


def test_hr_mask_zeros_hr_features():
    g = _fake_set(hr=False)
    feat = build_features_v2(g, g)
    assert (feat["hr_mask"] == 0).all()
    for c in ("hr_delta_set", "hr_slope_10s", "hr_above_session_min", "hr_recovery_prev"):
        assert (feat[c] == 0).all()


def test_first_set_has_prev_set_zero_and_rest_nonneg():
    set1 = _fake_set(set_id=0, set_idx=1)
    set2 = _fake_set(set_id=1, set_idx=2)
    set2["rest_before_set_s"] = 90.0
    session = pd.concat([set1, set2], ignore_index=True)
    f1 = build_features_v2(set1, session)
    f2 = build_features_v2(set2, session)
    assert (f1["has_prev_set"] == 0).all()
    assert (f2["has_prev_set"] == 1).all()
    assert (f1["rest_before_set_s"] >= 0).all()
    assert (f2["rest_before_set_s"] >= 0).all()
