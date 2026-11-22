"""Across-set fatigue summary: set 1 is the reference and must not be counted."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "m3_fatigue_presence", ROOT / "scripts" / "analysis" / "m3_fatigue_presence.py"
)
fp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fp)


def _rep_rows(session, set_id, set_idx, mcv, hr):
    return [
        {"session": session, "exercise": "squats", "set_id": set_id,
         "set_idx_in_exercise": set_idx, "rep_idx": i, "mcv": mcv,
         "rep_flagged": 0, "hr_mean": hr}
        for i in range(5)
    ]


def test_set1_excluded_and_ratio_correct():
    rows = []
    for s in ("w01", "w02", "w03"):
        rows += _rep_rows(s, 1, 1, 1.0, 100.0)
        rows += _rep_rows(s, 2, 2, 0.9, 110.0)
        rows += _rep_rows(s, 3, 3, 0.8, 115.0)
    across = fp.across_set_fatigue(pd.DataFrame(rows))
    assert (across["set_k"] >= 2).all()
    assert len(across) == 6
    summ = fp.summarize_across(across, n_boot=50)
    assert len(summ) == 1
    s = summ[0]
    assert np.isclose(s["median_ratio"], 0.85)
    assert s["frac_slower_5pct"] == 1.0
    assert np.isclose(s["median_dhr_start"], 12.5)
    assert s["ci_low"] <= s["median_ratio"] <= s["ci_high"]
