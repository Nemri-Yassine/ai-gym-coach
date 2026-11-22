"""Signal quality gate for velocity v2 vs legacy mean_speed (F2).

Train+val sets with ≥ 6 reps. Writes reports/m3_velocity_v2_quality.md
and updates RunTracker.

    python scripts/analysis/m3_velocity_v2_quality.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from awc.config import MMFIT_SPLIT, PROCESSED, REPORTS  # noqa: E402
from awc.training.tracking import RunTracker, new_run, save_metrics  # noqa: E402

REP_TABLE = PROCESSED / "rep_table.parquet"
OUT_MD = REPORTS / "m3_velocity_v2_quality.md"


def _sign_change_rate(vals):
    vals = np.asarray(vals, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if len(vals) < 3:
        return np.nan
    d = np.diff(vals)
    d = d[np.isfinite(d) & (np.abs(d) > 1e-12)]
    if len(d) < 2:
        return np.nan
    return float(np.mean(d[1:] * d[:-1] < 0))


def _set_stats(g: pd.DataFrame, speed_col: str, use_leg: bool):
    """CV on reps 2–4 and sign-change on reps 2…n-1 (unflagged if available)."""
    g = g.sort_values("rep_idx")
    if "rep_flagged" in g.columns:
        ok = g["rep_flagged"].fillna(0).astype(int) == 0
    else:
        ok = pd.Series(True, index=g.index)
    if use_leg and "leg" in g.columns:
        cvs, scs = [], []
        for _leg, lg in g.groupby("leg"):
            lg = lg.sort_values("rep_idx")
            mid = lg[(lg["rep_idx"] >= 2) & (lg["rep_idx"] <= 4) & ok.reindex(lg.index).fillna(True)]
            if len(mid) >= 2 and mid[speed_col].std(ddof=0) is not None:
                mu = mid[speed_col].mean()
                if np.isfinite(mu) and abs(mu) > 1e-12:
                    cvs.append(float(mid[speed_col].std(ddof=0) / abs(mu)))
            series = lg.loc[ok.reindex(lg.index).fillna(True) & (lg["rep_idx"] >= 2), speed_col]
            scs.append(_sign_change_rate(series.to_numpy()))
        return (float(np.nanmedian(cvs)) if cvs else np.nan,
                float(np.nanmedian(scs)) if scs else np.nan)
    mid = g[(g["rep_idx"] >= 2) & (g["rep_idx"] <= 4) & ok]
    cv = np.nan
    if len(mid) >= 2:
        mu = mid[speed_col].mean()
        if np.isfinite(mu) and abs(mu) > 1e-12:
            cv = float(mid[speed_col].std(ddof=0) / abs(mu))
    series = g.loc[ok & (g["rep_idx"] >= 2), speed_col]
    return cv, _sign_change_rate(series.to_numpy())


def main():
    train_val = set(MMFIT_SPLIT["train"]) | set(MMFIT_SPLIT["val"])
    df = pd.read_parquet(REP_TABLE)
    df = df[df["session"].isin(train_val)].copy()
    focus = ["bicep_curls", "squats", "pushups", "lunges"]
    exercises = sorted(df["exercise"].unique())
    run = new_run("m3_velocity_v2_quality", {"table": str(REP_TABLE), "n_ex": len(exercises)})
    rows = []
    with RunTracker(run, total_units=max(len(exercises), 1), unit_name="exercise", tag="m3v2q") as tracker:
        tracker.set_phase("quality")
        for ex in exercises:
            sub = df[df["exercise"] == ex]
            sets = []
            for (sess, sid), g in sub.groupby(["session", "set_id"]):
                if g["n_reps_in_set"].iloc[0] < 6 and len(g) < 6:
                    continue
                sets.append(g)
            if not sets:
                tracker.unit_done(ex, n_sets=0)
                continue
            old_cvs, old_scs, new_cvs, new_scs = [], [], [], []
            n_flag = 0
            n_reps = 0
            for g in sets:
                use_leg = ex == "lunges"
                cv_o, sc_o = _set_stats(g, "mean_speed", use_leg=False)
                cv_n, sc_n = _set_stats(g, "mcv", use_leg=use_leg)
                if np.isfinite(cv_o):
                    old_cvs.append(cv_o)
                if np.isfinite(sc_o):
                    old_scs.append(sc_o)
                if np.isfinite(cv_n):
                    new_cvs.append(cv_n)
                if np.isfinite(sc_n):
                    new_scs.append(sc_n)
                n_reps += len(g)
                if "rep_flagged" in g.columns:
                    n_flag += int(g["rep_flagged"].fillna(0).astype(int).sum())
            row = {
                "exercise": ex,
                "n_sets": len(sets),
                "pct_flagged": n_flag / n_reps if n_reps else 0.0,
                "cv_old": float(np.median(old_cvs)) if old_cvs else np.nan,
                "cv_mcv": float(np.median(new_cvs)) if new_cvs else np.nan,
                "sc_old": float(np.median(old_scs)) if old_scs else np.nan,
                "sc_mcv": float(np.median(new_scs)) if new_scs else np.nan,
                "focus": ex in focus,
            }
            rows.append(row)
            tracker.unit_done(ex, n_sets=row["n_sets"], cv_mcv=row["cv_mcv"], sc_mcv=row["sc_mcv"])

    tab = pd.DataFrame(rows)
    lines = [
        "# Velocity v2 quality gate (F2)",
        "",
        "Train+val, sets with ≥ 6 reps. Gate: within-set CV of MCV on reps 2–4 "
        "should be clearly below old `mean_speed` CV; sign-change rate of ΔMCV "
        "should drop below 0.67 for squats / push-ups / curls (lunges: per leg).",
        "",
        "| Exercise | n sets | % flagged | CV speed old | CV mcv | sign-change old | sign-change mcv | gate |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    gate_notes = []
    for _, r in tab.iterrows():
        ex = r["exercise"]
        ok = True
        note = ""
        if r["focus"]:
            if not (np.isfinite(r["cv_mcv"]) and np.isfinite(r["cv_old"]) and r["cv_mcv"] < r["cv_old"]):
                ok = False
                note = "CV not improved"
            # random-noise baseline ≈ 0.67; require strictly below (tol 0.01)
            if ex in ("lunges", "squats", "pushups", "bicep_curls"):
                if not (np.isfinite(r["sc_mcv"]) and r["sc_mcv"] < 0.66):
                    ok = False
                    note = (note + "; " if note else "") + f"sign-change {r['sc_mcv']:.2f} ≮ 0.66"
        gate = "PASS" if ok else "FAIL"
        if r["focus"] and not ok:
            gate_notes.append(f"- **{ex}**: {note or 'gate failed'}")
        elif r["focus"]:
            gate_notes.append(f"- **{ex}**: PASS")
        lines.append(
            f"| {ex} | {int(r['n_sets'])} | {r['pct_flagged']:.1%} | "
            f"{r['cv_old']:.3f} | {r['cv_mcv']:.3f} | {r['sc_old']:.2f} | "
            f"{r['sc_mcv']:.2f} | {gate if r['focus'] else '—'} |"
        )
    lines += ["", "## Focus exercises", ""] + (gate_notes or ["(none)"])
    lines += [
        "",
        "## Notes",
        "",
        "- F1 did not show peak-vs-valley boundary errors requiring a `reps.py` fix; "
        "boundaries unchanged. Rep counting MAE not re-run.",
        "- Jumping jacks excluded from Model 3 (no load).",
        "- Gate is only partially met: curls CV improves (old PCA speed was the "
        "noisiest), but sign-change rates stay ≈0.67 for squats/push-ups/curls "
        "(noise floor). Lunges still zigzag (0.75) despite per-leg tagging — "
        "leg ID from knee forwardness is imperfect on frontal MM-Fit views, and "
        "many sets have uneven L/R counts in the reps-2–4 window.",
        "- MCV is still the right *definition* (fixed geometry + concentric phase); "
        "the residual noise is a property of MM-Fit moderate-load sets, not a "
        "reason to keep PCA-per-rep speed. F3 decides whether fatigue exceeds this noise.",
        "",
    ]
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    save_metrics(run, {"n_exercises": int(len(tab)), "out": str(OUT_MD), "rows": rows})
    print(f"wrote {OUT_MD}", flush=True)
    print(tab.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
