"""F3: is there measurable fatigue in MM-Fit under velocity v2?

Decision uses train+val only (rule frozen in docs/PLAN.md). Test is reported
once at the end for information.

    python scripts/analysis/m3_fatigue_presence.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from awc.config import MMFIT_SPLIT, PROCESSED, REPORTS  # noqa: E402
from awc.training.tracking import RunTracker, new_run, save_metrics  # noqa: E402

REP_TABLE = PROCESSED / "rep_table.parquet"
OUT_MD = REPORTS / "m3_fatigue_presence.md"
FIG_DIR = REPORTS / "figures" / "m3_fatigue"
OUT_JSON = PROCESSED / "m3" / "fatigue_presence_f3.json"


def _sign_test_neg(slopes):
    slopes = np.asarray(slopes, dtype=np.float64)
    slopes = slopes[np.isfinite(slopes)]
    if len(slopes) == 0:
        return np.nan, np.nan, 0
    n_neg = int(np.sum(slopes < 0))
    n = len(slopes)
    # H0: P(neg)=0.5; alternative more negatives
    p = binomtest(n_neg, n, 0.5, alternative="greater").pvalue
    return n_neg / n, p, n


def _set_frames(df: pd.DataFrame):
    for (sess, sid, ex), g in df.groupby(["session", "set_id", "exercise"]):
        g = g.sort_values("rep_idx")
        if len(g) < 6:
            continue
        yield sess, sid, ex, g


def _last_unflagged_vl(g: pd.DataFrame) -> float:
    ok = g[g["rep_flagged"].fillna(0).astype(int) == 0]
    if ok.empty:
        return np.nan
    return float(ok.iloc[-1]["vl_v2"])


def _slope_mcv(g: pd.DataFrame) -> float:
    ok = g[g["rep_flagged"].fillna(0).astype(int) == 0]
    if len(ok) < 3:
        return np.nan
    x = ok["rep_idx"].to_numpy(dtype=np.float64)
    y = ok["mcv"].to_numpy(dtype=np.float64)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return np.nan
    return float(np.polyfit(x[m], y[m], 1)[0])


def _cv_reps_2_4(g: pd.DataFrame) -> float:
    mid = g[(g["rep_idx"] >= 2) & (g["rep_idx"] <= 4)]
    mid = mid[mid["rep_flagged"].fillna(0).astype(int) == 0]
    if len(mid) < 2:
        return np.nan
    mu = float(mid["mcv"].mean())
    if not np.isfinite(mu) or abs(mu) < 1e-12:
        return np.nan
    return float(mid["mcv"].std(ddof=0) / abs(mu))


def _v1_breakdown_rep(speeds: np.ndarray, thr=0.20) -> int | None:
    if len(speeds) < 3:
        return None
    ref = float(np.nanmean(speeds[:2]))
    if not np.isfinite(ref) or ref <= 0:
        return None
    for i in range(2, len(speeds)):
        if np.isfinite(speeds[i]) and (1.0 - speeds[i] / ref) >= thr:
            return i
    return None


def _label_v2_breakdown(vl: np.ndarray, flagged: np.ndarray, thr=0.20, persist=0.15) -> int | None:
    """First unflagged rep with vl>=thr that persists on next unflagged or is last."""
    n = len(vl)
    for i in range(n):
        if flagged[i] or not np.isfinite(vl[i]) or vl[i] < thr:
            continue
        # next unflagged
        nxt = None
        for j in range(i + 1, n):
            if not flagged[j]:
                nxt = j
                break
        if nxt is None:
            return i
        if np.isfinite(vl[nxt]) and vl[nxt] >= persist:
            return i
    return None


def analyse_split(df: pd.DataFrame, split_name: str) -> list[dict]:
    rows = []
    for ex, sub in df.groupby("exercise"):
        last_vls, slopes, cvs = [], [], []
        n_sets = 0
        for _sess, _sid, _ex, g in _set_frames(sub):
            n_sets += 1
            last_vls.append(_last_unflagged_vl(g))
            slopes.append(_slope_mcv(g))
            cvs.append(_cv_reps_2_4(g))
        last_vls = np.asarray(last_vls, dtype=np.float64)
        slopes = np.asarray(slopes, dtype=np.float64)
        cvs = np.asarray(cvs, dtype=np.float64)
        frac_neg, p_sign, n_slope = _sign_test_neg(slopes)
        med_loss = float(np.nanmedian(last_vls)) if np.isfinite(last_vls).any() else np.nan
        med_cv = float(np.nanmedian(cvs)) if np.isfinite(cvs).any() else np.nan
        snr = med_loss / med_cv if np.isfinite(med_loss) and np.isfinite(med_cv) and med_cv > 1e-12 else np.nan
        pct15 = float(np.nanmean(last_vls >= 0.15)) if len(last_vls) else np.nan
        pct10 = float(np.nanmean(last_vls >= 0.10)) if len(last_vls) else np.nan
        pct20 = float(np.nanmean(last_vls >= 0.20)) if len(last_vls) else np.nan
        q25, q75 = (np.nanpercentile(last_vls, [25, 75]) if np.isfinite(last_vls).any()
                    else (np.nan, np.nan))
        usable = (
            np.isfinite(pct15) and pct15 >= 0.25
            and np.isfinite(frac_neg) and frac_neg >= 0.65
            and np.isfinite(p_sign) and p_sign < 0.01
            and np.isfinite(snr) and snr >= 1.0
        )
        rows.append({
            "split": split_name,
            "exercise": ex,
            "n_sets": n_sets,
            "median_last_vl": med_loss,
            "iqr_low": float(q25),
            "iqr_high": float(q75),
            "pct_ge_10": pct10,
            "pct_ge_15": pct15,
            "pct_ge_20": pct20,
            "median_slope": float(np.nanmedian(slopes)) if np.isfinite(slopes).any() else np.nan,
            "frac_neg_slope": frac_neg,
            "sign_p": p_sign,
            "n_slope": n_slope,
            "median_cv_2_4": med_cv,
            "snr": snr,
            "usable": bool(usable),
        })
    return rows


def across_set_fatigue(df: pd.DataFrame) -> pd.DataFrame:
    """Reference MCV of set k vs set 1; HR at set start across sets."""
    rows = []
    for (sess, ex), sub in df.groupby(["session", "exercise"]):
        sets = []
        for sid, g in sub.groupby("set_id"):
            g = g.sort_values("rep_idx")
            ok = g[g["rep_flagged"].fillna(0).astype(int) == 0]
            if len(ok) < 2:
                continue
            # reference ≈ median mcv of first 3 unflagged from rep 1
            ref_pool = ok[ok["rep_idx"] >= 1].head(3)
            if ref_pool.empty:
                ref_pool = ok.head(3)
            ref = float(ref_pool["mcv"].median())
            hr0 = float(g.iloc[0]["hr_mean"]) if "hr_mean" in g.columns else np.nan
            idx = int(g.iloc[0]["set_idx_in_exercise"])
            sets.append((idx, ref, hr0))
        if len(sets) < 2:
            continue
        sets.sort()
        _, ref1, hr1 = sets[0]
        # Set 1 is the reference itself (ratio 1 by definition): only sets k ≥ 2 are rows,
        # otherwise the median is pulled to exactly 1.000.
        for k, (idx, ref, hr0) in enumerate(sets[1:], start=2):
            rows.append({
                "session": sess, "exercise": ex, "set_idx": idx, "set_k": k,
                "ref_mcv": ref,
                "ref_mcv_rel_set1": ref / ref1 if np.isfinite(ref1) and ref1 > 0 else np.nan,
                "hr_start": hr0,
                "hr_start_minus_set1": hr0 - hr1 if np.isfinite(hr0) and np.isfinite(hr1) else np.nan,
            })
    return pd.DataFrame(rows)


def summarize_across(across: pd.DataFrame, n_boot=1000, seed=0) -> list[dict]:
    """Per exercise: median speed ratio set k / set 1 (k ≥ 2), 95 % CI by resampling
    sessions, share of later sets ≥ 5 % slower, sign test (ratio < 1), median ΔHR start."""
    rng = np.random.default_rng(seed)
    out = []
    for ex, g in across.groupby("exercise"):
        g = g[np.isfinite(g["ref_mcv_rel_set1"])]
        if g.empty:
            continue
        r = g["ref_mcv_rel_set1"].to_numpy()
        by_sess = [s["ref_mcv_rel_set1"].to_numpy() for _, s in g.groupby("session")]
        boots = []
        for _ in range(n_boot):
            pick = rng.integers(0, len(by_sess), len(by_sess))
            boots.append(np.median(np.concatenate([by_sess[i] for i in pick])))
        n_slower = int(np.sum(r < 1))
        out.append({
            "exercise": ex,
            "n_pairs": int(len(r)),
            "n_sessions": int(g["session"].nunique()),
            "median_ratio": float(np.median(r)),
            "ci_low": float(np.percentile(boots, 2.5)),
            "ci_high": float(np.percentile(boots, 97.5)),
            "frac_slower_5pct": float(np.mean(r < 0.95)),
            "sign_p": float(binomtest(n_slower, len(r), 0.5, alternative="greater").pvalue),
            "median_dhr_start": float(np.nanmedian(g["hr_start_minus_set1"]))
            if np.isfinite(g["hr_start_minus_set1"]).any() else np.nan,
        })
    return out


def label_sanity(df: pd.DataFrame, n_examples=3):
    """How many v1 / label_v2 breakdowns survive with vl_v2; example plots."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}
    examples = {"disappeared": [], "survived": []}
    for ex, sub in df.groupby("exercise"):
        v1_n = v2_n = survive = 0
        for sess, sid, _ex, g in _set_frames(sub):
            speeds = g["mean_speed"].to_numpy(dtype=np.float64)
            vl = g["vl_v2"].to_numpy(dtype=np.float64)
            flagged = g["rep_flagged"].fillna(0).astype(int).to_numpy().astype(bool)
            b1 = _v1_breakdown_rep(speeds)
            b2 = _label_v2_breakdown(
                # approximate old label_v2 on mean_speed loss
                1.0 - speeds / (np.nanmedian(speeds[:3]) if len(speeds) >= 6 else np.nanmean(speeds[:2])),
                np.zeros(len(speeds), dtype=bool),
            )
            b3 = _label_v2_breakdown(vl, flagged)
            if b1 is not None:
                v1_n += 1
            if b2 is not None:
                v2_n += 1
            if b2 is not None and b3 is not None:
                survive += 1
                if len(examples["survived"]) < n_examples * 20:
                    examples["survived"].append((ex, sess, sid, g, b2, b3))
            elif b2 is not None and b3 is None:
                if len(examples["disappeared"]) < n_examples * 20:
                    examples["disappeared"].append((ex, sess, sid, g, b2, None))
        summary[ex] = {"v1_breakdown_sets": v1_n, "label_v2_sets": v2_n, "survived_vl_v2": survive}
    # plot 3 per category per focus exercise
    focus = ["bicep_curls", "squats", "pushups", "lunges"]
    for kind in ("disappeared", "survived"):
        by_ex = {ex: [] for ex in focus}
        for item in examples[kind]:
            if item[0] in by_ex and len(by_ex[item[0]]) < n_examples:
                by_ex[item[0]].append(item)
        for ex, items in by_ex.items():
            for k, (ex_, sess, sid, g, b_old, b_new) in enumerate(items):
                fig, ax = plt.subplots(figsize=(7, 3))
                ax.plot(g["rep_idx"], g["vl_v2"], "o-", label="vl_v2")
                ax.plot(g["rep_idx"], 1.0 - g["mean_speed"] / g["mean_speed"].iloc[:2].mean(),
                        "s--", alpha=0.6, label="vl_v1")
                flagged = g["rep_flagged"].fillna(0).astype(int) == 1
                if flagged.any():
                    ax.scatter(g.loc[flagged, "rep_idx"], g.loc[flagged, "vl_v2"],
                               c="red", s=60, zorder=5, label="flagged")
                if b_old is not None:
                    ax.axvline(b_old, color="orange", ls=":", label=f"old b={b_old}")
                if b_new is not None:
                    ax.axvline(b_new, color="green", ls="--", label=f"v2 b={b_new}")
                ax.axhline(0.2, color="gray", lw=0.8)
                ax.set_title(f"{kind}: {ex} {sess} set{sid}")
                ax.set_xlabel("rep")
                ax.set_ylabel("velocity loss")
                ax.legend(fontsize=7)
                fig.tight_layout()
                path = FIG_DIR / f"{kind}_{ex}_{sess}_set{sid}.png"
                fig.savefig(path, dpi=100)
                plt.close(fig)
    return summary


def hr_during_sets(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sess, sid, ex, g in _set_frames(df):
        hr = g["hr_mean"].to_numpy(dtype=np.float64)
        hr = hr[np.isfinite(hr)]
        if len(hr) < 2:
            continue
        rows.append({
            "session": sess, "exercise": ex, "set_id": sid,
            "set_idx": int(g.iloc[0]["set_idx_in_exercise"]),
            "n_reps": len(g),
            "hr_rise": float(hr[-1] - hr[0]),
            "hr_start": float(hr[0]),
        })
    return pd.DataFrame(rows)


def main():
    df = pd.read_parquet(REP_TABLE)
    train_val = set(MMFIT_SPLIT["train"]) | set(MMFIT_SPLIT["val"])
    test = set(MMFIT_SPLIT["test_unseen"])
    df_tv = df[df["session"].isin(train_val)].copy()
    df_te = df[df["session"].isin(test)].copy()
    run = new_run("m3_fatigue_presence", {"table": str(REP_TABLE)})
    units = ["train_val", "test_info", "across_set", "label_sanity", "hr"]
    with RunTracker(run, total_units=len(units), unit_name="job", tag="m3f3") as tracker:
        tracker.set_phase("analyse")
        rows_tv = analyse_split(df_tv, "train_val")
        tracker.unit_done("train_val", n_ex=len(rows_tv))

        rows_te = analyse_split(df_te, "test_unseen")
        tracker.unit_done("test_info", n_ex=len(rows_te))

        across = across_set_fatigue(df_tv)
        across_summary = summarize_across(across) if len(across) else []
        tracker.unit_done("across_set", n=len(across))

        sanity = label_sanity(df_tv)
        tracker.unit_done("label_sanity", n_ex=len(sanity))

        hr_df = hr_during_sets(df_tv)
        tracker.unit_done("hr", n=len(hr_df))

    usable = [r["exercise"] for r in rows_tv if r["usable"] and r["exercise"] != "jumping_jacks"]
    decision = "GO" if len(usable) >= 3 else "NO-GO"

    lines = [
        "# Fatigue presence in MM-Fit (F3)",
        "",
        f"**Decision: {decision}** — usable exercises (train+val): "
        f"{', '.join(usable) if usable else '(none)'}.",
        "",
        "Rule (frozen in `docs/PLAN.md`): usable if ≥25% sets with last `vl_v2`≥15%, "
        "negative MCV slope in ≥65% of sets (sign test p<0.01), and SNR≥1. "
        "GO if ≥3 usable exercises (jumping jacks excluded).",
        "",
        "## Within-set slowdown (train+val)",
        "",
        "| Exercise | n | med last vl | IQR | %≥10% | %≥15% | %≥20% | med slope | %neg slope | p | CV2–4 | SNR | usable |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in sorted(rows_tv, key=lambda x: x["exercise"]):
        lines.append(
            f"| {r['exercise']} | {r['n_sets']} | {r['median_last_vl']:.3f} | "
            f"[{r['iqr_low']:.3f},{r['iqr_high']:.3f}] | {r['pct_ge_10']:.0%} | "
            f"{r['pct_ge_15']:.0%} | {r['pct_ge_20']:.0%} | {r['median_slope']:.4f} | "
            f"{r['frac_neg_slope']:.0%} | {r['sign_p']:.3g} | {r['median_cv_2_4']:.3f} | "
            f"{r['snr']:.2f} | {'yes' if r['usable'] else 'no'} |"
        )

    lines += ["", "## Test (information only)", "",
              "| Exercise | n | med last vl | %≥15% | %neg slope | p | SNR |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for r in sorted(rows_te, key=lambda x: x["exercise"]):
        lines.append(
            f"| {r['exercise']} | {r['n_sets']} | {r['median_last_vl']:.3f} | "
            f"{r['pct_ge_15']:.0%} | {r['frac_neg_slope']:.0%} | {r['sign_p']:.3g} | "
            f"{r['snr']:.2f} |"
        )

    # across-set
    lines += ["", "## Across-set fatigue (train+val)", "",
              "Starting speed of set k (median MCV of its first unflagged reps from rep 1) divided by "
              "the same for set 1 of that exercise in the same session, sets k ≥ 2 only. "
              "CI: 1,000 bootstrap resamples of sessions. Sign test: ratio < 1 more often than chance. "
              "ΔHR: HR at the first rep of set k minus set 1 (bpm). Not part of the frozen GO/NO-GO rule.",
              ""]
    if len(across):
        lines.append("| Exercise | pairs | sessions | median set k / set 1 | 95% CI | later sets ≥5% slower | p (ratio<1) | median ΔHR start |")
        lines.append("|---|---:|---:|---:|---|---:|---:|---:|")
        for s in sorted(across_summary, key=lambda x: x["median_ratio"]):
            lines.append(
                f"| {s['exercise']} | {s['n_pairs']} | {s['n_sessions']} | {s['median_ratio']:.3f} | "
                f"[{s['ci_low']:.3f}, {s['ci_high']:.3f}] | {s['frac_slower_5pct']:.0%} | "
                f"{s['sign_p']:.3g} | {s['median_dhr_start']:+.1f} |"
            )
        lines += ["", "*Fixed 2026-11-22: the first version also counted set 1 against itself "
                  "(ratio 1), which pulled every median to exactly 1.000, and took HR differences "
                  "across unrelated sessions.*"]
    else:
        lines.append("(no multi-set data)")

    lines += ["", "## Old label sanity vs vl_v2", "",
              "| Exercise | v1 breakdown sets | label_v2 sets | survived with vl_v2 |",
              "|---|---:|---:|---:|"]
    for ex, st in sorted(sanity.items()):
        lines.append(
            f"| {ex} | {st['v1_breakdown_sets']} | {st['label_v2_sets']} | {st['survived_vl_v2']} |"
        )
    lines += ["", f"Example plots under `{FIG_DIR.as_posix()}/`.", ""]

    if len(hr_df):
        lines += [
            "## HR during sets",
            "",
            f"- Median HR rise per set: **{hr_df['hr_rise'].median():.2f}** bpm "
            f"(IQR [{hr_df['hr_rise'].quantile(0.25):.1f}, {hr_df['hr_rise'].quantile(0.75):.1f}]).",
            f"- Spearman(hr_rise, n_reps) ≈ {hr_df['hr_rise'].corr(hr_df['n_reps'], method='spearman'):.3f}.",
            f"- Spearman(hr_rise, set_idx) ≈ {hr_df['hr_rise'].corr(hr_df['set_idx'], method='spearman'):.3f}.",
            "",
        ]

    if decision == "NO-GO":
        lines += [
            "## Conclusion",
            "",
            "MM-Fit sets are not taken to fatigue; per-rep velocity loss is within the "
            "measurement noise; MM-Fit cannot train or validate an early-warning model.",
            "Skip F4; continue to F5 (own data + coach on velocity v2) and F6 (report).",
            "",
        ]
    else:
        lines += [
            "## Conclusion",
            "",
            f"GO with usable exercises: {', '.join(usable)}. Proceed to F4.",
            "",
        ]

    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "decision": decision,
        "usable_exercises": usable,
        "train_val": rows_tv,
        "test_unseen": rows_te,
        "label_sanity": sanity,
        "across_set": across_summary,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    save_metrics(run, {"decision": decision, "usable": usable, "out": str(OUT_MD)})
    print(f"DECISION={decision} usable={usable}", flush=True)
    print(f"wrote {OUT_MD}", flush=True)


if __name__ == "__main__":
    main()
