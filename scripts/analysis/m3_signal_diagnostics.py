"""Diagnose the current per-rep speed signal before changing it.

    python scripts/analysis/m3_signal_diagnostics.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from awc.config import FIGURES, INTERIM, MMFIT_SPLIT, PROCESSED, REPORTS, VIDEO_FPS
from awc.data import mmfit
from awc.features.reps import count_reps, movement_signal
from awc.features.skeleton import normalize
from awc.features.sync import POSE_X, POSE_Y
from awc.training.tracking import RunTracker, new_run, save_metrics

REP_TABLE = PROCESSED / "rep_table.parquet"
OUT_FIG = FIGURES / "m3_signal"
SEED = 0
N_PLOT = 6


def _pose_from_df(df: pd.DataFrame) -> np.ndarray:
    return np.stack([df[POSE_X].to_numpy(dtype=np.float64), df[POSE_Y].to_numpy(dtype=np.float64)], axis=-1)


def _ref_stats(speeds, durations, roms):
    """Compare reps 0, 1, last vs median of reps 2–4 (needs ≥ 6 reps)."""
    n = len(speeds)
    if n < 6:
        return None
    ref_s = float(np.nanmedian(speeds[2:5]))
    ref_d = float(np.nanmedian(durations[2:5]))
    ref_r = float(np.nanmedian(roms[2:5]))
    if not np.isfinite(ref_s) or ref_s <= 0:
        return None

    def off(val, ref):
        return abs(val - ref) / abs(ref) > 0.20 if np.isfinite(val) and np.isfinite(ref) and abs(ref) > 1e-8 else False

    deltas = np.diff(speeds[2:])
    sign_changes = float(np.mean(np.sign(deltas[:-1]) * np.sign(deltas[1:]) < 0)) if len(deltas) >= 2 else np.nan
    cv_234 = float(np.nanstd(speeds[2:5]) / abs(ref_s)) if abs(ref_s) > 1e-8 else np.nan
    end_loss = float(1.0 - speeds[-1] / ref_s) if np.isfinite(speeds[-1]) else np.nan
    return {
        "rep0_speed_off": off(speeds[0], ref_s),
        "rep1_speed_off": off(speeds[1], ref_s),
        "last_speed_off": off(speeds[-1], ref_s),
        "rep0_dur_off": off(durations[0], ref_d),
        "rep1_dur_off": off(durations[1], ref_d),
        "last_dur_off": off(durations[-1], ref_d),
        "rep0_rom_off": off(roms[0], ref_r),
        "rep1_rom_off": off(roms[1], ref_r),
        "last_rom_off": off(roms[-1], ref_r),
        "rep0_dur_ratio": float(durations[0] / ref_d) if np.isfinite(ref_d) and ref_d > 0 else np.nan,
        "sign_change": sign_changes,
        "cv_234": cv_234,
        "end_loss": end_loss,
    }


def _table_from_rep_parquet():
    df = pd.read_parquet(REP_TABLE)
    train_val = set(MMFIT_SPLIT["train"] + MMFIT_SPLIT["val"])
    df = df[df["session"].isin(train_val)]
    rows = []
    for exercise, gex in df.groupby("exercise"):
        set_stats = []
        for (session, set_id), g in gex.groupby(["session", "set_id"]):
            g = g.sort_values("rep_idx")
            if len(g) < 6:
                continue
            st = _ref_stats(
                g["mean_speed"].to_numpy(dtype=np.float64),
                g["duration_s"].to_numpy(dtype=np.float64),
                g["rom"].to_numpy(dtype=np.float64),
            )
            if st is not None:
                set_stats.append(st)
        if not set_stats:
            continue
        n = len(set_stats)
        def rate(key):
            return float(np.mean([s[key] for s in set_stats]))
        rows.append({
            "exercise": exercise,
            "n_sets": n,
            "pct_rep0_speed_off20": 100 * rate("rep0_speed_off"),
            "pct_rep1_speed_off20": 100 * rate("rep1_speed_off"),
            "pct_last_speed_off20": 100 * rate("last_speed_off"),
            "pct_rep0_dur_off20": 100 * rate("rep0_dur_off"),
            "pct_rep1_dur_off20": 100 * rate("rep1_dur_off"),
            "median_rep0_dur_ratio": float(np.nanmedian([s["rep0_dur_ratio"] for s in set_stats])),
            "sign_change_rate": float(np.nanmean([s["sign_change"] for s in set_stats])),
            "median_cv_speed_reps2_4": float(np.nanmedian([s["cv_234"] for s in set_stats])),
            "median_end_loss_vs_2_4": float(np.nanmedian([s["end_loss"] for s in set_stats])),
        })
    return pd.DataFrame(rows).sort_values("exercise")


def _plot_set(session, set_id, exercise, pose_norm, bounds, speeds, durs, roms, out_path: Path):
    # whole-set signal used for counting
    from awc.features.reps import legs_signal, arm_signals, SIGNAL_BY_EXERCISE
    kind = SIGNAL_BY_EXERCISE.get(exercise, "pca")
    if kind == "legs":
        sig = legs_signal(pose_norm)
    elif kind == "arms":
        r, l = arm_signals(pose_norm)
        sig = (r + l) / 2
    else:
        sig = movement_signal(pose_norm)

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), gridspec_kw={"height_ratios": [2, 1]})
    ax = axes[0]
    ax.plot(sig, color="0.2", lw=0.8)
    for i, (a, b) in enumerate(bounds):
        ax.axvline(a, color="C0", alpha=0.35, lw=0.8)
        ax.axvline(b, color="C3", alpha=0.25, lw=0.6)
        mid = (a + b) / 2
        ax.text(mid, ax.get_ylim()[1] if False else np.nanmax(sig), str(i), ha="center", va="bottom", fontsize=7)
    ax.set_title(f"{exercise} · {session} · set {set_id}")
    ax.set_ylabel("movement signal")

    ax2 = axes[1]
    x = np.arange(len(speeds))
    w = 0.25
    ax2.bar(x - w, speeds / (np.nanmax(np.abs(speeds)) + 1e-8), width=w, label="speed (norm)")
    ax2.bar(x, durs / (np.nanmax(durs) + 1e-8), width=w, label="duration (norm)")
    ax2.bar(x + w, roms / (np.nanmax(np.abs(roms)) + 1e-8), width=w, label="ROM (norm)")
    ax2.set_xlabel("rep_idx")
    ax2.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def _sample_sets_for_plots(rep_df: pd.DataFrame):
    train = set(MMFIT_SPLIT["train"])
    rng = np.random.default_rng(SEED)
    picks = []
    for exercise, gex in rep_df[rep_df["session"].isin(train)].groupby("exercise"):
        keys = (
            gex.groupby(["session", "set_id"]).size().reset_index(name="n")
        )
        keys = keys[keys["n"] >= 6]
        if keys.empty:
            continue
        idx = rng.choice(len(keys), size=min(N_PLOT, len(keys)), replace=False)
        for i in idx:
            picks.append((exercise, str(keys.iloc[i]["session"]), int(keys.iloc[i]["set_id"])))
    return picks


def main():
    run = new_run("m3_signal_diagnostics", {"seed": SEED, "n_plot": N_PLOT})
    rep_df = pd.read_parquet(REP_TABLE)
    table = _table_from_rep_parquet()
    picks = _sample_sets_for_plots(rep_df)
    exercises = sorted({p[0] for p in picks})
    tracker = RunTracker(run, total_units=max(len(exercises), 1), unit_name="exercise", tag="m3sig")
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    plotted = 0
    with tracker:
        tracker.set_phase("plots")
        cache = {}
        for exercise in exercises:
            for ex, session, set_id in [p for p in picks if p[0] == exercise]:
                if session not in cache:
                    path = INTERIM / "mmfit_synced" / f"session={session}"
                    if not path.exists():
                        continue
                    cache[session] = pd.read_parquet(path)
                df = cache[session]
                labels = mmfit.load_labels(session)
                if set_id >= len(labels):
                    continue
                s0, s1, _, lab_ex = labels[set_id]
                if lab_ex != exercise:
                    continue
                block = df[(df["frame"] >= s0) & (df["frame"] <= s1)].sort_values("frame")
                if len(block) < 16:
                    continue
                pose = _pose_from_df(block)
                if not np.isfinite(pose).all():
                    continue
                pose_n = normalize(pose)
                count, bounds = count_reps(pose_n, fps=VIDEO_FPS, exercise=exercise)
                if count == 0 or not bounds:
                    continue
                g = rep_df[
                    (rep_df["session"] == session)
                    & (rep_df["exercise"] == exercise)
                    & (rep_df["set_id"] == set_id)
                ].sort_values("rep_idx")
                if g.empty:
                    continue
                out = OUT_FIG / f"{exercise}_{session}_{set_id}.png"
                _plot_set(
                    session, set_id, exercise, pose_n, bounds,
                    g["mean_speed"].to_numpy(), g["duration_s"].to_numpy(), g["rom"].to_numpy(),
                    out,
                )
                plotted += 1
            tracker.unit_done(exercise, n_plots=plotted)

        tracker.set_phase("table")
        REPORTS.mkdir(parents=True, exist_ok=True)
        md = REPORTS / "m3_signal_diagnostics.md"
        lines = [
            "# Model 3 · speed signal diagnostics (F1)",
            "",
            "Train + val sets with ≥ 6 reps. Reference = median of reps **2–4**.",
            f"Figures: `reports/figures/m3_signal/` ({plotted} plots, {N_PLOT} random train sets/exercise, seed {SEED}).",
            "",
            "| Exercise | n sets | rep0 speed >20% | rep1 speed >20% | last speed >20% | rep0 dur >20% | median rep0/ref dur | sign-change Δspeed | median CV speed 2–4 | median end loss |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for _, r in table.iterrows():
            lines.append(
                f"| {r['exercise']} | {int(r['n_sets'])} | "
                f"{r['pct_rep0_speed_off20']:.0f}% | {r['pct_rep1_speed_off20']:.0f}% | "
                f"{r['pct_last_speed_off20']:.0f}% | {r['pct_rep0_dur_off20']:.0f}% | "
                f"{r['median_rep0_dur_ratio']:.2f} | {r['sign_change_rate']:.2f} | "
                f"{r['median_cv_speed_reps2_4']:.2f} | {r['median_end_loss_vs_2_4']*100:.1f}% |"
            )
        lines += [
            "",
            "## Conclusions",
            "",
            "- **Rep 0 is often not a real rep.** Across exercises, 24–51% of sets have rep-0 speed "
            ">20% off the mid-set median; median rep-0 duration is frequently longer than mid-set "
            "(setup / standing still included in the first boundary).",
            "- **Rep 1 is also dirty for some exercises** (curls ~50%, lunges ~65%): the counter’s "
            "first valley→peak cut can start mid-cycle or on a peak instead of a clean bottom.",
            "- **Lunges zigzag:** sign-change rate of Δspeed ≈ 0.88 (noise baseline ~0.67) because "
            "left/right legs alternate — a single per-rep speed series is not comparable.",
            "- **Almost no end-of-set slowdown** under this definition: median end loss vs reps 2–4 "
            "is near 0% (curls even *faster*). MM-Fit sets look like moderate ~10-rep sets, not to failure.",
            "- **Root cause in code:** `history._rom_and_duration` recomputes `movement_signal` "
            "(PCA refit) **inside each rep**, so ROM/speed axes differ every rep; speed = ROM / "
            "whole-rep duration (ecc+pause+conc), not concentric velocity.",
            "- **Usable next step:** a fixed geometric signal per set + concentric MCV + flag first/partial reps "
            "(and per-leg stats for lunges). Jumping jacks: exclude from Model 3 (no load).",
            "",
        ]
        md.write_text("\n".join(lines), encoding="utf-8")
        save_metrics(run, {"table": table.to_dict(orient="records"), "n_plots": plotted})
        print(md.read_text(encoding="utf-8")[-800:], flush=True)
        tracker.finish(ok=True)
    return str(run)


if __name__ == "__main__":
    main()
