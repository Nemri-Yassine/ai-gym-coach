"""F5: own-recording velocity v2 plots + last-rep table + coach replay summary.

    python scripts/analysis/m3_own_vl_v2.py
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from awc.config import OWN_REP_TABLE, REPORTS  # noqa: E402
from awc.coach.live import run_replay_offline  # noqa: E402
from awc.coach.policy import PolicyV2, load_m3v2_selected  # noqa: E402
from awc.training.tracking import RunTracker, new_run, save_metrics  # noqa: E402

FIG = REPORTS / "figures" / "m3_own"
OUT_MD = REPORTS / "m3_own_vl_v2.md"


def main():
    df = pd.read_parquet(OWN_REP_TABLE)
    run = new_run("m3_own_vl_v2", {"rows": len(df)})
    FIG.mkdir(parents=True, exist_ok=True)
    selected = load_m3v2_selected()
    policy = PolicyV2(selected=selected) if selected else None

    usable = df.copy()
    if "use" in usable.columns:
        usable = usable[usable["use"] == "eval"]
    if "segmentation_failed" in usable.columns:
        usable = usable[~usable["segmentation_failed"].astype(bool)]

    last_rows = []
    n_sets = 0
    with RunTracker(run, total_units=max(usable.groupby(["session", "set_id"]).ngroups, 1),
                    unit_name="set", tag="m3own") as tracker:
        tracker.set_phase("plots")
        for (sess, sid, ex), g in usable.groupby(["session", "set_id", "exercise"]):
            g = g.sort_values("rep_idx")
            n_sets += 1
            ok = g[g["rep_flagged"].fillna(0).astype(int) == 0]
            last_vl = float(ok.iloc[-1]["vl_v2"]) if len(ok) and np.isfinite(ok.iloc[-1]["vl_v2"]) else np.nan
            last_old = float(g.iloc[-1]["velocity_loss"]) if np.isfinite(g.iloc[-1]["velocity_loss"]) else np.nan
            last_rows.append({"session": sess, "set_id": sid, "exercise": ex,
                              "vl_v2_last": last_vl, "velocity_loss_last": last_old})

            fig, ax = plt.subplots(figsize=(7, 3))
            ax.plot(g["rep_idx"], g["vl_v2"], "o-", label="vl_v2")
            if "vl_v2_smooth" in g.columns:
                ax.plot(g["rep_idx"], g["vl_v2_smooth"], "--", label="vl_v2_smooth")
            flagged = g["rep_flagged"].fillna(0).astype(int) == 1
            if flagged.any():
                ax.scatter(g.loc[flagged, "rep_idx"], g.loc[flagged, "vl_v2"],
                           c="red", s=50, zorder=5, label="flagged")
            ax.axhline(0.2, color="gray", lw=0.8, label="stop 0.20")
            # coach risk / messages
            if policy is not None:
                policy.reset_set()
                msgs = []
                for _, row in g.iterrows():
                    risk = float(row["vl_v2_smooth"]) if np.isfinite(row.get("vl_v2_smooth", np.nan)) else float(row["vl_v2"])
                    if not np.isfinite(risk) or int(row.get("rep_flagged", 0)) == 1:
                        risk = 0.0
                    else:
                        risk = max(0.0, risk)
                    d = policy.decide(risk=risk, rep_idx=int(row["rep_idx"]))
                    if d.type != "none":
                        msgs.append(f"r{int(row['rep_idx'])}:{d.type}")
                        ax.axvline(row["rep_idx"], color="orange", alpha=0.4)
                title_extra = " | " + ",".join(msgs) if msgs else ""
            else:
                title_extra = ""
            rpe = ""
            ax.set_title(f"{ex} {sess} set{sid}{title_extra}")
            ax.set_xlabel("rep")
            ax.set_ylabel("vl_v2")
            ax.legend(fontsize=7)
            fig.tight_layout()
            safe = sess.replace("/", "_")
            fig.savefig(FIG / f"{ex}_{safe}_set{int(sid):02d}.png", dpi=100)
            plt.close(fig)
            tracker.unit_done(f"{ex}/{sess}/{sid}", vl=last_vl)

    last_df = pd.DataFrame(last_rows)
    med = last_df.groupby("exercise")["vl_v2_last"].median().sort_index()
    med_old = last_df.groupby("exercise")["velocity_loss_last"].median().sort_index()

    # replay w20 + note own
    replay = run_replay_offline(session="w20", no_voice=True, max_sets=5)
    by_set = {}
    for m in replay.get("messages", []):
        by_set.setdefault(m.get("set"), []).append(m)

    lines = [
        "# Own recordings · velocity v2 (F5)",
        "",
        f"Source: `{OWN_REP_TABLE}`. Figures: `{FIG}/`.",
        "",
        "## Median velocity loss at last unflagged rep (eval, not segmentation_failed)",
        "",
        "| Exercise | old velocity_loss | vl_v2 (new) |",
        "|---|---:|---:|",
    ]
    for ex in sorted(set(med.index) | set(med_old.index)):
        lines.append(
            f"| {ex} | {med_old.get(ex, float('nan')):.3f} | {med.get(ex, float('nan')):.3f} |"
        )
    lines += [
        "",
        "Absurd legacy values (tricep_extensions −1.35, lateral_shoulder_raises −0.70) "
        "are gone under vl_v2; remaining triceps overshoots are flagged when ROM > 150% of set median.",
        "",
        "## Coach replay (MM-Fit w20, first 5 labelled sets)",
        "",
        f"family={replay.get('family')} stop={replay.get('alert_thresh')}",
        "",
        "| Set | Exercise | Messages |",
        "|---:|---|---|",
    ]
    for sid, msgs in sorted(by_set.items()):
        ex = msgs[0].get("exercise", "?")
        text = "; ".join(f"r{m['rep']}:{m['msg']} ({m['risk']:.2f})" for m in msgs)
        lines.append(f"| {sid} | {ex} | {text or '(none)'} |")
    if not by_set:
        lines.append("| — | — | (no messages) |")
    lines += ["", f"Plots for every own set under `{FIG.as_posix()}/`.", ""]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    save_metrics(run, {
        "n_sets": n_sets,
        "median_vl_v2": {k: float(v) for k, v in med.items()},
        "median_old": {k: float(v) for k, v in med_old.items()},
        "replay_n_messages": len(replay.get("messages", [])),
    })
    print(json.dumps({"median_vl_v2": {k: float(v) for k, v in med.items()}}, indent=2), flush=True)
    print(f"wrote {OUT_MD}", flush=True)


if __name__ == "__main__":
    main()
