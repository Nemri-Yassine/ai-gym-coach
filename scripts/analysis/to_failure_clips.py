"""Does the coach warn BEFORE the failed rep? Videos of sets taken to failure.

Put the videos in one folder with a `labels.csv` next to them:

    file,exercise,failure_rep,source
    pushups_a.mp4,pushups,17,<where the video came from>
    curls_b.mp4,bicep_curls,12,

- exercise: one of our classes (squats, lunges, pushups, bicep_curls, dumbbell_rows,
  lateral_shoulder_raises, dumbbell_shoulder_press, tricep_extensions, situps, jumping_jacks).
- failure_rep: the rep that failed (could not be completed). Empty = the last rep counted.
- Trim each video to the one set (start a little before rep 1).

Test only: nothing is trained on these clips. For each clip it reports the reps counted, the speed
loss per rep, the first *Slow down* and *Stop*, and how many reps before failure the coach warned.
It also draws one bar chart per clip (for a slide).

    python scripts/analysis/to_failure_clips.py --root data/raw/external/to_failure
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data" / "raw" / "external" / "to_failure"))
    ap.add_argument("--labels", default=None, help="labels CSV (default: <root>/labels.csv)")
    ap.add_argument("--tag", default="to_failure")
    args = ap.parse_args()
    root = Path(args.root)
    labels = list(csv.DictReader(open(args.labels or root / "labels.csv", encoding="utf-8-sig")))

    import importlib.util
    spec = importlib.util.spec_from_file_location("aig", ROOT / "scripts" / "analysis" / "ai_gym_clips.py")
    aig = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(aig)
    import awc.models.m2_gym as m2
    from awc.coach.policy import PolicyV2, load_m3v2_selected
    from awc.coach.voice import Voice
    selected = load_m3v2_selected()
    policy, voice = PolicyV2(selected=selected), Voice(enabled=False)
    af = aig._after_session()
    cache = Path("C:/awc_tmp/external") / args.tag / "_pose"
    cache.mkdir(parents=True, exist_ok=True)
    m2.OWN_LIVE_DIR = cache.parent / "_m2_state"
    m2.OWN_LIVE_DIR.mkdir(exist_ok=True)
    aig.parse = lambda stem: (by_stem[stem]["exercise"].strip(), None)
    by_stem = {Path(r["file"]).stem: r for r in labels}

    run_dir = ROOT / "experiments" / f"{date.today():%Y%m%d}_{args.tag}"
    (run_dir / "charts").mkdir(parents=True, exist_ok=True)
    rows = []
    for k, lab in enumerate(labels, 1):
        video = root / lab["file"]
        print(f"[{k}/{len(labels)}] {video.name}", flush=True)
        try:
            r = aig.analyse(video, cache, af, policy, selected, None, voice)
        except Exception as exc:  # noqa: BLE001
            rows.append({"clip": video.name, "error": str(exc)})
            continue
        fail = int(lab["failure_rep"]) if (lab.get("failure_rep") or "").strip() else r["counted"]
        r["failure_rep"], r["source"] = fail, (lab.get("source") or "").strip()
        warn = min([x for x in (r["first_slow_rep"], r["first_stop_rep"]) if x], default=None)
        r["first_warning_rep"] = warn
        r["warned_before_failure"] = warn is not None and warn < fail
        r["reps_of_warning"] = None if warn is None else fail - warn
        _chart(r, run_dir / "charts" / f"{video.stem}.png", float(selected.get("stop", 0.20)))
        rows.append(r)

    ok = [r for r in rows if "error" not in r]
    m = {"n_clips": len(rows), "n_ok": len(ok),
         "m1_right": sum(r["m1"] == r["exercise"] for r in ok),
         "warned_before_failure": sum(r["warned_before_failure"] for r in ok),
         "stopped_before_failure": sum(bool(r["first_stop_rep"] and r["first_stop_rep"] < r["failure_rep"]) for r in ok),
         "median_reps_of_warning": None if not ok else float(np.median([r["reps_of_warning"] for r in ok if r["reps_of_warning"] is not None] or [np.nan])),
         "rows": rows}
    (run_dir / "metrics.json").write_text(json.dumps(m, indent=2))
    _report(m, run_dir, args.tag)
    print(json.dumps({k: v for k, v in m.items() if k != "rows"}, indent=2))


def _chart(r, out: Path, th: float):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    vl = [np.nan if v is None else max(0.0, v) for v in r["vl_series"]]
    n = len(vl)
    if not n:
        return
    fig, ax = plt.subplots(figsize=(7, 3))
    cols = ["#dc3c3d" if v >= th else ("#fbb315" if v >= th / 2 else "#0aac23") for v in np.nan_to_num(vl)]
    ax.bar(range(1, n + 1), np.nan_to_num(vl), color=cols, edgecolor="white")
    ax.axhline(th, ls="--", color="#555", lw=1)
    ax.axvline(r["failure_rep"], color="#222", lw=1.5)
    ax.text(r["failure_rep"], ax.get_ylim()[1] * 0.92, " failed rep", fontsize=9)
    if r["first_warning_rep"]:
        ax.annotate("coach warns", (r["first_warning_rep"], 0), (r["first_warning_rep"], ax.get_ylim()[1] * 0.6),
                    arrowprops=dict(arrowstyle="->"), ha="center", fontsize=9)
    ax.set_xlabel("rep")
    ax.set_ylabel("speed loss vs first reps")
    ax.set_title(f"{r['clip']} · {r['exercise']}", fontsize=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _report(m, run_dir: Path, tag: str):
    ok = [r for r in m["rows"] if "error" not in r]
    L = [f"# Coach vs sets taken to failure · {tag}", "",
         f"Date {date.today():%Y-%m-%d}. Generated by `python scripts/analysis/to_failure_clips.py`; charts in `{run_dir.relative_to(ROOT).as_posix()}/charts/`. **Test only, nothing trained on these clips.**", "",
         f"- Clips: {m['n_ok']} of {m['n_clips']}",
         f"- Model 1 recognised the exercise: {m['m1_right']}/{m['n_ok']}",
         f"- Coach warned (Slow down or Stop) **before the failed rep**: **{m['warned_before_failure']}/{m['n_ok']}**, Stop before failure: {m['stopped_before_failure']}/{m['n_ok']}",
         f"- Median warning: {m['median_reps_of_warning']} reps before failure", "",
         "| Clip | Exercise | Model 1 | Reps counted | Failed rep | First Slow | First Stop | Warned before failure | Source |",
         "|---|---|---|---:|---:|---:|---:|---|---|"]
    for r in ok:
        L.append(f"| {r['clip']} | {r['exercise']} | {'✓' if r['m1'] == r['exercise'] else '✗ ' + r['m1']} | {r['counted']} | {r['failure_rep']} | "
                 f"{r['first_slow_rep'] or '—'} | {r['first_stop_rep'] or '—'} | {'✓ ' + str(r['reps_of_warning']) + ' reps early' if r['warned_before_failure'] else '✗'} | {r['source'] or '—'} |")
    for r in m["rows"]:
        if "error" in r:
            L.append(f"| {r['clip']} | failed: {r['error']} |")
    (ROOT / "reports" / f"{tag}.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
