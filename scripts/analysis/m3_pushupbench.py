"""Models 1-3 + coach on long public sets: PushUpBench (Hugging Face anonymousatom/pushupbench, CC BY 4.0).

Test only. PushUpBench has a verified rep count per clip but no fatigue or form label, so:
  - reps: error vs the accepted counts,
  - Model 1: exercise recognised?,
  - Model 2 v2: verdict (no ground truth: reported, not scored),
  - Model 3: speed loss late in the set vs early, and where the coach says Slow down / Stop.
Only clips of exercises our models know are used (mapping below).

    python scripts/analysis/m3_pushupbench.py --root C:/awc_tmp/external/pushupbench
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MAP = {
    "squat": "squats",
    "reverse lunges": "lunges",
    "reverse lunges challenge": "lunges",
    "jumping jack": "jumping_jacks",
    "straight leg sit ups": "situps",
    "sit up + weight": "situps",
    "bicep curls": "bicep_curls",
    "push up (on knees)": "pushups",
    "box push-ups": "pushups",
}


def _after_session():
    spec = importlib.util.spec_from_file_location("after_session", ROOT / "scripts" / "after_session.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pose_for(video: Path, cache: Path) -> np.ndarray:
    from awc.features.pose_video import extract_pose
    out = cache / (video.stem + ".npy")
    if out.is_file():
        return np.load(out)
    pose, _fps, _n = extract_pose(video)
    np.save(out, pose)
    return pose


def analyse(clip: dict, root: Path, cache: Path, af, policy, selected, m3, voice) -> dict:
    from awc.coach.live import _decide_on_set, _risk_from_kinematics
    from awc.features.rep_kinematics import compute_set_kinematics
    from awc.features.reps import count_reps
    from awc.features.skeleton import normalize
    from awc.models.m2_gym import check_set

    exercise = MAP[clip["name"].lower()]
    pose = pose_for(root / clip["video_path"], cache)
    good = np.isfinite(pose).all(axis=(1, 2))
    row = {"clip": clip["video_path"], "name": clip["name"], "exercise": exercise,
           "truth": clip["count"], "seconds": round(len(pose) / 30, 1), "pose_pct": round(float(good.mean()), 3)}
    m1 = af._m1_label(pose)
    row["m1"] = m1
    pose_n = normalize(pose[good])
    counted, bounds = count_reps(pose_n, exercise=exercise)
    row["counted"] = int(counted)
    row["rep_error"] = int(min(abs(counted - t) for t in clip["count"]))
    form = check_set(exercise, pose_n)
    row["m2"] = "not covered" if form is None else f"{form['verdict']} (P(correct) {form.get('p_correct', float('nan')):.2f})" if "p_correct" in form else form["verdict"]
    kin, _ = compute_set_kinematics(pose_n, bounds, exercise) if bounds else ([], None)
    vl = np.array([k.get("vl_v2", np.nan) for k in kin], dtype=float)
    risk = np.array([_risk_from_kinematics(kin, i, selected=selected) for i in range(len(kin))], dtype=float)
    q = max(1, len(vl) // 4)
    row["vl_first_quarter"] = None if not len(vl) else round(float(np.nanmedian(vl[:q])), 3)
    row["vl_last_quarter"] = None if not len(vl) else round(float(np.nanmedian(vl[-q:])), 3)
    msgs, _lat = _decide_on_set(pose_n, exercise, m3, policy, voice, selected=selected) if bounds else ([], [])
    slow = [m["rep"] for m in msgs if "slow" in (m.get("msg") or "").lower()]
    stop = [m["rep"] for m in msgs if "stop" in (m.get("msg") or "").lower()]
    row["first_slow_rep"] = (slow[0] + 1) if slow else None
    row["first_stop_rep"] = (stop[0] + 1) if stop else None
    row["n_reps_scored"] = int(len(kin))
    row["vl_series"] = [None if not np.isfinite(v) else round(float(v), 3) for v in vl]
    row["risk_series"] = [round(float(r), 3) for r in risk]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="C:/awc_tmp/external/pushupbench")
    args = ap.parse_args()
    root = Path(args.root)
    cache = root / "_pose"
    cache.mkdir(exist_ok=True)
    clips = [json.loads(l) for l in (root / "data" / "test.jsonl").read_text().splitlines() if l.strip()]
    clips = [c for c in clips if c["name"].lower() in MAP]

    af = _after_session()
    import awc.config as cfg
    import awc.models.m2_gym as m2
    from awc.coach.live import _load_m3
    from awc.coach.policy import PolicyV2, load_m3v2_selected
    from awc.coach.voice import Voice
    selected = load_m3v2_selected()
    policy = PolicyV2(selected=selected)
    m3 = None
    if selected.get("family") != "rule":
        pack = _load_m3()
        m3 = None if pack is None else pack[0]
    voice = Voice(enabled=False)
    m2.OWN_LIVE_DIR = Path("C:/awc_tmp/external/pushupbench/_m2_state")
    m2.OWN_LIVE_DIR.mkdir(exist_ok=True)

    rows = []
    for k, clip in enumerate(clips, 1):
        print(f"[{k}/{len(clips)}] {clip['video_path']}", flush=True)
        try:
            rows.append(analyse(clip, root, cache, af, policy, selected, m3, voice))
        except Exception as exc:  # noqa: BLE001
            print(f"  failed: {exc}", flush=True)
            rows.append({"clip": clip["video_path"], "name": clip["name"], "error": str(exc)})

    run_dir = ROOT / "experiments" / f"{date.today():%Y%m%d}_m3_pushupbench"
    run_dir.mkdir(parents=True, exist_ok=True)
    ok = [r for r in rows if "error" not in r]
    errs = [r["rep_error"] for r in ok]
    metrics = {
        "n_clips": len(rows), "n_ok": len(ok),
        "m1_right": sum(r["m1"] == r["exercise"] for r in ok),
        "reps_mae": round(float(np.mean(errs)), 2) if errs else None,
        "reps_within_1": sum(e <= 1 for e in errs),
        "reps_within_10pct": sum(r["rep_error"] <= max(1, 0.1 * min(r["truth"])) for r in ok),
        "clips_with_stop": sum(r["first_stop_rep"] is not None for r in ok),
        "clips_with_slow": sum(r["first_slow_rep"] is not None for r in ok),
        "rows": rows,
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    write_report(metrics)
    print(json.dumps({k: v for k, v in metrics.items() if k != "rows"}, indent=2))


def write_report(m):
    ok = [r for r in m["rows"] if "error" not in r]
    L = [
        "# Models 1–3 + coach on long public sets · PushUpBench",
        "",
        f"Date {date.today():%Y-%m-%d}. Data: [PushUpBench](https://huggingface.co/datasets/anonymousatom/pushupbench) (CC BY 4.0), long single-exercise clips with an accepted rep count. "
        "Only clips of exercises our models know are used. Generated by `python scripts/analysis/m3_pushupbench.py`; numbers in `experiments/*_m3_pushupbench/metrics.json`. **Test only.**",
        "",
        "No fatigue or form labels: Model 2 verdicts and coach decisions are reported, not scored. These clips are home-workout videos (often a coach demonstrating), not sets to failure.",
        "",
        "## Summary",
        "",
        f"- Clips: **{m['n_ok']}** of {m['n_clips']} analysed",
        f"- Model 1 recognised the exercise: **{m['m1_right']}/{m['n_ok']}**",
        f"- Reps: MAE **{m['reps_mae']}**, within ±1 on **{m['reps_within_1']}/{m['n_ok']}**, within 10 % on **{m['reps_within_10pct']}/{m['n_ok']}**",
        f"- Coach: *Slow down* on {m['clips_with_slow']}/{m['n_ok']} clips, *Stop* on **{m['clips_with_stop']}/{m['n_ok']}**",
        "",
        "## Per clip",
        "",
        "| Clip | Exercise | Length | Truth reps | Counted | Model 1 | Model 2 v2 | Speed loss first ¼ → last ¼ | Slow at rep | Stop at rep |",
        "|---|---|---:|---:|---:|---|---|---|---:|---:|",
    ]
    for r in ok:
        vl = "—" if r["vl_first_quarter"] is None else f"{r['vl_first_quarter']:.2f} → {r['vl_last_quarter']:.2f}"
        L.append(f"| {r['name']} | {r['exercise']} | {r['seconds']} s | {'/'.join(map(str, r['truth']))} | {r['counted']} | "
                 f"{'✓' if r['m1'] == r['exercise'] else '✗ ' + r['m1']} | {r['m2']} | {vl} | {r['first_slow_rep'] or '—'} | {r['first_stop_rep'] or '—'} |")
    for r in m["rows"]:
        if "error" in r:
            L.append(f"| {r['name']} | failed: {r['error']} |")
    L += [
        "",
        "## Reading",
        "",
        "- Speed loss is vs the first reps of the same clip (velocity v2). Positive = slower.",
        "- A *Stop* here is not right or wrong: there is no fatigue label. Stops late in the longest sets are plausible; stops in short, easy demo sets would be false alarms.",
    ]
    (ROOT / "reports" / "m3_pushupbench.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
