"""Models 1-3 + coach on the 18 'ai_gym_video' clips (AI-generated, 720p, 24 fps, 5-8 s).

Test only. The file name gives the exercise and, for curls / push-ups / squats, a requested effort
(easy / medium / near failure). That effort is the prompt given to the video generator, not a
measured fatigue label, so the Model 3 part shows whether our speed measure follows the prompt,
not whether it detects real fatigue. No rep counts are given: counted reps are reported, not scored.

    python scripts/analysis/ai_gym_clips.py --root data/raw/external/ai_gym_video
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MAP = {
    "curls": "bicep_curls", "jumping_jacks": "jumping_jacks", "lateral_raises": "lateral_shoulder_raises",
    "lunges": "lunges", "overhead_press_partial": "dumbbell_shoulder_press", "pushups": "pushups",
    "rows": "dumbbell_rows", "shoulder_press": "dumbbell_shoulder_press", "shoulder_press_5s": "dumbbell_shoulder_press",
    "situps": "situps", "squats": "squats", "tricep_extensions": "tricep_extensions",
}
EFFORT = {"1_easy": "easy", "2_medium": "medium", "3_near_failure": "near failure"}


def parse(stem: str):
    m = re.match(r"^(curls|pushups|squats)_(\d_\w+)$", stem)
    if m:
        return MAP[m.group(1)], EFFORT.get(m.group(2))
    return MAP[stem], None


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


def analyse(video: Path, cache: Path, af, policy, selected, m3, voice) -> dict:
    from awc.coach.live import _decide_on_set, _risk_from_kinematics
    from awc.features.rep_kinematics import compute_set_kinematics
    from awc.features.reps import count_reps
    from awc.features.skeleton import normalize
    from awc.models.m2_gym import check_set

    exercise, effort = parse(video.stem)
    pose = pose_for(video, cache)
    good = np.isfinite(pose).all(axis=(1, 2))
    row = {"clip": video.name, "exercise": exercise, "effort": effort,
           "seconds": round(len(pose) / 30, 1), "pose_pct": round(float(good.mean()), 3)}
    row["m1"] = af._m1_label(pose)
    pose_n = normalize(pose[good])
    counted, bounds = count_reps(pose_n, exercise=exercise)
    row["counted"] = int(counted)
    form = check_set(exercise, pose_n)
    if form is None:
        row["m2"], row["p_correct"] = "not covered", None
    else:
        row["p_correct"] = None if form.get("p_correct") is None else round(float(form["p_correct"]), 2)
        row["m2"] = form["verdict"]
    kin, _ = compute_set_kinematics(pose_n, bounds, exercise) if bounds else ([], None)
    mcv = np.array([k.get("mcv", np.nan) for k in kin], dtype=float)
    dur = np.array([(e - s) / 30 for s, e in bounds], dtype=float) if bounds else np.array([])
    vl = np.array([k.get("vl_v2", np.nan) for k in kin], dtype=float)
    risk = np.array([_risk_from_kinematics(kin, i, selected=selected) for i in range(len(kin))], dtype=float)
    row["rep_s_median"] = None if not len(dur) else round(float(np.median(dur)), 2)
    row["mcv_median"] = None if not np.isfinite(mcv).any() else round(float(np.nanmedian(mcv)), 3)
    row["vl_last"] = None if not np.isfinite(vl).any() else round(float(vl[np.isfinite(vl)][-1]), 3)
    row["risk_max"] = None if not len(risk) else round(float(np.nanmax(risk)), 3)
    msgs, _lat = _decide_on_set(pose_n, exercise, m3, policy, voice, selected=selected) if bounds else ([], [])
    slow = [m["rep"] for m in msgs if "slow" in (m.get("msg") or "").lower()]
    stop = [m["rep"] for m in msgs if "stop" in (m.get("msg") or "").lower()]
    row["first_slow_rep"] = (slow[0] + 1) if slow else None
    row["first_stop_rep"] = (stop[0] + 1) if stop else None
    row["vl_series"] = [None if not np.isfinite(v) else round(float(v), 3) for v in vl]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data" / "raw" / "external" / "ai_gym_video"))
    args = ap.parse_args()
    root = Path(args.root)
    cache = Path("C:/awc_tmp/external/ai_gym_video/_pose")
    cache.mkdir(parents=True, exist_ok=True)

    af = _after_session()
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
    m2.OWN_LIVE_DIR = cache.parent / "_m2_state"
    m2.OWN_LIVE_DIR.mkdir(exist_ok=True)

    videos = sorted(root.glob("*.mp4"))
    rows = []
    for k, v in enumerate(videos, 1):
        print(f"[{k}/{len(videos)}] {v.name}", flush=True)
        try:
            rows.append(analyse(v, cache, af, policy, selected, m3, voice))
        except Exception as exc:  # noqa: BLE001
            print(f"  failed: {exc}", flush=True)
            rows.append({"clip": v.name, "error": str(exc)})

    ok = [r for r in rows if "error" not in r]
    metrics = {"n_clips": len(rows), "n_ok": len(ok),
               "m1_right": sum(r["m1"] == r["exercise"] for r in ok),
               "clips_with_stop": sum(r["first_stop_rep"] is not None for r in ok),
               "clips_with_slow": sum(r["first_slow_rep"] is not None for r in ok),
               "rows": rows}
    run_dir = ROOT / "experiments" / f"{date.today():%Y%m%d}_ai_gym_clips"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    write_report(metrics)
    print(json.dumps({k: v for k, v in metrics.items() if k != "rows"}, indent=2))


def write_report(m):
    ok = [r for r in m["rows"] if "error" not in r]
    f = lambda v, p=2: "—" if v is None else f"{v:.{p}f}"
    L = [
        "# Models 1–3 + coach on the AI-generated gym clips",
        "",
        f"Date {date.today():%Y-%m-%d}. Data: 18 clips in `data/raw/external/ai_gym_video/` (AI-generated, 720p, 24 fps, 5–8 s). "
        "Generated by `python scripts/analysis/ai_gym_clips.py`; numbers in `experiments/*_ai_gym_clips/metrics.json`. **Test only.**",
        "",
        "**Caveat.** These videos are synthetic. The effort in the file name (easy / medium / near failure) is what the generator was asked for, "
        "not measured fatigue, and there are no true rep counts. They test whether the models read the movement; they are not evidence about real fatigue.",
        "",
        "## Summary",
        "",
        f"- Model 1 recognised the exercise: **{m['m1_right']}/{m['n_ok']}**",
        f"- Coach: *Slow down* on {m['clips_with_slow']}/{m['n_ok']} clips, *Stop* on {m['clips_with_stop']}/{m['n_ok']}",
        "",
        "## Per clip",
        "",
        "| Clip | Exercise | Effort asked | Pose found | Model 1 | Reps counted | Rep time (s) | Model 2 | Speed loss, last rep | Coach |",
        "|---|---|---|---:|---|---:|---:|---|---:|---|",
    ]
    for r in ok:
        coach = "Stop @%d" % r["first_stop_rep"] if r["first_stop_rep"] else ("Slow @%d" % r["first_slow_rep"] if r["first_slow_rep"] else "keep going")
        m2 = r["m2"] if r["p_correct"] is None else f"{r['m2']} ({r['p_correct']:.2f})"
        L.append(f"| {r['clip']} | {r['exercise']} | {r['effort'] or '—'} | {r['pose_pct']:.0%} | "
                 f"{'✓' if r['m1'] == r['exercise'] else '✗ ' + r['m1']} | {r['counted']} | {f(r['rep_s_median'])} | {m2} | {f(r['vl_last'])} | {coach} |")
    for r in m["rows"]:
        if "error" in r:
            L.append(f"| {r['clip']} | failed: {r['error']} |")
    (ROOT / "reports" / "ai_gym_clips.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
