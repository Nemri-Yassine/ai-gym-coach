"""Models 1-3 on six public 10 s clips: the same exercise filmed with correct and with wrong form.

    python scripts/eval_test_clips.py                 # uses cached pose when present
    python scripts/eval_test_clips.py --force-pose    # rerun MediaPipe

Clips: data/raw/test_clips/*.mp4 (curls, push-ups, squats x correct / wrong), labels in
data/test_clips_labels.csv (reps counted by eye at 0.5 s steps, so +-1).

What it measures
- Model 1: exercise vote per clip for every pose-only checkpoint present, reps counted.
- Model 2 v2 (ensemble): mean P(correct) per clip, absolute verdict, and the pair test
  (is the wrong clip scored lower than the correct one of the same exercise?).
- Tempo control for Model 2: in every pair the wrong clip is about twice as fast. Both clips
  are resampled to the same rep rate and scored again. If the ranking holds, Model 2 reacts to
  the movement, not only to speed.
- Model 3: per-rep velocity loss (vl_v2). Ten seconds hold 2-6 reps, so no fatigue is expected:
  this only shows the rule stays quiet (no false "stop").

Output: experiments/<date>_test_clips/{config,metrics}.json and reports/test_clips.md.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter

import numpy as np
import torch

from awc.config import (
    MMFIT_CLASSES,
    MODELS,
    REPORTS,
    TEST_CLIPS_DIR,
    TEST_CLIPS_INTERIM,
    TEST_CLIPS_LABELS,
    VIDEO_FPS,
)
from awc.features.skeleton import normalize
from awc.training.tracking import new_run, save_metrics

WINDOW, HOP = 90, 45
NA = MMFIT_CLASSES.index("non_activity")
M1_CHECKPOINTS = (
    "m1_transformer_pose", "m1_cnn_pose", "m1_lstm_pose",
    "m1_transformer_pose_aug", "m1_transformer_pose_aug_s43", "m1_cnn_pose_aug",
)
STOP_VL = 0.20  # coach rule threshold (models/m3v2_selected.json)


def load_labels(path=TEST_CLIPS_LABELS):
    with open(path, newline="", encoding="utf-8") as fh:
        return {r["clip"]: r for r in csv.DictReader(fh)}


def clip_pose(name: str, force=False):
    from awc.features.pose_video import extract_pose

    TEST_CLIPS_INTERIM.mkdir(parents=True, exist_ok=True)
    cache = TEST_CLIPS_INTERIM / f"{name}.npz"
    if cache.is_file() and not force:
        z = np.load(cache)
        return z["pose"], {"pct_detected": float(z["pct_detected"]), "mean_visibility": float(z["mean_vis"])}
    pose, _fps, _n, qa = extract_pose(TEST_CLIPS_DIR / f"{name}.mp4", return_qa=True)
    np.savez(cache, pose=pose, pct_detected=qa["pct_detected"], mean_vis=qa["mean_visibility"])
    return pose, qa


def windows(pose):
    out = [normalize(pose[s:s + WINDOW]).reshape(WINDOW, 36)
           for s in range(0, len(pose) - WINDOW + 1, HOP) if np.isfinite(pose[s:s + WINDOW]).all()]
    return np.asarray(out, dtype=np.float32).reshape(-1, WINDOW, 36)


def load_m1(name):
    from awc.models.m1_recognition import M1Model

    path = MODELS / f"{name}.pt"
    if not path.is_file():
        return None
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck["inputs"] != "pose":
        return None
    m = M1Model(ck["arch"], ck["inputs"])
    m.load_state_dict(ck["state_dict"])
    return m.eval()


def vote(probs):
    """Same rule as the station: majority of non-rest windows; all rest -> non_activity."""
    preds = probs.argmax(1)
    active = [int(p) for p in preds if p != NA]
    pool = active or [int(p) for p in preds]
    return MMFIT_CLASSES[Counter(pool).most_common(1)[0][0]]


def stretch(pose, factor):
    """Resample a (T, 18, 2) sequence to round(T * factor) frames (factor > 1 = slower)."""
    t = len(pose)
    n = max(2, int(round(t * factor)))
    src = np.linspace(0, t - 1, n)
    flat = pose.reshape(t, -1)
    out = np.stack([np.interp(src, np.arange(t), flat[:, k]) for k in range(flat.shape[1])], axis=1)
    return out.reshape(n, 18, 2).astype(np.float32)


def m2_score(exercise, pose_n):
    from awc.features.form_windows import set_windows
    from awc.models import m2_gym

    pack = m2_gym.load_model()
    w = set_windows(pose_n)
    if pack is None or not len(w) or exercise not in pack["plain"]:
        return None, []
    p = m2_gym.ensemble_proba(pack, exercise, w)
    return float(p.mean()), [round(float(v), 3) for v in p]


def m2_verdict(p):
    from awc.models.m2_gym import BAD_BELOW, GOOD_ABOVE

    if p is None:
        return "—"
    return "good" if p >= GOOD_ABOVE else ("check form" if p < BAD_BELOW else "unsure")


def run(force_pose=False):
    from awc.features.rep_kinematics import compute_set_kinematics
    from awc.features.reps import count_reps

    labels = load_labels()
    models = {n: m for n in M1_CHECKPOINTS if (m := load_m1(n)) is not None}
    run_dir = new_run("test_clips", {"clips": sorted(labels), "m1_checkpoints": list(models),
                                     "labels": str(TEST_CLIPS_LABELS.name)})
    per_clip = {}
    for name, lab in sorted(labels.items()):
        pose, qa = clip_pose(name, force_pose)
        fin = pose[np.isfinite(pose).all(axis=(1, 2))]
        ex = lab["exercise"]
        x = windows(fin)
        m1 = {}
        for mname, model in models.items():
            with torch.no_grad():
                pr = torch.softmax(model(torch.from_numpy(x)), 1).numpy()
            m1[mname] = {"vote": vote(pr), "correct": vote(pr) == ex,
                         "share_rest_windows": round(float((pr.argmax(1) == NA).mean()), 2),
                         "window_votes": [MMFIT_CLASSES[i] for i in pr.argmax(1)]}
        pn = normalize(fin)
        n_reps, bounds = count_reps(pn, exercise=ex)
        kin = compute_set_kinematics(pn, bounds, ex)[0] if n_reps and bounds else []
        vl = [float(k["vl_v2"]) for k in kin if not k.get("rep_flagged") and np.isfinite(k.get("vl_v2", np.nan))]
        p2, pw = m2_score(ex, pn)
        per_clip[name] = {
            "exercise": ex, "form": lab["form"], "reps_truth": int(lab["reps_truth"]),
            "pct_detected": round(float(qa["pct_detected"]), 3),
            "mean_visibility": round(float(qa["mean_visibility"]), 3),
            "m1": m1, "reps_counted": int(n_reps),
            "reps_abs_err": abs(int(n_reps) - int(lab["reps_truth"])),
            "m2_p_correct": None if p2 is None else round(p2, 3), "m2_windows": pw,
            "m2_verdict": m2_verdict(p2),
            "m2_verdict_right": (m2_verdict(p2) == "good") == (lab["form"] == "correct")
            if m2_verdict(p2) != "unsure" else None,
            "vl_v2": [round(v, 3) for v in vl],
            "m3_rule_stop": bool(len(vl) >= 3 and max(vl[2:], default=0) >= STOP_VL),
            "_pose_n": pn,
        }

    # Model 2 pair test, raw and tempo-matched.
    pairs = {}
    for ex in sorted({c["exercise"] for c in per_clip.values()}):
        good = next(k for k, c in per_clip.items() if c["exercise"] == ex and c["form"] == "correct")
        bad = next(k for k, c in per_clip.items() if c["exercise"] == ex and c["form"] == "wrong")
        g, b = per_clip[good], per_clip[bad]
        rate_g = g["reps_truth"] / (len(g["_pose_n"]) / VIDEO_FPS)
        rate_b = b["reps_truth"] / (len(b["_pose_n"]) / VIDEO_FPS)
        # Slow the faster clip down / speed the slower one up so both have the same rep rate.
        mid = np.sqrt(rate_g * rate_b)
        pg_t, _ = m2_score(ex, stretch(g["_pose_n"], rate_g / mid))
        pb_t, _ = m2_score(ex, stretch(b["_pose_n"], rate_b / mid))
        pairs[ex] = {
            "rate_correct_reps_per_s": round(rate_g, 3), "rate_wrong_reps_per_s": round(rate_b, 3),
            "p_correct_raw": [g["m2_p_correct"], b["m2_p_correct"]],
            "ranked_right_raw": bool(g["m2_p_correct"] > b["m2_p_correct"]),
            "p_correct_tempo_matched": [round(pg_t, 3), round(pb_t, 3)],
            "ranked_right_tempo_matched": bool(pg_t > pb_t),
        }
    for c in per_clip.values():
        c.pop("_pose_n")

    m1_summary = {m: sum(c["m1"][m]["correct"] for c in per_clip.values() if m in c["m1"]) for m in models}
    metrics = {
        "n_clips": len(per_clip),
        "m1_clips_right": m1_summary,
        "reps_exact": sum(c["reps_abs_err"] == 0 for c in per_clip.values()),
        "reps_within_1": sum(c["reps_abs_err"] <= 1 for c in per_clip.values()),
        "reps_mae": round(float(np.mean([c["reps_abs_err"] for c in per_clip.values()])), 2),
        "m2_pairs_ranked_right_raw": sum(p["ranked_right_raw"] for p in pairs.values()),
        "m2_pairs_ranked_right_tempo_matched": sum(p["ranked_right_tempo_matched"] for p in pairs.values()),
        "m2_absolute_right": sum(c["m2_verdict_right"] is True for c in per_clip.values()),
        "m2_absolute_unsure": sum(c["m2_verdict_right"] is None for c in per_clip.values()),
        "m3_false_stops": sum(c["m3_rule_stop"] for c in per_clip.values()),
        "pairs": pairs,
        "clips": per_clip,
    }
    save_metrics(run_dir, metrics)
    write_report(metrics, run_dir)
    print(f"RUN_DIR={run_dir}")
    return metrics


def write_report(m, run_dir):
    clips, pairs = m["clips"], m["pairs"]
    models = list(m["m1_clips_right"])
    short = {"bicep_curls": "curls", "pushups": "push-ups", "squats": "squats", "situps": "sit-ups",
             "tricep_extensions": "triceps ext.", "non_activity": "no exercise",
             "dumbbell_rows": "rows", "lunges": "lunges", "jumping_jacks": "jumping jacks",
             "dumbbell_shoulder_press": "shoulder press", "lateral_shoulder_raises": "lateral raises"}
    L = ["# Test clips · Models 1–3 on correct vs wrong form",
         "",
         f"Generated by `python scripts/eval_test_clips.py` · numbers in `{run_dir.relative_to(REPORTS.parent).as_posix()}/metrics.json`.",
         "",
         "Six public 10-second clips (1280×720, 24 fps): bicep curls, push-ups and squats, each once with correct and once "
         "with wrong form. Labels and reps (counted by eye, ±1) in `data/test_clips_labels.csv`. MediaPipe found the body "
         "in every frame. **n = 6: this is a qualitative check on new people and new cameras, not a benchmark.**",
         "",
         "## Model 1 · which exercise",
         "",
         "| Clip | " + " | ".join(models) + " |",
         "|---|" + "---|" * len(models)]
    for k, c in clips.items():
        cells = [("✓ " if c["m1"][n]["correct"] else "✗ ") + short.get(c["m1"][n]["vote"], c["m1"][n]["vote"])
                 for n in models]
        L.append(f"| {k} | " + " | ".join(cells) + " |")
    L.append("| **clips right** | " + " | ".join(f"**{m['m1_clips_right'][n]}/6**" for n in models) + " |")
    L += ["", "## Rep counting", "", "| Clip | Truth (eye) | Counted | |", "|---|---:|---:|---|"]
    for k, c in clips.items():
        err = c["reps_abs_err"]
        L.append(f"| {k} | {c['reps_truth']} | {c['reps_counted']} | {'exact' if err == 0 else f'off by {err}'} |")
    L.append(f"\nExact {m['reps_exact']}/6, within ±1 {m['reps_within_1']}/6, MAE {m['reps_mae']}.")
    L += ["", "## Model 2 · form (ensemble RF + boosting + temporal CNN)", "",
          "| Clip | Form | P(correct) | Verdict | Right? |", "|---|---|---:|---|---|"]
    for k, c in clips.items():
        right = {True: "✓", False: "✗", None: "unsure"}[c["m2_verdict_right"]]
        L.append(f"| {k} | {c['form']} | {c['m2_p_correct']} | {c['m2_verdict']} | {right} |")
    L += ["", "**Pair test** (the app's relative verdict): is the wrong clip scored below the correct clip of the same exercise? "
          "**Tempo control:** in every pair the wrong clip is faster, so both clips are resampled to the same rep rate and scored again.",
          "", "| Exercise | Reps/s correct · wrong | P(correct) raw: correct · wrong | Right? | Tempo-matched: correct · wrong | Right? |",
          "|---|---|---|---|---|---|"]
    for ex, p in pairs.items():
        L.append(f"| {short.get(ex, ex)} | {p['rate_correct_reps_per_s']} · {p['rate_wrong_reps_per_s']} | "
                 f"{p['p_correct_raw'][0]} · {p['p_correct_raw'][1]} | {'✓' if p['ranked_right_raw'] else '✗'} | "
                 f"{p['p_correct_tempo_matched'][0]} · {p['p_correct_tempo_matched'][1]} | "
                 f"{'✓' if p['ranked_right_tempo_matched'] else '✗'} |")
    L.append(f"\nPairs ranked right: raw **{m['m2_pairs_ranked_right_raw']}/3**, tempo-matched "
             f"**{m['m2_pairs_ranked_right_tempo_matched']}/3**. Absolute verdict right on {m['m2_absolute_right']}/6 "
             f"({m['m2_absolute_unsure']} unsure).")
    L += ["", "## Model 3 · velocity-loss rule", "",
          f"Per-rep `vl_v2` from reps 3 on, stop when ≥ {STOP_VL}. False stops on these clips: **{m['m3_false_stops']}/6**. "
          "Ten seconds hold 2–6 reps, so no fatigue is expected; this only checks the rule stays quiet on short, fresh sets.", ""]
    for k, c in clips.items():
        L.append(f"- {k}: vl_v2 = {c['vl_v2']}")
    (REPORTS / "test_clips.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--force-pose", action="store_true")
    run(p.parse_args(argv).force_pose)


if __name__ == "__main__":
    main()
