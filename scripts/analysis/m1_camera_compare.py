"""Model 1 on real cameras: plain vs camera-augmented checkpoints, same data, same rules.

    python scripts/analysis/m1_camera_compare.py

Scores every pose-only checkpoint present on
  (a) MM-Fit test_unseen, dataset pose (from each run's metrics.json),
  (b) MM-Fit w20 RGB video through MediaPipe (window macro-F1; the only video with sync >= 70 %),
  (c) our own phone sets (eval sets of data/own_manifest.csv): set accuracy + Wilson 95 % CI,
      set macro-F1, window accuracy,
  (d) the six public test clips (set vote right).
Nothing is tuned on any of these. Writes experiments/<date>_m1_camera/ and reports/m1_camera.md.
"""
from __future__ import annotations

import importlib.util
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from awc.config import EXPERIMENTS, INTERIM, MMFIT_CLASSES, MODELS, OWN_MANIFEST, REPORTS, ROOT
from awc.evaluation.metrics import macro_f1
from awc.features.skeleton import normalize
from awc.training.tracking import new_run, save_metrics

WINDOW, HOP = 90, 45
NA = MMFIT_CLASSES.index("non_activity")
PAIRS = [  # (plain, augmented runs)
    ("m1_transformer_pose", ["m1_transformer_pose_aug", "m1_transformer_pose_aug_s43"]),
    ("m1_cnn_pose", ["m1_cnn_pose_aug"]),
]


def _script(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


own = _script("eval_own_recordings", "scripts/eval_own_recordings.py")
clips = _script("eval_test_clips", "scripts/eval_test_clips.py")


def load(name):
    path = MODELS / f"{name}.pt"
    if not path.is_file():
        return None
    ck = torch.load(path, map_location="cpu", weights_only=False)
    from awc.models.m1_recognition import M1Model

    m = M1Model(ck["arch"], ck["inputs"])
    m.load_state_dict(ck["state_dict"])
    return m.eval()


def proba(model, x):
    if not len(x):
        return np.zeros((0, len(MMFIT_CLASSES)), dtype=np.float32)
    out = []
    with torch.no_grad():
        for i in range(0, len(x), 512):
            out.append(torch.softmax(model(torch.from_numpy(x[i:i + 512])), 1).numpy())
    return np.concatenate(out)


def predict(model, x):
    return proba(model, x).argmax(1)


FALLBACK_GRID = (None, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)


def mmfit_val_segments():
    """MM-Fit val windows grouped into runs of one label (a set, or a rest period) per session."""
    z = np.load(ROOT / "data" / "processed" / "m1_windows.npz", allow_pickle=True)
    idx = np.flatnonzero(z["split"] == "val")
    idx = idx[np.lexsort((z["start_frame"][idx], z["session"][idx]))]
    segs, cur = [], [idx[0]]
    for a, b in zip(idx[:-1], idx[1:]):
        if z["session"][a] == z["session"][b] and z["y"][a] == z["y"][b]:
            cur.append(b)
        else:
            segs.append(cur)
            cur = [b]
    segs.append(cur)
    return z["X_pose"], z["y"], segs


def choose_fallback(model, val):
    """Threshold for the non_activity fallback that maximises MM-Fit val segment accuracy."""
    X, y, segs = val
    probs = [proba(model, np.asarray(X[s], np.float32)) for s in segs]
    truth = [int(y[s[0]]) for s in segs]
    best = None
    for t in FALLBACK_GRID:
        acc = float(np.mean([vote(p, t) == y_ for p, y_ in zip(probs, truth)]))
        if best is None or acc > best[1] + 1e-9:
            best = (t, acc)
    base = float(np.mean([vote(p, None) == y_ for p, y_ in zip(probs, truth)]))
    return {"threshold": best[0], "val_segment_acc": round(best[1], 4), "val_segment_acc_no_fallback": round(base, 4),
            "n_val_segments": len(segs)}


def mmfit_unseen(name):
    runs = sorted(EXPERIMENTS.glob(f"*_{name}"))
    runs = [r for r in runs if (r / "metrics.json").is_file()]
    if not runs:
        return None
    m = json.loads((runs[-1] / "metrics.json").read_text(encoding="utf-8"))
    return {"macro_f1": m.get("macro_f1_unseen"), "accuracy": m.get("accuracy_unseen"), "run": runs[-1].name}


def w20_windows():
    df = pd.read_parquet(INTERIM / "mmfit_video" / "w20.parquet").sort_values("frame")
    pose = np.stack([df[[f"x{i}" for i in range(18)]].to_numpy(float),
                     df[[f"y{i}" for i in range(18)]].to_numpy(float)], axis=-1)
    lab = df["exercise"].to_numpy()
    xs, ys = [], []
    for s in range(0, len(pose) - WINDOW + 1, HOP):
        w = pose[s:s + WINDOW]
        if np.isfinite(w).all() and lab[s + WINDOW // 2] in MMFIT_CLASSES:
            xs.append(normalize(w).reshape(WINDOW, 36))
            ys.append(MMFIT_CLASSES.index(lab[s + WINDOW // 2]))
    return np.asarray(xs, np.float32), np.asarray(ys)


def own_sets():
    rows = pd.read_csv(OWN_MANIFEST).to_dict("records")
    out = []
    for r in rows:
        if r.get("use") != "eval":
            continue
        try:
            pose, _ = own.load_set_pose(r)
        except FileNotFoundError:
            continue
        a, b = own.activity_span(pose)
        out.append((f"{r['person']}/{r['session_folder']}/set{int(r['set']):02d}", r["exercise"],
                    own.windows(pose, a, b)))
    return out


def vote(probs, fallback=None):
    """Station rule (majority of non-rest windows). When every window is rest and `fallback` is set,
    take the best exercise class if its mean probability reaches the threshold (plan step B3)."""
    if not len(probs):
        return NA
    preds = probs.argmax(1)
    active = [int(p) for p in preds if p != NA]
    if active:
        return Counter(active).most_common(1)[0][0]
    if fallback is not None:
        mean = probs.mean(0).copy()
        mean[NA] = -1
        if mean.max() >= fallback:
            return int(mean.argmax())
    return NA


def evaluate(name, model, w20, sets, clip_x, val):
    res = {"mmfit_unseen": mmfit_unseen(name), "fallback": choose_fallback(model, val)}
    fb = res["fallback"]["threshold"]
    xw, yw = w20
    res["w20_mediapipe_window_macro_f1"] = round(float(macro_f1(yw, predict(model, xw))), 4)
    yt, yp, yf, wy, wp, per_set = [], [], [], [], [], {}
    for key, ex, x in sets:
        pr = proba(model, x)
        y = MMFIT_CLASSES.index(ex)
        v, v_fb = vote(pr, None), vote(pr, fb)
        yt.append(y), yp.append(v), yf.append(v_fb)
        wy += [y] * len(pr)
        wp += list(pr.argmax(1))
        per_set[key] = {"truth": ex, "vote": MMFIT_CLASSES[v], "vote_fallback": MMFIT_CLASSES[v_fb]}
    k, n = int(np.sum(np.array(yt) == np.array(yp))), len(yt)
    lo, hi = own.wilson_ci(k, n)
    res["own"] = {"set_right": k, "sets": n, "set_acc": round(k / n, 3), "wilson95": [round(lo, 2), round(hi, 2)],
                  "set_macro_f1": round(float(macro_f1(np.array(yt), np.array(yp))), 3),
                  "window_acc": round(float(np.mean(np.array(wy) == np.array(wp))), 3), "per_set": per_set}
    kf = int(np.sum(np.array(yt) == np.array(yf)))
    lo, hi = own.wilson_ci(kf, n)
    res["own"].update({"set_right_fallback": kf, "set_acc_fallback": round(kf / n, 3),
                       "wilson95_fallback": [round(lo, 2), round(hi, 2)],
                       "set_macro_f1_fallback": round(float(macro_f1(np.array(yt), np.array(yf))), 3)})
    right = right_fb = 0
    for cname, (ex, x) in clip_x.items():
        pr = proba(model, x)
        right += MMFIT_CLASSES[vote(pr)] == ex
        right_fb += MMFIT_CLASSES[vote(pr, fb)] == ex
    res["clips_right"], res["clips_right_fallback"] = int(right), int(right_fb)
    return res


def main():
    names = [n for plain, augs in PAIRS for n in [plain, *augs] if (MODELS / f"{n}.pt").is_file()]
    run_dir = new_run("m1_camera", {"checkpoints": names})
    w20, sets = w20_windows(), own_sets()
    labels = clips.load_labels()
    clip_x = {}
    for cname, lab in labels.items():
        pose, _ = clips.clip_pose(cname)
        clip_x[cname] = (lab["exercise"], clips.windows(pose[np.isfinite(pose).all(axis=(1, 2))]))
    val = mmfit_val_segments()
    results = {n: evaluate(n, load(n), w20, sets, clip_x, val) for n in names}
    save_metrics(run_dir, {"results": results, "n_own_sets": len(sets), "n_w20_windows": int(len(w20[1]))})

    L = ["# Model 1 on real cameras · plain vs camera-augmented training", "",
         f"Generated by `python scripts/analysis/m1_camera_compare.py` · numbers in `experiments/{run_dir.name}/metrics.json`.", "",
         "**What changed.** Training only: every MM-Fit window is randomly transformed the way a phone camera changes the "
         "skeleton (`src/awc/features/augment.py`): camera turned up to ~70° to the side (x squeezed), mirrored, rolled "
         "±12°, scaled ±15 %, pose-estimator noise, a few badly placed joints, tempo ×0.8–1.25; 20 % of windows stay clean. "
         "Same data, same split, same architecture, same early stopping. Nothing is tuned on the test sets below.", "",
         f"Own sets: {len(sets)} eval sets, 2 people. w20: {len(w20[1])} MediaPipe windows. Clips: 6 public 10 s clips.", "",
         "| Checkpoint | MM-Fit unseen macro-F1 (dataset pose) | w20 MediaPipe window macro-F1 | Own set acc [95 % CI] | Own set macro-F1 | Own window acc | Test clips | Fallback thr. (val) | Own set acc + fallback [95 % CI] | Own macro-F1 + fallback | Clips + fallback |",
         "|---|---:|---:|---|---:|---:|---:|---:|---|---:|---:|"]
    for n, r in results.items():
        mu = r["mmfit_unseen"] or {}
        o = r["own"]
        L.append(f"| {n} | {mu.get('macro_f1', '—')} | {r['w20_mediapipe_window_macro_f1']} | "
                 f"{o['set_right']}/{o['sets']} = {o['set_acc']} [{o['wilson95'][0]}, {o['wilson95'][1]}] | "
                 f"{o['set_macro_f1']} | {o['window_acc']} | {r['clips_right']}/6 | {r['fallback']['threshold']} | "
                 f"{o['set_right_fallback']}/{o['sets']} = {o['set_acc_fallback']} [{o['wilson95_fallback'][0]}, {o['wilson95_fallback'][1]}] | "
                 f"{o['set_macro_f1_fallback']} | {r['clips_right_fallback']}/6 |")
    L += ["", "**Fallback (step B3).** When every window of a set is `non_activity`, the vote takes the best exercise class "
          "if its mean probability reaches a threshold. The threshold is chosen per checkpoint on MM-Fit **val** segments "
          "(sets and rest periods, so it is punished for turning rest into an exercise); `None` = the fallback did not help on val."]
    L += ["", "## Own sets, per set (vote with the val-chosen fallback)", "", "| Set | Truth | " + " | ".join(names) + " |",
          "|---|---|" + "---|" * len(names)]
    for key, ex, _ in sets:
        cells = []
        for n in names:
            v = results[n]["own"]["per_set"][key]["vote_fallback"]
            cells.append(("✓ " if v == ex else "✗ ") + v)
        L.append(f"| {key} | {ex} | " + " | ".join(cells) + " |")
    (REPORTS / "m1_camera.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {REPORTS / 'm1_camera.md'}  RUN_DIR={run_dir}")


if __name__ == "__main__":
    main()
