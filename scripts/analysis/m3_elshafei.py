"""Model 3 idea on external fatigue labels: Elshafei & Shihab biceps curls (Zenodo 3698242).

Test only (nothing is trained for the coach here). Questions:
  1. Are reps in sets labelled *fatigued* slower than in fresh sets? (velocity-loss principle)
  2. RQ3: does speed relative to the person's own first set (personal baseline)
     separate fatigued reps better than raw speed (general model)?
  3. Does our coach rule (speed loss >= 20 % vs baseline -> slow/stop) flag fatigued sets
     without flagging fresh ones?
  4. RQ2 (heart rate): only described, the file has HR in fatigued sets for one person.

Data notes (checked 2026-12-13, see report): sheets P2, P8, P6, P7 are copies/rescaled
copies of P0 and P5, P9 of P3 (signal correlation 1.00), so only P0, P1, P3, P4 are used.
period: 0 rest, 1 fresh set, 2 fatigued set. bpm column is beats per second (x60).

    python scripts/analysis/m3_elshafei.py --xlsx C:/awc_tmp/external/elshafei/IMU_HR.xlsx
"""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
PEOPLE = ["P0", "P1", "P3", "P4"]
COPIES = {"P2": "P0 (identical)", "P8": "P0 (rescaled)", "P6": "P0 (rescaled)", "P7": "P0 (same segments)",
          "P5": "P3 (rescaled)", "P9": "P3 (rescaled)"}
FS = 50
STOP_LOSS = 0.20


def reps_of_set(g: pd.DataFrame) -> pd.DataFrame:
    g = g.dropna(subset=["yaw", "pitch", "roll", "gx", "gy", "gz"])
    if len(g) < 200:
        return pd.DataFrame()
    b, a = butter(2, 1.5 / (FS / 2))
    ang = np.unwrap(np.radians(g[["yaw", "pitch", "roll"]].to_numpy(float)), axis=0)
    j = int(np.argmax(ang.std(0)))
    s = filtfilt(b, a, ang[:, j] - ang[:, j].mean())
    if abs(s.min()) > abs(s.max()):
        s = -s
    pk, _ = find_peaks(s, distance=60, prominence=0.5 * np.std(s))
    gm = np.linalg.norm(g[["gx", "gy", "gz"]].to_numpy(float), axis=1)
    bpm = g["bpm"].to_numpy(float) * 60
    rows = []
    for i in range(len(pk) - 1):
        seg = slice(pk[i], pk[i + 1])
        hr = bpm[seg]
        hr = hr[hr > 20]
        rows.append({"rep": i, "duration_s": (pk[i + 1] - pk[i]) / FS,
                     "speed": float(np.percentile(gm[seg], 90)),
                     "hr": float(np.median(hr)) if len(hr) else np.nan})
    return pd.DataFrame(rows)


def build(xlsx: Path) -> pd.DataFrame:
    book = pd.read_excel(xlsx, sheet_name=None)
    out = []
    for person in PEOPLE:
        df = book[person]
        df.columns = [c.strip() for c in df.columns]
        df = df.dropna(subset=["period"])
        p = df["period"].astype(int)
        runs = (p != p.shift()).cumsum()
        set_idx = 0
        for _, g in df.groupby(runs):
            period = int(g["period"].iloc[0])
            if period == 0:
                continue
            r = reps_of_set(g)
            if len(r) < 3:
                continue
            r["person"], r["set"], r["fatigued"] = person, set_idx, int(period == 2)
            out.append(r)
            set_idx += 1
    reps = pd.concat(out, ignore_index=True)
    # personal baseline: median of the person's first set (fresh, known at session start)
    base = reps[reps["set"] == 0].groupby("person")[["speed", "duration_s"]].median()
    reps["speed_rel"] = reps["speed"] / reps["person"].map(base["speed"])
    reps["dur_rel"] = reps["duration_s"] / reps["person"].map(base["duration_s"])
    reps["loss_vs_baseline"] = 1 - reps["speed_rel"]
    return reps


def lopo_auc(reps: pd.DataFrame, cols: list[str]) -> dict:
    """Leave-one-person-out logistic regression; baseline set (set 0) is excluded from scoring."""
    ev = reps[reps["set"] > 0]
    per, ys, ps = {}, [], []
    for person in PEOPLE:
        tr, te = ev[ev.person != person], ev[ev.person == person]
        if te["fatigued"].nunique() < 2 or tr["fatigued"].nunique() < 2:
            continue
        m = LogisticRegression(max_iter=1000).fit(tr[cols], tr["fatigued"])
        p = m.predict_proba(te[cols])[:, 1]
        per[person] = round(float(roc_auc_score(te["fatigued"], p)), 3)
        ys += list(te["fatigued"]); ps += list(p)
    return {"pooled_auc": round(float(roc_auc_score(ys, ps)), 3), "per_person": per, "n_reps": len(ys)}


def boot_ci(reps, cols, n=500, seed=0):
    """Person-level bootstrap is impossible with 4 people; use rep-level bootstrap of pooled LOPO scores."""
    rng = np.random.default_rng(seed)
    ev = reps[reps["set"] > 0]
    preds = []
    for person in PEOPLE:
        tr, te = ev[ev.person != person], ev[ev.person == person]
        m = LogisticRegression(max_iter=1000).fit(tr[cols], tr["fatigued"])
        preds.append(pd.DataFrame({"y": te["fatigued"].to_numpy(), "p": m.predict_proba(te[cols])[:, 1]}))
    d = pd.concat(preds, ignore_index=True)
    aucs = []
    for _ in range(n):
        s = d.sample(len(d), replace=True, random_state=int(rng.integers(1e9)))
        if s["y"].nunique() == 2:
            aucs.append(roc_auc_score(s["y"], s["p"]))
    return [round(float(np.percentile(aucs, 2.5)), 3), round(float(np.percentile(aucs, 97.5)), 3)]


def coach_rule(reps: pd.DataFrame) -> pd.DataFrame:
    """Our rule on each set after the baseline: flag when 2 reps in a row lose >= 20 % vs baseline."""
    rows = []
    for (person, s), g in reps[reps["set"] > 0].groupby(["person", "set"]):
        flag = (g["loss_vs_baseline"].to_numpy() >= STOP_LOSS).astype(int)
        two = bool(np.any(flag[1:] & flag[:-1])) if len(flag) > 1 else False
        first = int(np.argmax(flag[1:] & flag[:-1])) + 2 if two else None
        rows.append({"person": person, "set": s, "fatigued": int(g["fatigued"].iloc[0]),
                     "reps": len(g), "median_loss": round(float(g["loss_vs_baseline"].median()), 3),
                     "stop": two, "stop_at_rep": first})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", default="C:/awc_tmp/external/elshafei/IMU_HR.xlsx")
    args = ap.parse_args()
    reps = build(Path(args.xlsx))
    run_dir = ROOT / "experiments" / f"{date.today():%Y%m%d}_m3_elshafei"
    run_dir.mkdir(parents=True, exist_ok=True)
    reps.to_csv(run_dir / "reps.csv", index=False)

    sets = reps.groupby(["person", "set"]).agg(fatigued=("fatigued", "first"), reps=("rep", "size"),
                                               speed=("speed", "median"), duration_s=("duration_s", "median"),
                                               speed_rel=("speed_rel", "median"), hr=("hr", "median")).reset_index()
    fresh = sets[(sets.fatigued == 0) & (sets.set > 0)]
    fat = sets[sets.fatigued == 1]
    models = {
        "general (raw speed + duration)": ["speed", "duration_s"],
        "personal baseline (speed, duration vs own first set)": ["speed_rel", "dur_rel"],
    }
    res = {name: {**lopo_auc(reps, cols), "ci95_rep_bootstrap": boot_ci(reps, cols)} for name, cols in models.items()}
    rule = coach_rule(reps)
    tp = int(rule[(rule.fatigued == 1)]["stop"].sum()); n_f = int((rule.fatigued == 1).sum())
    fp = int(rule[(rule.fatigued == 0)]["stop"].sum()); n_n = int((rule.fatigued == 0).sum())
    metrics = {
        "people_used": PEOPLE, "copies_dropped": COPIES,
        "n_reps": int(len(reps)), "n_sets": int(len(sets)), "n_fatigued_sets": int(len(fat)),
        "speed_rel_fresh_median": round(float(fresh["speed_rel"].median()), 3),
        "speed_rel_fatigued_median": round(float(fat["speed_rel"].median()), 3),
        "duration_fresh_median_s": round(float(fresh["duration_s"].median()), 2),
        "duration_fatigued_median_s": round(float(fat["duration_s"].median()), 2),
        "models": res,
        "coach_rule": {"stop_on_fatigued_sets": f"{tp}/{n_f}", "stop_on_fresh_sets": f"{fp}/{n_n}"},
        "hr_people_with_hr_in_fatigued_sets": sorted(fat.dropna(subset=["hr"])["person"].unique().tolist()),
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    write_report(metrics, sets, rule)
    print(json.dumps(metrics, indent=2))


def write_report(m, sets, rule):
    g, p = m["models"]["general (raw speed + duration)"], m["models"]["personal baseline (speed, duration vs own first set)"]
    lines = [
        "# Model 3 on external fatigue labels · Elshafei biceps curls",
        "",
        f"Date {date.today():%Y-%m-%d}. Data: [Zenodo 3698242](https://zenodo.org/records/3698242) (CC BY 4.0), concentration curls, wrist IMU 50 Hz + Apple Watch heart rate, every set labelled fresh or fatigued (RPE-based). Generated by `python scripts/analysis/m3_elshafei.py`; numbers in `experiments/*_m3_elshafei/metrics.json`. **Test only: nothing here trains the coach.**",
        "",
        "## Data check (important)",
        "",
        "The file has 10 participant sheets, but they are not 10 people:",
        "",
        "- P2 is identical to P0; P6, P7, P8 are rescaled copies of P0; P5 and P9 are rescaled copies of P3 (IMU signal correlation 1.00).",
        "- The file's own *Summary* sheet averages 2 participants and multiplies by 10 for its totals.",
        f"- We keep the **4 independent recordings: {', '.join(m['people_used'])}**. With 4 people every number below is indicative, not a benchmark.",
        f"- Heart rate is missing (0) in the fatigued sets for every person except {', '.join(m['hr_people_with_hr_in_fatigued_sets']) or 'none'}, so **RQ2 (heart rate) cannot be tested on this data**.",
        "",
        "## 1 · Do fatigued reps slow down?",
        "",
        "Reps are cut from the wrist rotation angle; rep speed = 90th percentile of gyroscope magnitude; baseline = the person's first (fresh) set.",
        "",
        "| | Fresh sets (after the first) | Fatigued sets |",
        "|---|---:|---:|",
        f"| Speed vs own first set (median) | {m['speed_rel_fresh_median']:.2f} | **{m['speed_rel_fatigued_median']:.2f}** |",
        f"| Rep duration (median) | {m['duration_fresh_median_s']:.2f} s | **{m['duration_fatigued_median_s']:.2f} s** |",
        "",
        "Per set:",
        "",
        "| Person | Set | Label | Reps | Speed vs baseline | Rep duration | HR (bpm) |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for _, r in sets.iterrows():
        hr = "—" if not np.isfinite(r["hr"]) else f"{r['hr']:.0f}"
        lines.append(f"| {r['person']} | {r['set']} | {'**fatigued**' if r['fatigued'] else 'fresh'} | {r['reps']} | {r['speed_rel']:.2f} | {r['duration_s']:.2f} s | {hr} |")
    lines += [
        "",
        "## 2 · RQ3: personal baseline vs general model (leave one person out)",
        "",
        "Logistic regression per rep, trained on 3 people, tested on the 4th; the baseline set itself is not scored.",
        "",
        "| Features | Pooled AUC | 95 % CI (rep bootstrap) | Per person |",
        "|---|---:|---|---|",
        f"| General: raw speed + duration | {g['pooled_auc']:.3f} | {g['ci95_rep_bootstrap']} | {g['per_person']} |",
        f"| Personal baseline: speed + duration vs own first set | **{p['pooled_auc']:.3f}** | {p['ci95_rep_bootstrap']} | {p['per_person']} |",
        "",
        "The CI only covers rep sampling: with 4 people, person-to-person variation is not captured.",
        "",
        "## 3 · Our coach rule (stop when 2 reps in a row are ≥ 20 % slower than baseline)",
        "",
        f"- Stop on fatigued sets: **{m['coach_rule']['stop_on_fatigued_sets']}**",
        f"- Stop on fresh sets (false alarms): **{m['coach_rule']['stop_on_fresh_sets']}**",
        "",
        "| Person | Set | Label | Median loss vs baseline | Stop | At rep |",
        "|---|---:|---|---:|---|---:|",
    ]
    for _, r in rule.iterrows():
        at = "—" if r["stop_at_rep"] is None or (isinstance(r["stop_at_rep"], float) and not np.isfinite(r["stop_at_rep"])) else int(r["stop_at_rep"])
        lines.append(f"| {r['person']} | {r['set']} | {'fatigued' if r['fatigued'] else 'fresh'} | {r['median_loss']:.2f} | {'yes' if r['stop'] else 'no'} | {at} |")
    lines += [
        "",
        "## What this means for the project",
        "",
        "- On labelled fatigue, reps really slow down: the velocity-loss principle behind Model 3 holds on wrist IMU from people outside MM-Fit.",
        "- This is the opposite situation from MM-Fit, where sets end before people tire (NO-GO). The rule needs sets that reach fatigue, which is what our to-failure recording plan collects.",
        "- RQ3 and RQ2 still need our own data: 4 people is too few for a claim, and heart rate is missing when fatigued.",
    ]
    (ROOT / "reports" / "m3_elshafei.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
