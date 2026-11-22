# Cursor prompt · Model 3 v2 fix round (clean the speed signal, then decide)

> Paste everything below the line into Cursor (Agent mode). Same branch `model3-v2`.
> Same rules as `docs/cursor_prompt_model3_v2.md` (§0.3): never tune on test, old → new for every number,
> live tracking for every run (`RunTracker` + `scripts/watch_run.py --once`), quick mode first, commit per step,
> update `docs/m3_v2_tracking.md` (add rows F0–F6) and the README log.

---

## Why this round exists (read first)

The Model 3 v2 round was done correctly, but a review of the data shows **the input signal is broken**, so the benchmark numbers mean little:

1. **Tiny evidence.** The headline 0.836 macro EW-2 AUC is computed on only 2 exercises (curls, push-ups), with 15 positive reps in test and 9 in val. CI [0.465, 0.957]. The stop and slow thresholds (0.037 vs 0.035) are effectively the same number. The Brier gain 0.152 → 0.014 is mostly the base rate.
2. **Reps 0–1 are outliers.** Measured on `data/processed/rep_table.parquet`, sets with ≥ 6 reps, reference = median speed of reps 2–4:

   | Exercise | rep 0 off by > 20 % | rep 1 off by > 20 % | sign-change rate of Δspeed (random ≈ 0.67) | median end-of-set loss vs reps 2–4 |
   |---|---:|---:|---:|---:|
   | bicep_curls | 51 % | 53 % | 0.59 | −6.5 % (faster) |
   | squats | 36 % | 3 % | 0.65 | −0.7 % |
   | pushups | 29 % | 22 % | 0.66 | +5.6 % |
   | lunges | 24 % | 65 % | **0.88** | −0.1 % |

   Example squat set (speed / mean of reps 0–1): `1.26 0.74 0.74 0.81 0.82 0.72 …` → v1 calls this a "breakdown" at rep 2; it is a first-rep artifact. Push-ups: `0.51 1.49 0.45 0.49 0.45 …`.
3. **Lunges alternate legs**, so per-rep speed zig-zags left/right (0.88 sign-change rate).
4. **The speed definition itself is not comparable between reps.** In `src/awc/bigdata/history.py::_rom_and_duration`, ROM is `max − min` of `movement_signal(seg)`, and `movement_signal` **refits a PCA on each rep's own frames** (`src/awc/features/reps.py`). Each rep is measured on a different axis, with a different centring, and `_smooth` edge-pads every short segment. Speed = ROM / whole-rep duration (eccentric + pause + concentric), which is not the velocity that VBT uses.
5. **Consequence:** with a clean reference, MM-Fit sets show almost no within-set slowdown (median ≈ 0 for every exercise). MM-Fit sets are ~10 reps at moderate load, not to failure. It may simply contain **too little fatigue** to train an early-warning model. This round must **measure** that, not assume it.

**Goal of this round:** build a trustworthy per-rep velocity signal, measure how much real fatigue MM-Fit contains, and then make a clear go / no-go decision for modelling on MM-Fit.

---

## Step F0 · Housekeeping (15 min)

1. Run `python -m pytest -q -p no:cacheprovider > experiments/_pytest_last.txt 2>&1` and put the last line (passed / failed counts) in the tracking file. Fix any failure before going on.
2. Commit the small result files of the v2 round that are not in git yet: every `experiments/20261122_*/{config.json,metrics.json,status.json}` and `predictions.parquet` if < 5 MB. Do **not** commit model binaries > 5 MB or `.log` files (add `experiments/_*.log` to `.gitignore`).
3. Commit: `Model 3 v2 fix · F0: test status + v2 run results`.

---

## Step F1 · Look at the signal before changing it (diagnostics, ~1 h)

Script `scripts/analysis/m3_signal_diagnostics.py`. Uses `RunTracker` (one unit per exercise).

1. For 6 random sets per exercise (seed 0, train sessions only), plot one figure per set into `reports/figures/m3_signal/<exercise>_<session>_<set>.png`:
   - top: the **whole-set** movement signal over time (the signal used for counting), with rep boundaries as vertical lines and rep index labels;
   - bottom: per-rep ROM, duration and speed as bars (current definition).
2. Table `reports/m3_signal_diagnostics.md`, per exercise (all sets with ≥ 6 reps, train + val only):
   - % of sets where rep 0 / rep 1 / last rep differ by > 20 % from the median of reps 2–4 (speed, duration, ROM separately)
   - duration of rep 0 vs median duration (does rep 0 include the setup / standing still?)
   - sign-change rate of Δspeed (reps 2…n−1); random noise ≈ 0.67
   - within-set coefficient of variation of speed on reps 2–4 (noise level)
3. Write 5–10 lines of conclusions: what exactly goes wrong at rep 0/1 (setup included? boundary at a peak instead of a valley? partial first rep?), and for which exercises.

Commit: `Model 3 v2 fix · F1: speed signal diagnostics`.

---

## Step F2 · Velocity v2: a per-rep signal that is comparable between reps

New module `src/awc/features/rep_kinematics.py`. Keep the old columns; add new ones next to them (`*_v2`) in the rep table.

1. **One fixed signal per set, per exercise** (computed once on the whole set, never refit per rep). Use joint geometry, in metres or degrees, so values are comparable across reps and sets:

   | Exercise | Signal (normalised skeleton) |
   |---|---|
   | squats, lunges | hip height relative to ankles (lunges: per leg, see 4.) |
   | pushups | shoulder height relative to wrists (or elbow angle) |
   | bicep_curls | elbow angle (shoulder–elbow–wrist), per arm, mean of both |
   | tricep_extensions, dumbbell_shoulder_press | wrist height relative to shoulder (or elbow angle) |
   | dumbbell_rows | wrist height relative to hip, working arm |
   | lateral_shoulder_raises | wrist height relative to shoulder, both arms |
   | situps | shoulder–hip angle / trunk angle |
   | jumping_jacks | wrist height (keep, but exclude from Model 3: no load, no fatigue to speak of) |

   Smooth once on the whole set (Savitzky–Golay, window ≈ 0.25 s, order 2), then differentiate (velocity per frame).

2. **Concentric phase per rep.** Inside each rep boundary, find the lifting phase (bottom → top of the signal, sign fixed per exercise). Per rep compute:
   - `mcv` = mean concentric velocity (main fatigue feature, as in VBT)
   - `pcv` = peak concentric velocity
   - `conc_s` = concentric duration, `ecc_s` = eccentric duration
   - `rom_v2` = range of the fixed signal within the rep
3. **Bad first / last reps.** Flag `rep_quality` per rep:
   - rep 0 is flagged if its ROM < 70 % or its duration > 150 % of the median of reps 1–3, or if it contains a still period > 1 s (setup);
   - any rep with ROM < 60 % of the set median is flagged `partial`;
   - flagged reps stay in the table but are **never** used as a speed reference and are excluded from labels.
   If F1 showed that boundaries start at a peak instead of a valley for some exercises, fix the boundary rule in `reps.py` for those exercises (and re-check rep counting MAE with `scripts/eval_rep_counting.py`: it must not get worse; report old → new).
4. **Lunges:** detect the leading leg per rep (which knee is more forward / lower at the bottom). Reference and velocity loss are computed **per leg** (rep compared with earlier reps of the same leg). Also add `mcv_pair` = mean of each consecutive L+R pair.
5. **Reference speed v2:** median `mcv` of the first 3 **unflagged** reps from rep 1 on (rep 0 used only if unflagged). `vl_v2_t = 1 − mcv_t / ref`. Optionally a 3-rep rolling median `vl_v2_smooth` (causal: reps t−2..t).
6. Compute it in the Spark rep-table job (`src/awc/bigdata/history.py`) so the big-data step stays real, both for MM-Fit and own recordings. Print counts and the % of flagged reps per exercise.

**Signal quality gate (write the numbers in the report):** on reps 2–4, the within-set CV of `mcv` should be clearly below the old `mean_speed` CV, and the sign-change rate should drop below 0.67 for squats / push-ups / curls; for lunges per leg. If it does not, say so and explain.

**Tests** `tests/test_rep_kinematics.py`:
- synthetic set with a constant sine movement: `vl_v2` ≈ 0 for every rep, no rep flagged;
- same with linearly slower concentric phases: `vl_v2` increases monotonically;
- a synthetic 2 s still period before rep 0 → rep 0 flagged;
- alternating fast/slow legs for lunges → per-leg `vl_v2` ≈ 0;
- features at rep t unchanged when rep t+1 is modified (causal).

Commit: `Model 3 v2 fix · F2: velocity v2 (fixed signal, concentric MCV, first-rep flag, lunge legs)`.

---

## Step F3 · Is there real fatigue in MM-Fit? (the decision step)

Script `scripts/analysis/m3_fatigue_presence.py` → `reports/m3_fatigue_presence.md`. Train + val sessions only for the decision; test is reported once at the end, for information.

Per exercise:
1. **Within-set slowdown:** distribution of `vl_v2` at the last unflagged rep (median, IQR, % of sets with loss ≥ 10 % / ≥ 20 %). Mixed-effects or simple test: slope of `mcv` vs rep index within set (median slope, sign test across sets, p-value).
2. **Across-set fatigue:** does the reference `mcv` of set k drop vs set 1 of the same exercise in the session? Does HR at set start rise across sets?
3. **Effect size vs noise:** median end-of-set loss divided by the within-set CV on reps 2–4. Call it `snr`.
4. **Sanity check of the old label:** how many v1 / label_v2 breakdowns survive with `vl_v2` (same thresholds)? Show 3 example sets per exercise of "breakdown that disappeared" and "breakdown that survived" (plots).
5. **HR during sets:** HR rise per set vs set length and set index (is HR informative at all at ~1 Hz?).

**Decision rule (write it in `docs/PLAN.md` before running the script):**
- An exercise is **usable for Model 3 on MM-Fit** if: ≥ 25 % of train+val sets reach `vl_v2 ≥ 15 %` at the last unflagged rep, **and** the within-set slope is negative in ≥ 65 % of sets (sign test p < 0.01), **and** `snr ≥ 1`.
- **GO** if ≥ 3 exercises are usable → go to F4.
- **NO-GO** otherwise → skip F4, go to F5, and the report says plainly: "MM-Fit sets are not taken to fatigue; per-rep velocity loss is within the measurement noise; MM-Fit cannot train or validate an early-warning model." This is a valid, defensible finding and the reason we need to-failure recordings.

Commit: `Model 3 v2 fix · F3: fatigue presence in MM-Fit (GO/NO-GO: <result>)`.

---

## Step F4 · Re-run the benchmark on the clean signal (only if GO)

1. Labels `label_v3`: same robust rule as label_v2 (≥ 20 % loss, persists on the next unflagged rep), but on `vl_v2` with the new reference, flagged reps excluded, lunges per leg. Also the 15 % variant. Breakdown rates per exercise in `data/processed/m3/breakdown_stats_v3.json`.
2. Features v3 = features v2 with the speed block rebuilt from `mcv`, `pcv`, `conc_s`, `ecc_s`, `rom_v2`, `vl_v2`, `vl_v2_smooth`.
3. Restrict Model 3 to the **usable exercises** from F3. Report which ones and why the others are out.
4. Re-run `train_m3_v2` (`lr`, `hgb`, `gru_v2`; `tcn` only if time) with the same protocol: macro EW-2 AUC with bootstrap CI, paired bootstrap vs B1 (now on `vl_v2`), B1-trend, C-ex, C-pos; ablations noHR / noPersonal / noEx.
5. **Use session-grouped 5-fold CV over all 21 sessions as the headline** this time (more positives), and the official split as secondary. Thresholds are chosen on the inner val of each fold. Require ≥ 30 positives per fold for an exercise to count; otherwise report it as "too few".
6. Calibration (Platt) and operating point as before, but only if val has ≥ 30 positives; otherwise skip calibration and say why. Refuse a slow threshold that is within 0.05 of the stop threshold: then keep one alert level only.
7. Update `models/m3v2_selected.json` only if the new model beats B1-trend on the CV headline with a paired-bootstrap Δ CI above 0. Otherwise the coach uses **B1-trend on `vl_v2`** (a rule) and the JSON says so (`"family": "rule"`).

Commit: `Model 3 v2 fix · F4: benchmark on velocity v2`.

---

## Step F5 · Own recordings and the coach on the clean signal

1. Recompute `vl_v2` for `data/interim/own_rep_table.parquet`. Redo the per-exercise "median velocity loss at last rep" table (the old one had `tricep_extensions −1.146`, `lateral_shoulder_raises −0.634`: check that these absurd values are gone; if not, explain why).
2. Plot every own set (velocity v2 per rep, flagged reps, B1 / Model 3 risk, RPE). Save under `reports/figures/m3_own/`.
3. Make sure the station / replay coach (`src/awc/coach/live.py`, `src/awc/station/analyze.py`) uses `vl_v2` and the policy v2 with the selected model or rule. Replay on MM-Fit `w20` and on one own set; table of messages per set.
4. Update `docs/m3_recording_plan.md` with what F3 taught us: sets **to near-failure** (last set of each exercise at RPE 9–10, others at 6–8), ≥ 3 sessions per person on different days, 2 s still before and after each set, and a load heavy enough to fail at 8–12 reps. Add one line: "why: MM-Fit sets are not taken to failure (see `reports/m3_fatigue_presence.md`)".

Commit: `Model 3 v2 fix · F5: own data + coach on velocity v2`.

---

## Step F6 · Report

1. Update `reports/m3_v2.md`: new section "Fix round" at the top with: the signal problems (table from F1), velocity v2, the F3 result (GO / NO-GO, per exercise), the F4 numbers if GO (old v2 → new), and the coach decision (model or rule).
2. Update `reports/m3_v2_benchmark.html` (add the F3 per-exercise fatigue presence chart and one before/after signal plot).
3. Honest conclusion, choose based on the numbers:
   - **NO-GO:** "Model 3 cannot be validated on MM-Fit because its sets contain no measurable fatigue once the velocity signal is cleaned. The deliverables are: a clean per-rep velocity measurement, an early-warning protocol, a calibrated coach that uses the velocity rule, and a personal-baseline pipeline that runs on our to-failure recordings."
   - **GO:** state which exercises, the CV headline with CI, and whether the model beats B1-trend.
4. Tracking file, README log, `python -m pytest -q` green (put the summary line in the tracking file).

Commit: `Model 3 v2 fix · F6: report`.

### Final message to the user

```
Model 3 v2 fix — steps done: F0..F6 (or stopped at Fx because ...)
Tests: <N passed, M failed>
Signal: rep0 outlier rate old → new (curls / squats / pushups / lunges); sign-change rate old → new
Fatigue in MM-Fit: GO / NO-GO; usable exercises: ...
If GO: CV macro EW-2 AUC best <model> 0.xx [CI] vs B1-trend 0.xx [CI]; Δ [CI]
Coach uses: <model or rule>, thresholds ...
Own data: ...
Problems / not done: ...
Commits: <hashes>
```

## Order and effort

| Step | Effort |
|---|---|
| F0 housekeeping | 15 min |
| F1 diagnostics | 1 h |
| F2 velocity v2 | 3–4 h |
| F3 fatigue presence (decision) | 1–2 h |
| F4 benchmark (only if GO) | 2–3 h + run time |
| F5 own data + coach | 1–2 h |
| F6 report | 1 h |

If time is short: F0 → F1 → F2 (squats, push-ups, curls, lunges only) → F3 → F6.
