# Enhancement plan · better metrics, more accurate models (written Nov 9, 2026)

Starting point is `v1.1`. Each phase is self-contained, so you can hand it to Cursor one phase at a time.

**Rules for every phase:**
- never tune anything on `test_unseen` (or on your own test sessions)
- report old → new for every number
- commit per step
- update the README log

---

## 0 · Where we start (v1.1 numbers)

| Model | Metric | Now | Weak point |
|---|---|---|---|
| M1 recognition | macro-F1 on unseen people (dataset pose + watch) | 0.880 | drops to **0.80** on MediaPipe pose, and to **0.48** with pose + IMU on raw video |
| Rep counting | MAE on MM-Fit | 0.49 | 1.37 on raw video; push-ups **8.19** on public videos |
| M2 form | LOSO accuracy, squat / lunge / plank | 54 / 72 / 83 % | doesn't carry over: P(correct) = 0.08 on MM-Fit squats |
| M3 fatigue risk | AUC (B4 = ours) | **0.641** | below the speed rule (0.751) and the exercise-only control (0.773) |
| Coach | behaviour | "Slow down" at rep 1, "Stop" at risk 0.51 | thresholds and gating |
| Sync | video ↔ sensor | w20 works (1.4 fr) | w00 / w12 / w13 fail |

---

## Phase 1 · Record our own videos (the biggest lever)

Own data fixes 4 problems at once:
- RPE as real fatigue ground truth
- several sessions per person, so a real personal baseline
- form labels on our camera, so Model 2 can adapt
- the "real-life use" the teacher asked for

### 1.1 What to record

| Exercise | Why | Models |
|---|---|---|
| **Squats** | core exercise: fatigue + form | M1, M2, M3 |
| **Lunges** | fatigue + form | M1, M2, M3 |
| **Push-ups** | rep counting is weakest here (MAE 8.19) | M1, M3 |
| Bicep curls | many breakdowns in MM-Fit (75%), easy to do with light weight | M1, M3 |
| Plank (30–60 s) | M2 form only (no reps) | M2 |
| Optional: jumping jacks, sit-ups, shoulder press | more M1 test coverage | M1 |

Model 1 only knows the 10 MM-Fit exercises. **Don't record other exercises** (deadlift, bench, pull-ups…), because they will be misclassified.

### 1.2 How to record (same every time)

- **Phone:** about 45° in front, hip height, 2–3 m away, whole body in frame (head to feet, with margin), landscape, 30 fps, 720p or more, plain background, good light, nobody else in frame.
- **Watch on the left wrist,** like MM-Fit's `sw_l`. Heart rate is logged by the phone gym app (`docs/gym/index.html`). If the watch link fails, export Samsung Health afterwards (fallback in `docs/recording_protocol.md`).
- **Per set:**
  - mark start and end in the app
  - type the **real rep count**
  - give an **RPE of 1–10** right after the set
  - give a **form label** for form sets
- 2–3 s standing still before and after each set (this helps rep detection and sync).
- Clap once in front of the camera at the start, with the watch hand. That gives a backup sync mark.

### 1.3 How much

| Session type | Content | Target |
|---|---|---|
| **Fatigue session** | 3 sets each of squats, lunges, push-ups (+ curls), every set to **RPE 8–9**, 90 s rest | **≥ 4 sessions per person**, on different days |
| **Form session** | squat 8 reps × {correct, feet too wide, knees inward, not low enough, front bent}; lunge 8 reps × {correct, not low enough, knee passes toe}; plank 30 s × {correct, arched back, hunched back} | **1–2 per person** |

Minimum that still works: **1 person, 3 fatigue sessions + 1 form session.** Stop at any pain; safety first.

### 1.4 Ingest

1. `scripts/import_phone_session.py` → `data/raw/own_recordings/<user>/<date>_<id>/`
2. `scripts/process_recording.py` (PLAN step 2.4): pose + heart rate → `data/interim/own/`
3. Check per session: frame clock OK, heart rate present, sets match the video
4. **Split:** time-ordered per person, last session = test

---

## Phase 2 · Model 3 evaluation that matches the claim (do first, no new data needed)

Our claim is "warn **before** the breakdown". The current AUC mixes in reps *after* the breakdown and differences between exercises.

1. **Early-warning AUC:** only reps *before* the breakdown (plus all reps of sets with no breakdown). Target = breakdown within the next 1–2 reps.
2. **Within-exercise AUC:** compute it per exercise, then average (macro). This removes the "knows the exercise" shortcut.
3. **Controls:**
   - rep position only (`rep_idx / n`)
   - exercise only
   - speed rule B1 (continuous)
4. **Bootstrap 95% confidence intervals** per set (1,000 resamples) for every AUC, plus a **paired test** B4 vs B1 and B4 vs B3. With only 5 test sessions, small differences are noise; say so.
5. Fix these definitions **before** looking at the new numbers (write them in `docs/PLAN.md`).

---

## Phase 3 · Model 3: better features, models and labels

### 3.1 Features (per rep, causal)

- **Relative to the set start:**
  - speed / mean speed of the first 2 reps (the "velocity loss" that VBT uses)
  - duration ratio
  - ROM ratio
- **Trend:** slope of speed over the last 3 reps, the rep-to-rep change, and the cumulative velocity loss.
- **Heart rate:**
  - HR slope during the set
  - HR at set start minus resting HR
  - **recovery between sets** (HR drop during the rest)
- **Session context:**
  - set index of the exercise
  - rest time since the previous set
  - total reps done so far in the session (volume)
- **Cross-session personal baseline (own data only):** the same stats from the person's *earlier sessions*, which is what the plan intended originally.

### 3.2 Models (small data → simple first)

| Model | Why |
|---|---|
| Logistic regression on the 3.1 features | strong, readable baseline |
| **Gradient boosting** (LightGBM / sklearn HistGB) | usually best on small tabular data |
| GRU (current) | keep it; add dropout and weight decay, try hidden 16 |

Pick on val with the macro early-warning AUC. Report all three.

### 3.3 Labels

- Report the speed-drop threshold at **15 / 20 / 25%** (sensitivity analysis), not just one.
- **Own data:**
  - check the speed label against RPE (does a breakdown happen more in RPE ≥ 8 sets?)
  - fatigue head target = **RPE of the set**, a real measurement instead of rep position
  - pre-train on MM-Fit, fine-tune on own sessions

### 3.4 Calibration and thresholds

- Calibrate probabilities on val (Platt / isotonic).
- Pick the alert threshold that gives **≤ 1 false alarm per session** on val. That is the operating point for the coach.

### 3.5 Targets (honest, may not be reached)

- macro early-warning AUC: ours ≥ speed rule + 0.03, CI not overlapping
- ≥ 40% of breakdowns warned ≥ 1 rep ahead at ≤ 1 false alarm per session
- own data: Spearman(predicted fatigue, RPE) ≥ 0.4

If not reached, the finding is: "speed alone is the strongest signal; heart rate adds nothing at set level". That's still defensible.

---

## Phase 4 · Model 1 and rep counting on real video

1. **Train on the pose we actually use.** Run MediaPipe on the MM-Fit videos (4 are downloaded already; add a few train sessions if disk allows) and train / fine-tune M1 on **MediaPipe pose**, not only the dataset pose.
2. **Augmentation** that mimics MediaPipe:
   - rotation ±30° around the vertical axis (camera angle)
   - scale and translation jitter
   - Gaussian joint noise
   - random joint dropout and short gaps
   - left/right mirroring
3. **IMU modality dropout at 50%** during training, so pose + IMU does not collapse when the IMU is missing or misaligned (0.48 now).
4. **Fine-tune** on own sessions (pose only, train sessions only).
5. **Rep counting:**
   - tune the peak prominence and minimum distance **per exercise** on val
   - for push-ups, use the shoulder–wrist vertical distance or the elbow angle
   - smooth with a Savitzky–Golay filter
   - report MAE and the % of sets counted exactly
6. **Sync for w00 / w12 / w13:** use a robust fit (RANSAC / median of per-set offsets), check that the lag sign and the fps are right (the w20 video is 30 fps; check the others), and add a check on a known clear set. Re-run RQ4 on 4 sessions.

Targets: MediaPipe macro-F1 ≥ 0.85, video rep MAE ≤ 1.0, push-ups MAE ≤ 2.

---

## Phase 5 · Model 2 (form) that carries over

1. **Train on 2D projections with MediaPipe-like noise** (same augmentation as Phase 4), from several angles around 45°.
2. **Joint-angle features** for the random forest:
   - knee valgus angle
   - hip and knee depth
   - trunk lean
   - knee position over the toes
   - stance width / hip width
   - back curvature (plank)

   These are camera-invariant.
3. **Class imbalance:** class weights. Merge rare mistakes if needed (e.g. "back errors"). Report **per-mistake F1** and a **correct vs incorrect** binary score (easier, more useful for the coach).
4. **Calibrate** probabilities, so P(correct) means something on new data.
5. **Fine-tune / evaluate on own form sessions** (Phase 1.3): leave-one-person-out, or leave-one-session-out if there's only one person.
6. Optional: request Fitness-AQA (free form) for more squat data.

Targets: squat binary (correct vs mistake) ≥ 75% LOSO; on own videos, report it even if it's lower.

---

## Phase 6 · Coach behaviour

1. No cue before **rep 3** (warm-up gating).
2. "Stop" only with the Phase 3.4 threshold (≤ 1 false alarm per session), and only if the risk stays above it for **2 reps in a row** (hysteresis).
3. "Slow down" band below that threshold. At most one message per rep, 2-rep cooldown.
4. Form cue only if M2 confidence ≥ 0.6 **and** it repeats on 2 reps.
5. Test on own sessions: number of messages per set, and check against what you felt (RPE).

---

## Phase 7 · Evaluation, report and slides

1. `collect.py` → `results.md` with confidence intervals, old vs new.
2. Final report: add the own-data results (RQ4 on our camera, M3 vs RPE) and the limits that remain.
3. Rebuild the week 2–3 slides with the **Week 1 design** (`scripts/docs/build_progress.py`), plus a replay demo on one own session.
4. Prepare answers for the hard questions:
   - why the model lost / won
   - who guarantees the reps are correct
   - how many people and sessions

---

## Order and effort

| Order | Phase | Needs own videos? | Effort |
|---|---|---|---|
| 1 | Phase 2: fair Model 3 evaluation | no | ½ day |
| 2 | Phase 6: coach fixes | no | 2 h |
| 3 | Phase 1: record (runs in parallel over days) | — | sessions |
| 4 | Phase 3: Model 3 features / models / calibration | partly | 1–2 days |
| 5 | Phase 4: M1 on MediaPipe + rep counting + sync | no (better with) | 1–2 days |
| 6 | Phase 5: M2 carry-over | form sessions | 1 day |
| 7 | Phase 7: report + slides | — | 1 day |

**If time is short:** Phase 2 → Phase 6 → Phase 7 slides, plus a single own session as a live demo.
