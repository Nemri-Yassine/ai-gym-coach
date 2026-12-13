# AI Workout Coach

**Most fitness apps tell you what you did. Ours tells you when to stop.**

A coach that watches you train through a **phone camera** (plus a **Galaxy Watch 7** for heart rate). It recognises the exercise, counts the reps, checks the form, and, rep after rep, compares your speed with your own first reps to say **Keep going**, **Slow down** or **Stop** before fatigue turns into injury.

Course project · Deep Learning & Big Data · 2026–2027 · **Team:** Yassine Nemri ([@Nemri-Yassine](https://github.com/Nemri-Yassine)) · Iheb Lamouchi ([@iheblam](https://github.com/iheblam))

<p align="center"><img src="docs/readme/model3_coach.gif" width="900" alt="Model 3 on our own recordings: Iheb's shoulder press ends with STOP at rep 16, Yassine's squats stay on Keep going"></p>
<p align="center"><sub>Model 3 on our own gym recordings. Each bar is one rep, compared with that person's own first reps. Iheb's shoulder press slows down at the end → <b>Stop at rep 16</b>. Yassine's squats stay steady → <b>Keep going</b>, no false alarm.</sub></p>

---

## Where we stand (2026-12-13, the day before the final validation)

| Part | Status | One-line result |
|---|---|---|
| **Model 1** · which exercise + rep counting | ✅ done | macro-F1 **0.884** on people never seen in training (MM-Fit); **0.70** set accuracy on our own phone videos; reps MAE **0.49** |
| **Model 2** · is the form correct? | ✅ done (limited) | EC3D leave-one-person-out: squat 56 %, lunge 72 %, plank 83 %; wrong form scored lower on 2 of 3 test pairs |
| **Model 3** · when to stop | ✅ done (rule) | Learned models were a **NO-GO** on MM-Fit (too little fatigue in the data). The coach uses a speed-loss rule: on labelled fatigue data it stops **4/5 fatigued sets and 0/8 fresh sets** |
| **Big Data** · Spark + Kafka | ✅ done | 1.46 M sensor rows synced with Spark, 5,918 reps in the rep table; Kafka pose stream ~30 msg/s, 75 ms median end-to-end |
| **Gym station** · iPhone → laptop, live | ✅ done | After each set: exercise, reps, form and a Model 3 card with one bar per rep |
| **Own data** | ⚠️ partial | 22 sets from 2 people (Nov 10). Iheb then got a knee injury, so we could not record sets to failure ourselves |
| **Final report** | ✅ done | [`reports/final/report/AI_Workout_Coach_Report.pdf`](reports/final/report/AI_Workout_Coach_Report.pdf) (15 pages) |
| **Slides** | ✅ done | [`reports/final/deck/index.html`](reports/final/deck/index.html) (18 slides, open in a browser) |
| **Talk notes** | ✅ done | [`docs/validation_runsheet.md`](docs/validation_runsheet.md): what to say, video timeline, numbers, expected questions |
| **Tests** | ✅ | `pytest`: **137 passed, 1 skipped** |

**For writing a report from this repo**, start with these, in order:

1. [`docs/validation_runsheet.md`](docs/validation_runsheet.md): the whole story in one page + the numbers to quote.
2. [`reports/final/report/AI_Workout_Coach_Report.pdf`](reports/final/report/AI_Workout_Coach_Report.pdf): the full written report (the `.docx` next to it is editable).
3. The per-topic reports in [`reports/`](reports/) (table at the end of this README). Every number there comes from a script and an `experiments/<date>_<name>/metrics.json`.

---

## How it works

<p align="center"><img src="docs/readme/pipeline.png" width="850" alt="Pipeline: camera and watch → skeleton → Model 1 → Model 2 → Model 3 → coach"></p>

```
Phone camera ──► skeleton (18 joints, MediaPipe, 30 fps) ─┐
Galaxy Watch 7 ─► heart rate (BLE) ───────────────────────┤  Kafka topics (live)
                                                          ▼
      Model 1  which exercise? where does each rep start and end?
                                                          ▼
      Model 2  is the form of this set correct?
                                                          ▼
      Model 3  is this rep slower than your own first reps?   ◄── Spark (rep table, history)
                                                          ▼
                 Coach:  "Keep going" · "Slow down" · "Stop"
```

Every model works on the **skeleton only** (18 body joints per frame), never on raw pixels. The skeleton is normalised (centred on the hips, scaled by body size), so the same model works for any person, camera distance and phone.

### Model 1 · exercise recognition and rep counting

<p align="center"><img src="docs/readme/model1_reps.gif" width="420" alt="Yassine doing squats with the skeleton and rep count overlaid"></p>

- **Input:** windows of 90 frames (3 s) of the skeleton, optionally + the watch's wrist motion.
- **Model:** a small **Transformer** over time (we also benchmarked CNN and LSTM: [`reports/m1_benchmark.md`](reports/m1_benchmark.md)). Trained on **MM-Fit** (10 exercises + "no exercise"), tested on people the model has never seen.
- **Camera augmentation** (Dec 12): during training we rotate the skeleton up to ~70°, mirror it, add MediaPipe-like noise and change the tempo, so it survives real phones. Unseen-people macro-F1 went **0.836 → 0.884** ([`reports/m1_camera.md`](reports/m1_camera.md)).
- **Rep counting** is not learned: we follow one exercise-specific signal (e.g. hip height for squats, wrist height for curls), smooth it, and count peaks with a minimum range. MAE **0.49 reps/set** on 616 MM-Fit sets ([`reports/rep_counting.md`](reports/rep_counting.md)).
- **On our own phone:** 0.70 set accuracy. Known confusions: lateral raises ↔ jumping jacks, triceps ↔ rows (the arm paths look alike from the front).

<p align="center"><img src="docs/readme/m1_confusion_own.png" width="520" alt="Model 1 confusion matrix on our own recordings"></p>

### Model 2 · form check

- **Data:** EC3D (good vs bad reps with the mistake named) and a Mendeley gym dataset.
- **Model:** an ensemble of random forest + gradient boosting on joint-angle features + a temporal CNN, gives **P(correct)** per set ([`reports/m2_benchmark.md`](reports/m2_benchmark.md), [`reports/m2_gym_windows.md`](reports/m2_gym_windows.md)).
- **Results:** leave-one-person-out squat 56 %, lunge 72 %, plank 83 %. On paired test clips (correct vs wrong), the wrong one scored lower for curls (0.53 vs 0.11) and squats, not push-ups; the result held when both clips were forced to the same tempo, so it is not just reacting to speed ([`reports/test_clips.md`](reports/test_clips.md)).
- **Limit:** variants it never saw (push-ups on handles, knee push-ups) come out "unsure / check form".

### Model 3 · when to stop (the main idea)

<p align="center"><img src="docs/readme/elshafei_sets.png" width="700" alt="Elshafei curls: fatigued sets are slower than the person's fresh baseline"></p>
<p align="center"><sub>Labelled fatigue data (Elshafei curls): fatigued sets (red) run well below the person's own fresh speed.</sub></p>

For every rep, Model 1 gives the start and end. We measure the **lifting speed** of that rep (mean concentric velocity of the moving joint, from the skeleton) and compare it with **the same person's first reps of the set**:

```
speed loss of rep k = 1 − speed(rep k) / speed(first reps)
```

The coach then applies one rule (`src/awc/coach/policy.py`, thresholds in `models/m3v2_selected.json`):

| Situation | Cue |
|---|---|
| Reps 1–3 | nothing: they are the person's own baseline (grey bars) |
| A rep ≥ **20 %** slower than the baseline | **"Slow down"** |
| **2 reps in a row** ≥ 20 % slower | **"Stop"** |
| After any cue | a 2-rep pause before the next cue, but **Stop is never held back** by it |

- **Why a rule and not a neural network?** We trained LR / boosting / GRU / TCN models on MM-Fit (`reports/m3_v2_benchmark.md`), then checked whether MM-Fit actually contains fatigue: it mostly does not (people stop long before failure), so the learned models had nothing real to learn. We wrote that down as a **NO-GO** ([`reports/m3_fatigue_presence.md`](reports/m3_fatigue_presence.md)) instead of reporting a fake score. Velocity loss is a standard fatigue marker in strength training (≈20 % loss is a common stop point), so the rule is grounded and explainable.
- **Does it work on real fatigue?** On the **Elshafei** curls dataset, where every set is labelled fresh or fatigued: fatigued reps run at **0.77×** the person's baseline speed (fresh 1.04×), and the rule stops **4 of 5 fatigued sets and 0 of 8 fresh ones** ([`reports/m3_elshafei.md`](reports/m3_elshafei.md)). Only 4 independent people, so it is a strong sign, not proof.
- **Does it cry wolf?** 0 Stops on 12 long public sets without a slowdown ([`reports/m3_pushupbench.md`](reports/m3_pushupbench.md)) and 0/6 on the test clips.
- **Personal baseline (RQ3):** on Elshafei, comparing with your own fresh reps gives AUC 0.894 vs 0.840 for a general model: a trend, CIs overlap.
- **Heart rate (RQ2):** still open. MM-Fit shows no gain, and Elshafei has no HR in most fatigued sets.

**The four-person demo** (slide 11 and the demo video, kept local, see below):

| Person | Set | Coach |
|---|---|---|
| Iheb (our gym) | Shoulder press, 17 reps | Slow down rep 15 → **Stop rep 16** |
| A friend's squat class | Squats, slow then "Faster!", 23 reps | **Slow down rep 8** (she slows the tempo on purpose: the rule cannot know that) |
| Yassine (our gym) | Squats, 10 reps | **Keep going** |
| A friend's push-up video | Push-ups on handles, 17 reps | speed drops 23–46 % from rep 9 → Slow down rep 10, **Stop rep 11** |

### Big Data part

- **Spark** (`src/awc/bigdata/`): syncs all MM-Fit sensor streams (1,460,366 rows; 57.7 s → 37.1 s from 1 to 4 cores) and builds the per-rep table with window functions (each rep compared with earlier reps / sets of the same person and exercise).
- **Kafka** (`src/awc/streaming/`): topics `pose.keypoints`, `watch.hr`, `coach.events`; the coach consumes pose + HR and publishes cues. Measured ~30 pose msg/s, 75 ms median end-to-end ([`docs/kafka_setup.md`](docs/kafka_setup.md)).

### Gym station (the live demo)

<p align="center"><img src="docs/readme/station.jpg" width="700" alt="Gym station control page"></p>

`python -m awc.station`: the iPhone films over Wi-Fi (HTTPS + WebSocket), the watch streams heart rate, and after each set the laptop shows the exercise, the rep count, the form verdict and the Model 3 card (a bar per rep + Keep going / Slow down / Stop). Live analysis takes about 8 s per set (MediaPipe on the CPU). Guide: [`docs/gym_station.md`](docs/gym_station.md).

---

## Honest limits

- **No own sets to failure.** Iheb's knee injury stopped our recordings after Nov 10; all our own sets are RPE 10 or unlabelled, so we cannot train or fully test Model 3 on our own data. The to-failure plan is ready: [`docs/m3_recording_plan.md`](docs/m3_recording_plan.md).
- **Model 3 sees speed, not intention.** A deliberately slow tempo looks like fatigue (the squat class). Rep "outlier" filtering uses the whole set, so trimming a video can change a cue.
- **Model 1 on real phones** (0.70) is below the MM-Fit score (0.884).
- **Model 2** has no form labels for most real videos; its verdicts there are qualitative.
- **AI-generated clips** (`reports/ai_gym_clips.md`) and short "near failure" clips (2–3 reps) are not used as evidence: the coach needs ≥ 4–5 reps to compare against.

---

## What is in git and what is not

- **In git:** all code, tests, reports, experiment metrics, the slides, the written report, and videos of **us** (Yassine and Iheb).
- **Not in git (kept on Yassine's laptop):** raw datasets (`data/raw/`, see [`data/README.md`](data/README.md)), trained checkpoints (`models/`), the full demo video `reports/final/AI_Workout_Coach_Demo.mp4`, the four-person clip `reports/final/deck/media/m3_multi.mp4`, and every clip of other people (public datasets, friends' videos), because this repository is public and we do not have the right to republish them. Rebuild them locally with the scripts below.

---

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate                  # Windows
pip install -r requirements.txt
pip install -e .
python -m pytest                        # 137 passed, 1 skipped (data tests skip without data/raw)
```

Spark also needs **Java 17** (`JAVA_HOME`) and Hadoop winutils on Windows (`HADOOP_HOME=C:\hadoop`). Scratch files go to `C:\awc_tmp`, not OneDrive. Details: [`docs/decisions.md`](docs/decisions.md).

| Goal | Command |
|---|---|
| Live gym station | `python -m awc.station` (open the QR code on the iPhone) |
| Analyse a recorded session | `python scripts/after_session.py --new` → `reports/sessions/<person>_<session>.md` |
| Rep-counting evaluation | `python scripts/eval_rep_counting.py` → `reports/rep_counting.md` |
| Test clips (Models 1–3) | `python scripts/eval_test_clips.py` → `reports/test_clips.md` |
| Model 3 on labelled fatigue | `python scripts/analysis/m3_elshafei.py` → `reports/m3_elshafei.md` |
| Model 3 on long public sets | `python scripts/analysis/m3_pushupbench.py` → `reports/m3_pushupbench.md` |
| Train Model 1 | `python -m awc.training.train_m1 --arch transformer --inputs pose --augment` |
| Demo video (2:02) | `python scripts/docs/build_final_video.py` → `reports/final/AI_Workout_Coach_Demo.mp4` |
| Four-person Model 3 clip | `python scripts/docs/build_m3_grid.py` → `reports/final/deck/media/m3_multi.mp4` |
| Written report (Word) | `cd scripts/docs/report && npm install && node build.js out.docx` |

---

## Reports index

| Topic | File |
|---|---|
| Model 1 benchmark (CNN / LSTM / Transformer) | [`reports/m1_benchmark.md`](reports/m1_benchmark.md) |
| Model 1 on real cameras (augmentation) | [`reports/m1_camera.md`](reports/m1_camera.md) |
| Rep counting | [`reports/rep_counting.md`](reports/rep_counting.md) |
| Models on our own recordings (RQ4) | [`reports/rq4_own.md`](reports/rq4_own.md) |
| Model 2 benchmarks | [`reports/m2_benchmark.md`](reports/m2_benchmark.md), [`reports/m2_gym_windows.md`](reports/m2_gym_windows.md) |
| Correct vs wrong test clips | [`reports/test_clips.md`](reports/test_clips.md) |
| Model 3 learned models + NO-GO | [`reports/m3_v2.md`](reports/m3_v2.md), [`reports/m3_fatigue_presence.md`](reports/m3_fatigue_presence.md) |
| Model 3 on labelled fatigue (Elshafei) | [`reports/m3_elshafei.md`](reports/m3_elshafei.md) |
| Model 3 on long public sets | [`reports/m3_pushupbench.md`](reports/m3_pushupbench.md) |
| AI-generated clips / short to-failure clips | [`reports/ai_gym_clips.md`](reports/ai_gym_clips.md), [`reports/to_failure.md`](reports/to_failure.md) |
| Own data quality | [`reports/own_data_status.md`](reports/own_data_status.md) |

## Data

| Dataset | Used for | Size |
|---|---|---|
| [MM-Fit](https://mmfit.github.io) | Model 1, reps, Spark/Kafka | 21 sessions, 6,160 reps, 70.8 M sensor rows |
| [EC3D](https://github.com/Jacoo-Zhao/3D-Pose-Based-Feedback-For-Physical-Exercises) | Model 2 | 371 reps, 8 mistake types |
| Mendeley gym form data | Model 2 v2 | see `reports/m2_gym_windows.md` |
| [Elshafei curls](https://zenodo.org/records/3698242) (CC BY 4.0) | Model 3 test (fresh vs fatigued) | 4 independent people |
| PushUpBench / RepCount-A public clips | Model 1 + Model 3 false-alarm test | 12 long sets / 135 videos |
| Our recordings | RQ4, demo | 22 sets, 2 people (Nov 10) |

## Research questions

1. **RQ1**: Does a model trained on public data recognise exercises and count reps on unseen people? → **Yes** (0.884, MAE 0.49).
2. **RQ2**: Does heart rate detect fatigue better than movement alone? → **Not shown** (no gain on MM-Fit, HR missing in Elshafei fatigue sets).
3. **RQ3**: Does a personal baseline warn earlier than a general model? → **Trend** (0.894 vs 0.840 on Elshafei, overlapping CIs).
4. **RQ4**: Do the models still work on our own phone and watch? → **Partly** (Model 1 0.70; reps and coach yes; Model 2 limited).

## Project structure

```
src/awc/          Python package: data loaders, features (skeleton, reps, kinematics),
                  models (m1, m2, m3), training, streaming (Kafka), bigdata (Spark),
                  coach (policy + voice), station (live web app)
scripts/          evaluation, analysis and docs builders (video, slides, report)
experiments/      one folder per run: config + metrics.json
reports/          markdown reports, figures, final/ (slides, report, demo assets)
docs/             plan, run-sheet, station / Kafka guides, readme images
tests/            pytest suite
data/, models/    not in git (see data/README.md)
```

---

## Progress log (full history)

<details>
<summary>Every step from October to December, with numbers (click to open)</summary>


### Steps

The step-by-step work plan (3 weeks, one validation per week) is in [docs/PLAN.md](docs/PLAN.md), with a designed PDF in `reports/Implementation_Plan.pdf`. Cursor follows it with the rules in `.cursor/rules/awc.mdc`.

| Step | What | Status |
|---|---|---|
| 0 | Project proposal and validation presentation | ✅ Done · Oct 7, 2026 |
| 1 | Project structure, git, dataset loaders | ✅ Done · Oct 7, 2026 |
| 1.1 | Environment, Spark helper, run tracking | ✅ Done · Oct 22, 2026 |
| 1.2 | Capture decision, recorder, recording protocol | ✅ Done · Nov 10, 2026 · own data + station |
| — | Gym station (iPhone Wi-Fi → laptop + watch HR) | ✅ Done · Nov 9, 2026 |
| 1.3 | Spark sync of MM-Fit to Parquet | ✅ Done · Oct 22, 2026 |
| 1.4 | One skeleton for every source, Model 1 windows | ✅ Done · Oct 22, 2026 |
| 1.5 | Model 1 benchmark and rep counting | ✅ Done · Oct 22, 2026 |
| 1.6 | Week 1 validation package | ✅ Done · Oct 22, 2026 |
| 2.1 | EC3D rep dataset for Model 2 | ✅ Done · Nov 4, 2026 |
| 2.2 | Model 2 benchmark on EC3D | ✅ Done · Nov 4, 2026 |
| 2.3 | Kafka streaming of pose and HR (replay) | ✅ Done · Nov 7, 2026 |
| 2.4 | Models 1–2 on raw MM-Fit video + own (RQ4) | ✅ Done · Nov 7 / Nov 10, 2026 |
| 2.4a | Own-recordings manifest (note-corrected labels) | ✅ Done · Nov 10, 2026 |
| 2.4b-own | MediaPipe pose for own recordings | ✅ Done · Nov 10, 2026 |
| 2.4c | Models 1–2 on own recordings (RQ4 own) | ✅ Done · Nov 10, 2026 |
| 2.4b | RQ4 on four MM-Fit videos + auto sync | ✅ Done · Nov 7, 2026 |
| 2.5 | Spark rep history + within-session baselines | ✅ Done · Nov 7, 2026 |
| 2.5b | Spark rep table for own recordings | ✅ Done · Nov 10, 2026 |
| 2.6 | Week 2 validation package | ✅ Done · Nov 7, 2026 · refreshed Nov 10 |
| 2.6b | Station post-set detection (live demo) | ✅ Done · Nov 10, 2026 |
| 3.1 | Model 3 sequences and labels (MM-Fit) | ✅ Done · Nov 7, 2026 |
| 3.1b | Speed-only breakdown; risk held to end of set | ✅ Done · Nov 7, 2026 |
| 3.2 | Model 3 + RQ2/RQ3 comparisons | ✅ Done · Nov 7, 2026 · superseded by 3.2b |
| 3.2b | Fair B1, val thresholds, exercise-only control | ✅ Done · Nov 7, 2026 |
| 3.3 | Replay coach (text; voice optional) | ✅ Done · Nov 7, 2026 |
| 3.3b | Replay coach through Kafka (e2e latency) | ✅ Done · Nov 7, 2026 |
| 3.4 | Evaluation and final report | ✅ Done · Nov 7, 2026 · refreshed for v1.1 |
| 3.5 | Rehearsal + v1.0 tag | ✅ Done · Nov 7, 2026 |
| — | Final report PDF + week 2–3 slides + v1.1 | ✅ Done · Nov 7, 2026 |
| M3 v2.0 | Live training tracker (status.json, progress.jsonl, watch_run) | ✅ Done · Nov 22, 2026 |
| M3 v2.1 | Frozen EW protocol + v1 re-score (macro EW-2) | ✅ Done · Nov 22, 2026 |
| M3 v2.2 | Robust breakdown label_v2 + vl_next_2 forecast | ✅ Done · Nov 22, 2026 |
| M3 v2.3 | Causal fatigue features v2 (Spark session context) | ✅ Done · Nov 22, 2026 |
| M3 v2.4 | LR/HGB/GRU/TCN benchmark + ablations | ✅ Done · Nov 22, 2026 |
| M3 v2.5 | Calibration + val alert thresholds | ✅ Done · Nov 22, 2026 |
| M3 v2.6 | Coach policy v2 (gating, hysteresis) | ✅ Done · Nov 22, 2026 |
| M3 v2.7 | Own-data eval stub + recording plan | ✅ Done · Nov 22, 2026 |
| M3 v2.8 | External fatigue data survey | ✅ Done · Nov 22, 2026 |
| M3 v2.9 | Report + HTML benchmark page | ✅ Done · Nov 22, 2026 |
| M3 F0 | Fix round: pytest + commit v2 run artifacts | ✅ Done · Nov 22, 2026 |
| M3 F1 | Speed signal diagnostics | ✅ Done · Nov 22, 2026 |
| M3 F2 | Velocity v2 (fixed signal, MCV, flags, lunges) | ✅ Done · Nov 22, 2026 |
| M3 F3 | Fatigue presence in MM-Fit (GO/NO-GO) | ✅ Done · Nov 22, 2026 · **NO-GO** |
| M3 F4 | Re-benchmark on vl_v2 | ⏭ Skipped (NO-GO) |
| M3 F5 | Own data + coach on vl_v2 (rule) | ✅ Done · Nov 22, 2026 |
| M3 F6 | Fix-round report (NO-GO) | ✅ Done · Nov 22, 2026 |
| Final A | One-command session pipeline + quality check | ✅ Done · Nov 23, 2026 |
| Final B | Model 1 on real cameras: camera augmentation, fallback, live model switch | ✅ Done · Dec 12, 2026 |
| Final T | Test clips: Models 1–3 on correct vs wrong form + tempo control + demo videos | ✅ Done · Dec 12, 2026 |

### Log

- **2026-12-13 · Final validation prep.** Model 3 four-person demo (`scripts/docs/build_m3_grid.py`); coach fixes: Stop never held back by the cooldown, "Good rep" no longer mutes a fatigue cue, fresh policy per set in the station; station shows a Model 3 card (bar per rep); rep counter ignores movements under 0.05 normalised range. Model 3 on labelled fatigue (Elshafei): 4/5 fatigued stopped, 0/8 fresh. 12 long PushUpBench sets: 0 stops. Final report, 18-slide deck, 2:02 demo video, run-sheet. Pytest **137 passed, 1 skipped**.
- **2026-12-12 · Final round B (Model 1 on real cameras).** Camera-like augmentation in training only (`src/awc/features/augment.py`, `train_m1 --augment`): yaw up to ~70°, mirror, roll ±12°, scale, MediaPipe-like noise, tempo ×0.8–1.25. Transformer pose-only: MM-Fit unseen macro-F1 **0.836 → 0.884** (seed 43: 0.893); w20 MediaPipe window macro-F1 0.789 → 0.790; own sets set acc **0.70 → 0.70** [0.48, 0.85], own set macro-F1 **0.46 → 0.50** (rows now right). CNN: MM-Fit 0.785 → 0.840, w20 0.49 → 0.70, own 0.70 → 0.60 (more sets called rest). `non_activity` fallback chosen on MM-Fit val: helps one seed only (own 0.75), so it stays off. Live model switched to `m1_transformer_pose_aug` (station + demo). Report: `reports/m1_camera.md`. Own rep MAE still not measurable: `data/own_reps_verified.csv` is missing (all typed reps are the default 10).
- **2026-12-12 · Test clips (correct vs wrong form).** Six public 10 s clips (curls, push-ups, squats × correct / wrong) in `data/raw/test_clips/`, labels `data/test_clips_labels.csv`. Model 1: 4/6 (plain and augmented, different misses). Reps: within ±1 on 6/6, MAE 0.5. Model 2 v2 ensemble: wrong clip scored below the correct one for curls (0.53 vs 0.11) and squats (0.63 vs 0.18), not push-ups (0.40 vs 0.81) → 2/3 pairs; **tempo control** (both clips resampled to the same rep rate) keeps 2/3, so Model 2 does not only react to speed. Model 3 rule: 0/6 false stops. n = 6: qualitative check, not a benchmark. Annotated videos `reports/final/demo/*.mp4` (squats also in exercise-button mode). `python scripts/eval_test_clips.py` → `reports/test_clips.md`. Fixed `demo_video.py` end-card crash on landscape videos; landscape overlay now shows `--banner`. Pytest **137 passed, 1 skipped**.
- **2026-11-23 · Final round A.** `python scripts/after_session.py --new` imports a phone session if needed, runs pose, the manifest and the Spark rep table (velocity v2), then Model 1, Model 2 v2, the Model 3 speed rule and the coach. It writes `reports/sessions/<person>_<session>.md` and appends `data/interim/own_session_log.csv`. The end checklist flags an all-RPE-10 session: Model 3 cannot learn effort from it. Personal baseline is shown as N/3 days. Dashboard: `reports/own_data_status.md`. On the sessions already on disk, every eval exercise is still all RPE 10 (or has no RPE), so none are usable for Model 3, and the personal baseline is at most 1/3 days. Pytest **133 passed, 1 skipped**.
- **2026-11-22 · Model 3 F3 across-set fix.** The across-set table counted set 1 against itself (every median 1.000) and mixed HR across sessions. Fixed: later sets start 4–8 % slower for shoulder press / curls / push-ups, but every 95 % CI (sessions bootstrap) includes 1.0, lowest p = 0.15. NO-GO unchanged. Test `tests/test_m3_across_set.py`.
- **2026-11-22 · Model 3 v2 fix F6.** Report: Fix round **NO-GO** on MM-Fit; deliverables = clean velocity + protocol + rule coach + to-failure recording plan. Pytest **129 passed, 1 skipped**. `reports/m3_v2.md`.
- **2026-11-22 · Model 3 v2 fix F5.** Own `vl_v2`: triceps last-rep **−1.35 → −0.03**, lateral **−0.70 → 0.25**. Coach uses **rule** B1-trend on `vl_v2` (stop=slow=0.20). Recording plan: to-failure sets. `reports/m3_own_vl_v2.md`.
- **2026-11-22 · Model 3 v2 fix F3.** Fatigue presence **NO-GO**: only 2 usable exercises (shoulder press, push-ups); most med last `vl_v2` ≈ 0 and SNR &lt; 1. Skip F4. Report: `reports/m3_fatigue_presence.md`.
- **2026-11-22 · Model 3 v2 fix F2.** Velocity v2: fixed geometric signal + concentric MCV + first/partial flags + lunge per-leg; Spark/pandas rep table columns `mcv`/`vl_v2`/…. Quality gate partial (curls CV **0.143→0.096**; squats/pushups/lunges sign-change still ≈0.67–0.75). Report: `reports/m3_velocity_v2_quality.md`.
- **2026-11-22 · Model 3 v2 fix F1.** Speed diagnostics: curls/squats/pushups/lunges have high rep0–1 outlier rates; lunges Δspeed sign-change **0.84**; median end-of-set loss ≈ 0. Table + 60 plots: `reports/m3_signal_diagnostics.md`.
- **2026-11-22 · Model 3 v2 fix F0.** Pytest **122 passed, 1 skipped**; committed v2 experiment `config/metrics/status` (+ preds &lt; 5 MB); ignore `experiments/_*.log`.
- **2026-11-22 · Model 3 v2 steps 5–9.** Platt calibration; stop/slow from val FA budgets; test warned **~31%** (≥1 rep) at ≤1 FA/sess. PolicyV2 gating/hysteresis. Own recording plan + external data notes. Reports: `reports/m3_v2.md`, `reports/m3_v2_benchmark.html`.
- **2026-11-22 · Model 3 v2 step 4.** Benchmark on label_v2 EW-2 (few positives: macro uses curls+pushups only). Best **lr_V-noPersonal** test macro **0.836 [0.465, 0.957]**; vs B1-trend Δ=+0.36 p(Δ≤0)=0.029; vs C-ex / B1 not significant. RQ2 HR Δ=+0.02 (no); RQ3 personal Δ=−0.02 (no). `vl_next_2` Spearman 0.26 < persistence 0.38. Report: `reports/m3_v2_benchmark.md`.
- **2026-11-22 · Model 3 v2 step 3.** Causal features v2: trend / HR recovery / session context; Spark `--m3-v2-features` → `data/processed/m3/features_v2.parquet` (**5918** rows: train 2911 / val 825 / test_unseen 1311). Causality tests green.
- **2026-11-22 · Model 3 v2 step 2.** `label_v2` (persist ≥15% after ≥20% loss; ref=median 0–2 if n≥6): squats breakdown **0.422 → 0.031**, curls **0.746 → 0.407**, jumping_jacks stays **0.018**. `vl_next_2` forecast target added. Stats: `data/processed/m3/breakdown_stats_v2.json`. Optional M2 form check deferred (only 4 video sessions).
- **2026-11-22 · Model 3 v2 step 1.** Early-warning protocol frozen in `docs/PLAN.md`. v1 re-scored on `test_unseen`: B1 macro EW-2 **0.664 [0.511, 0.791]** (old pooled 0.751); B4 **0.641 → 0.432**; C-ex-leaky keeps pooled 0.773 but EW-2 **0.383**. Report: `reports/m3_v2_protocol_rescore.md`.
- **2026-11-22 · Model 3 v2 step 0.** Live run tracker: `status.json` + `progress.jsonl`, `scripts/watch_run.py` (stall warning after 3 min). Tests: pct **50** and eta = elapsed after 2/4 units; `finish(ok=False)` sets `failed`.
- **2026-11-10 · Week 2 presentation rebuilt around demo videos.** `reports/validation2/AI_Workout_Coach_Week2.html` + `demo/week2/*.mp4` (montage, wrong-button, triceps failure, LOPO side-by-side). Open the HTML from `reports/validation2/` offline. Rebuild: `python scripts/docs/build_week2_deck.py`.
- **2026-11-10 · Week 2 presentation v2 (story order + Model 2 demo).** 16-slide deck: question → pipeline → station → our data → demo → results → it works → our mistake → why it fails (3 clips) → proof → adaptation → reps/HR → **Model 2 form demo** (EC3D, leave-one-person-out) → numbers → lessons. Demo videos now use the same vote rule as the reported numbers (no more 'No exercise' while the model is 94% sure); ✓/✗ font fixed; 2 new failure clips (lateral, rows). Build: `python scripts/docs/build_week2_deck.py` · videos: `scripts/docs/render_week2_demos.py`, `scripts/docs/render_form_demo.py` · talk notes: `docs/week2_talk.md`.
- **2026-11-10 · Week 2 demo videos.** Annotated own-phone demos in `reports/validation2/demo/week2/` (portrait overlay, HR, truth). Render: `python scripts/docs/render_week2_demos.py`.
- **2026-11-10 · Fix 5 (M1 diagnosis + LOPO).** Trajectory figure `own_m1_diagnosis.png`; RQ4 notes on triceps/lateral/situps/rows vs MM-Fit. LOPO adaptation (MM-Fit train + one person → other): partner **0.625 → 0.625** (n=8), yassine **0.75 → 0.917** (n=12). Zero-shot remains the main RQ4 result. Checkpoints `models/m1_transformer_pose_lopo_*.pt`.
- **2026-11-10 · Fix 4 (report hygiene).** Rounded RQ4 numbers (macro-F1 **0.511**); HR/Spark tables eval-only; `no_exercise_detected` when all windows are non_activity (n=2 eval); per-set table in `rq4_own.md`; clock RTT medians **3.5 ms** (not “tens of ms”); Spark `segmentation_failed` (4 sets) excluded from velocity medians.
- **2026-11-10 · Fix 3 (honest live latency).** Cached “0.84 s” skipped MediaPipe. Full pose mean **13.1 s**; live_fast (every 2nd frame + 480px) mean **7.8 s**, exercise match 3/3. Form hidden until calibrated (`--show-form`). Docker Kafka daemon down — not claimed. `experiments/20261110_station_latency/`.
- **2026-11-10 · Fix 2 (test isolation).** Quick-trains honour `AWC_MODELS_DIR` / `AWC_EXPERIMENTS_DIR` and write `*_quick` checkpoints under tmp in pytest. Stray quick folders removed; B5 retrain: risk AUC **0.599 → 0.760 ± 0.009** (matches `reports/m3_results.md`).
- **2026-11-10 · Fix 1 (verified reps).** Station no longer defaults reps/RPE to 10; Save set requires a typed count. Review UI: `python scripts/review_reps.py` → `data/own_reps_verified.csv`. Manifest keeps `reps_typed` / `reps_source`; eval MAE uses **verified only**. Typed-default MAE **3.17** is provisional (not a count) until review finishes.
- **2026-11-10 · Weeks 1–2 complete (own data).** Gym station capture decision locked; week1/week2 reports refreshed; slides updated; tag `v1.2`. Key RQ4 own: M1 set acc **0.70** [0.48, 0.85], macro-F1 **0.51**, rep MAE **3.17** (typed default — provisional), M2 P(correct) **0.06**, Spark own **269** reps, live analysis **0.84/0.03/0.03 s**.
- **2026-11-10 · Step 2.6b.** Station post-set analysis (background): pose → M1 → reps → M2 → HR → `data/interim/own_live/…/analysis_setNN.json`; shown on the control page (never into `sets.csv`). Latency on 3 cached sets: **0.84 / 0.03 / 0.03 s** (cold model load then warm). Optional `--kafka`. Demo: `docs/demo.md`.
- **2026-11-10 · Step 2.5b.** Own Spark rep table: **269** rows, 22 sets, 2 people → `data/interim/own_rep_table.parquet` (speed vs first 2 reps, velocity loss). `python -m awc.bigdata.history --own`.
- **2026-11-10 · Step 2.4c.** RQ4 on own videos (pose-only transformer): set accuracy **0.70** (14/20, Wilson 95% [0.48, 0.85]), macro-F1 **0.51**; yassine 0.75 / partner 0.625; rep MAE **3.17** (exact 22%, ±1 50%, n=18); M2 mean P(correct) on correct squats **0.06** (false-alarm check). Wrong-button: M1 agreed with note on 2/3. Report: `reports/rq4_own.md`.
- **2026-11-10 · Step 2.4b-own.** MediaPipe pose for **22**/22 own sets → `data/interim/own/`; mean person-detect **95.7%** (Nov 9 lunges test set 22% — poor framing); HR join ±2 s; figure `reports/figures/own_pose_check.png`. `python scripts/process_recording.py --all --workers 4`.
- **2026-11-10 · Step 2.4a.** Own-recordings manifest `data/own_manifest.csv`: **22** sets (20 eval + 2 test), 2 people, 9 exercises; note wins over button (3 wrong-button corrections); HR coverage + `hr_ok` per set. RPE/weight ignored (RPE≈10, body weight typed). Rebuild: `python scripts/own_manifest.py --print`.
- **2026-11-09 · Gym station.** iPhone Safari → laptop over HTTPS/WebSocket (`python -m awc.station`); live chunk upload to `data/raw/own_recordings/`; BLE or Pulsoid HR; clock sync; control UI + QR. Docs: `docs/gym_station.md`. Check: `scripts/station_check.py`.
- **2026-11-10 · Gym station v2.** Certificate re-issued automatically at start for the current IPs + iPhone hotspot range (same root CA, nothing new on the phone); 4-digit PIN for the phone page, control page laptop-only. Video uploaded live again (ordered retry queue, `set_done` after the last piece), remuxed to a normal MP4, frame times from the video's own timestamps + recorder start (yesterday's real iPhone clip: 332 frames, 30.0 fps; the old 360-vs-332 mismatch is gone). Smooth live view via WebRTC with JPEG fallback. Faster BLE reconnect + drop counter (Nov 9 link dropped about every 30 s). Firewall rule must allow Public networks.
- **2026-11-07 · Final report + week 2–3 slides.** `reports/AI_Workout_Coach_Final_Report.pdf`, `reports/validation2/AI_Workout_Coach_Week2-3.html`. Tag `v1.1`.
- **2026-11-07 · Step 2.4b.** RQ4 on w00/w12/w13/w20 with auto sync. Only **w20** sync≥70% (10/12); w00/w12/w13 marked † and excluded from mean. Auto vs measured on w20: mean |Δ| **1.42** frames. Table: `reports/rq4_first_look.md`.
- **2026-11-07 · Step 3.3b.** Coach consumes Kafka `pose.keypoints` / `watch.hr`, publishes `coach.events`. Two w20 demos (seek frame 2100): median **model 0.83 ms**, median **e2e 75 ms** (p90 e2e ~831 ms). **Slow down at rep 1 still present** (early risk ~0.40–0.45 > slow_thresh). Commands: `docs/demo.md`. Metrics: `experiments/20261107_coach_kafka/`.
- **2026-11-07 · Step 3.2b.** Fair B1 continuous AUC **0.751** (was 0.500). B4 **0.641 ± 0.022** — does **not** beat B1 or exercise-only control (**0.773**). RQ2/RQ3 still negative for B4. Old “beats apps” claim withdrawn. Table: `reports/m3_results.md`.
- **2026-11-07 · Step 3.1b.** Breakdown is **speed-only** (`use_form=False`); risk stays 1 from breakdown−2 to end of set. Squats breakdown rate **0.42** (was ~100% with form). Extreme: **jumping_jacks** rate **0.018** (< 5%) — reported here, not hidden. Stats: `data/processed/m3/breakdown_stats.json`.
- **2026-11-07 · Step 3.5.** Fresh `pytest -q` green; coach replay run twice; tag `v1.0`.
- **2026-11-07 · Step 3.4.** `reports/results.md` + `reports/final_report.md` (limits: no own data, no RPE, within-session baseline, shared speed label, watch untested, MM-Fit reps assumed correct).
- **2026-11-07 · Step 3.3.** Replay coach on w20 (text, `--no-voice`): median latency rep→message **< 1 ms** offline; voice path present but optional. `experiments/20261107_coach_replay/`.
- **2026-11-07 · Step 3.2.** Model 3 B1–B5 on test_unseen: B4 AUC **0.803** (does **not** win). RQ2: B4 0.803 vs B3 0.814; RQ3: B4 0.803 vs B2 0.884; B4 beats B1 (0.50). Table: `reports/m3_results.md`.
- **2026-11-07 · Step 3.1.** Model 3 set sequences from MM-Fit only: 615 sets (train 300 / val 86 / test_unseen 139). Labels: fatigue position, breakdown (speed −20% or form_score < 0.5), risk (breakdown within 2 reps). General + personal norms; no RPE; causal features.
- **2026-11-07 · Step 2.6.** Week 2 package in `reports/week2.md` (M2 conclusion, Kafka, RQ4 w20, rep table, data-source change).
- **2026-11-07 · Step 2.5.** Spark rep table: **5,918** MM-Fit reps, 616 sets; within-session baselines (`Window.partitionBy(session, exercise).orderBy(set_idx).rowsBetween(unboundedPreceding, -1)`); `has_baseline` rate 0.67. No RPE. Cross-session pseudo-users skipped (time). Summary: `data/processed/rep_table_summary.json`.
- **2026-11-07 · Step 2.4.** RQ4 on raw MM-Fit `w20` RGB → MediaPipe vs dataset pose (extra `test_unseen` videos w00/w12/w13 left downloading; shrunk to w20). Sync: 8/10 sets within 3 frames. M1 macro-F1 pose-only **0.85 → 0.80**; pose+IMU **0.66 → 0.48**. Rep MAE **0.93 → 1.56**. Model 2 RF mean P(correct) on squat/lunge (no form labels): 0.08 / 0.14. Table: `reports/rq4_first_look.md`.
- **2026-11-07 · Step 2.3.** Kafka via Docker `apache/kafka` (KRaft binaries blocked: `wmic` missing on this Windows). Replay of `w20_rgb.mp4` + `w20_sw_l_hr`: pose **29.8 msg/s** median latency **48 ms**; HR **0.79 msg/s**, **19 ms**. Sink writes under `data/interim/replay/` only. Live Galaxy Watch link is optional and **untested**. Setup: `docs/kafka_setup.md`. Metrics: `experiments/20261107_kafka_replay/`.
- **2026-11-07 · Plan revision.** One teammate was injured, so we have **no own sessions** and will not invent any. Validation uses MM-Fit RGB video (Zenodo 7672767) plus watch IMU/HR instead; personal baselines become within-session (earlier sets of the same exercise); RPE is dropped everywhere. Details in `docs/PLAN.md` §6.
- **2026-11-04 · Step 2.2.** Model 2 LOSO at 45° (mean ± std): ST-GCN squat **55.6 ± 12.4%**, lunge 68.5 ± 8.2, plank 70.2 ± 19.1; 2D random forest squat **53.8 ± 6.1%**, lunge 71.6 ± 19.3, plank 82.8 ± 7.3; angle LSTM squat 33.3 ± 11.5. ST-GCN beats the 2D RF on squat and clears the old 53% mark, but the RF wins on lunge and plank. Same-setup 3D RF (separate row): squat 55.8, lunge 82.6, plank 91.5. Authors' 90.9% is context only. Train minutes: ST-GCN 73.3, LSTM 14.9, RF 0.2. Table in `reports/m2_benchmark.md`.
- **2026-11-04 · Step 2.1.** EC3D rep dataset: 362 reps after dropping 9 unknown squats (squat 132, lunge 127, plank 103). 4 people, leave-one-person-out. Reps are 24–208 frames long (median 78), stored once in `data/processed/m2_reps.npz` (7,732,955 bytes) and resampled to 64 frames in the dataset.
- **2026-10-24 · Gym recorder (step 1.2, phone side).** Phone web app `docs/gym/index.html` (Chrome on the Poco X3 Pro): films each set, logs Galaxy Watch 7 heart rate over Bluetooth for the whole session (watch app *Heart for Bluetooth*; Pulsoid as fallback), RPE / reps / form tapped after each set, everything on the phone clock, saved to Downloads. `scripts/import_phone_session.py` converts a session into `data/raw/own_recordings/`. Tested end to end in demo mode: real Chrome MP4 at 30.2 fps, frame clock within one frame. Not yet tried on the real watch. Guide: `docs/gym_guide.md`. 42 tests pass.
- **2026-10-24 · Fixes after review.** Rep counter: lunges and curls were counted as half (alternating limbs); the counter now uses an exercise-specific signal. Macro MAE **1.35 → 0.49** on 616 MM-Fit sets (target 0.50 met); lunges 3.10 → 0.02, curls 5.07 → 0.46; public videos 3.67 → 1.95. Recorder: reader thread timestamps frames on arrival, video written at the measured fps, filming no longer pauses for set details (RPE is a key press, the rest is typed after the session); `extract_pose(..., frame_times_ms=...)` uses `frames.csv` as the clock. 40 tests pass. Exact package versions in `requirements-lock.txt`.
- **2026-10-23 · Public videos (stand-in for step 1.2 sessions).** 135 RepCount-A gym videos through MediaPipe → Model 1 → rep counter (`reports/public_videos.md`). Pose-only transformer: 80.8% of videos right on squats, pushups, situps and jumping jacks. The pose + IMU transformer falls to 67.9% without the watch. Rep counting MAE: squats 1.22, pushups 8.19. Own recordings are still needed before week 3.
- **2026-10-22 · Step 1.6.** Validation package in `reports/week1.md`. Best Model 1 is a transformer on pose + watch IMU: macro-F1 **0.880** on people it has never seen (target 0.85), accuracy 0.950. Rep counting macro MAE **1.35** (target 0.50): squats 0.28, bicep curls 5.07. Spark sync of 1,460,366 rows: 57.7 s / 40.9 s / 37.1 s on 1 / 2 / 4 cores.
- **2026-10-22 · Step 1.5.** Nine Model 1 runs in `reports/m1_benchmark.md`. Unseen macro-F1 from 0.746 (LSTM, IMU only) to 0.880 (transformer, both). Rep counting on all 616 MM-Fit sets in `reports/rep_counting.md`.
- **2026-10-22 · Step 1.4.** 32,421 windows of 90 frames (train 15,756, val 3,468, test seen 5,411, test unseen 7,786). All 11 classes are in the train split. `non_activity` is 11,628 of the train windows.
- **2026-10-22 · Step 1.3.** Synced Parquet: 21 sessions, 1,460,366 rows, 99.8% of frames have watch IMU, 81.1% have heart rate (w05, w10 and w18 have none).
- **2026-10-22 · Step 1.2.** Recorder and protocol are in place. Heart-rate source is not chosen yet: the phone and the watch were not connected, so no latency was measured. Own sessions recorded: **0**.
- **2026-10-22 · Step 1.1.** Temurin 17.0.20.1, Hadoop winutils 3.3.6, Spark helper, experiment folders. `pytest`: 26 passed.
- **2026-10-22 · Planning.** Three-week implementation plan with tests and acceptance checks per step (`docs/PLAN.md`, rebuild the PDF with `python scripts/docs/build_plan_pdf.py`).
- **2026-10-07 · Step 1.** Clean project structure, `awc` Python package, MM-Fit and EC3D loaders, data sanity tests, analysis scripts moved to `scripts/analysis/`; one-page overview in `reports/Project_Structure.pdf`.
- **2026-10-07 · Step 0.** Validation presentation (`presentation/index.html`) and briefing (`reports/AI_Workout_Coach_Briefing.pdf`). First measurements on the real data, see *Results so far*.


</details>

## Tools

All free: Python, PyTorch, MediaPipe, Apache Kafka, Apache Spark, pandas, scikit-learn, OpenCV.
