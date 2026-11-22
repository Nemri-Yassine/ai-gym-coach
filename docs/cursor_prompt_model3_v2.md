# Cursor prompt · Model 3 v2 (fatigue / breakdown early warning)

> Paste everything below the line into Cursor (Agent mode). Work one step at a time, in order.
> After every step: run the tests, commit, update the tracking file, then continue.

---

## 0 · Who you are and what this is

You are working in the repo **AI Workout Coach** (Deep Learning & Big Data course, pair project).
Pipeline: phone camera + Galaxy Watch 7 → pose (MediaPipe) → Kafka → Spark rep table →
**Model 1** (exercise + reps) → **Model 2** (form good/bad) → **Model 3** (fatigue / risk of breakdown → "slow down" / "stop" alert) → voice coach.

Models 1 and 2 were just improved (Model 2 v2: 7 exercises on real gym people, Mendeley dataset, commit `3cdcdb3`).
**Model 3 is the project's own contribution and is now the weakest part.** Your job is Model 3 v2.

Python env: the venv is at `C:/awc_tmp/venv` (junction, because the project path has spaces).
Activate it before anything: `C:/awc_tmp/venv/Scripts/activate`. Rules in `.cursor/rules/awc.mdc` still apply.

### 0.1 Where Model 3 is today (read these files first)

| File | What it does |
|---|---|
| `src/awc/features/fatigue_dataset.py` | per-set sequences from `data/processed/rep_table.parquet` + `baselines.parquet`; features `duration_s, rom, mean_speed, form_score, hr_end, hr_rise, rep_frac, time_since_start` + masks; label `breakdown_index` = first rep with speed drop ≥ 20 % vs first 2 reps; `risk` = 1 from breakdown−2 to end of set |
| `src/awc/models/m3_fatigue.py` | `M3Model` 1-layer GRU (hidden 32), two heads (fatigue, risk); `rule_baseline_alert` (B1) |
| `src/awc/training/train_m3.py` | trains B1–B5 on MM-Fit (train / val / test_unseen, seeds 42–44), Youden or ≤1 FA threshold on val |
| `src/awc/coach/policy.py` | `Policy.decide(risk, form_mistake, form_prob)` with fixed 0.7 / 0.4 thresholds |
| `src/awc/training/tracking.py` | `new_run`, `save_metrics`, `seed_everything` |
| `reports/m3_results.md` | current results (read it fully) |
| `docs/ENHANCEMENT_PLAN.md` Phases 2, 3, 6 | the plan this prompt implements |
| `data/interim/own_rep_table.parquet` | our own recordings, 269 reps, 22 sets, 2 people (`yassine`, `partner`) |

Current numbers (MM-Fit `test_unseen`, 5 sessions, 139 sets):

| Variant | Risk AUC |
|---|---:|
| B1 speed rule (continuous) | 0.751 |
| B2 general + HR | 0.729 ± 0.029 |
| B3 personal, no HR | 0.689 ± 0.026 |
| **B4 personal + HR (ours)** | **0.641 ± 0.022** |
| B5 general, no HR | 0.760 ± 0.009 |
| Control: exercise one-hot + rep position | **0.773** |

### 0.2 Why it fails (the problems you must fix, not hide)

1. **Circular label.** The breakdown label is defined from speed, and speed is an input and is what B1 uses. A model can only "learn" the rule back.
2. **Wrong evaluation for the claim.** The claim is "warn *before* the breakdown". The AUC mixes in reps *after* the breakdown (easy positives) and differences *between* exercises (curls break down 75 % of the time, jumping jacks 2 %). That is why "exercise + rep position" beats everything.
3. **Personal baseline is meaningless on MM-Fit.** There is no proven session→person map, so "personal" = earlier sets of the same exercise in the same session. Set 1 has no baseline. This is why B3/B4 got worse.
4. **Tiny test set.** 5 sessions, 139 sets. Differences of 0.02–0.05 AUC are noise unless shown with confidence intervals.
5. **Own data cannot yet test fatigue.** Every own set has RPE 10 (no variance), 1–2 sets per exercise, 2 days. No cross-session baseline is possible yet.

### 0.3 Hard rules (every step)

- **Never tune, select or threshold anything on `test_unseen`, `test_seen`, or our own test sessions.** Selection and thresholds come from `val` (or from inner CV folds on train only).
- **Every number is reported old → new** where an old number exists.
- **Every training run goes through the tracking system of Step 0** (no silent runs). The user gets impatient with long silent runs.
- **Quick mode first.** Every training script gets `--quick` that finishes in < 2 min; run it, check it, then run full.
- **Parallelise** seeds / folds / variants with `joblib.Parallel(n_jobs=-1)` (or `concurrent.futures`) when they are independent. Keep `torch.set_num_threads(1)` inside workers.
- Features at rep *t* use only reps ≤ *t* (causal). Add a test for it.
- Commit after each step with message `Model 3 v2 · Step N: <what>`.
- Update the README log (`README.md` → `### Log`) with one dated line per step: what changed + key number.
- Work on a new branch: `git checkout -b model3-v2` (from the current HEAD).
- If a target is not reached, **say so** in the report. A clean negative result is acceptable; a hidden one is not.

---

## Step 0 · Training tracking (do this first, ~30 min)

**Goal:** every training run can be watched live, by you and by the user, while it runs.

### 0.A Run tracker

Extend `src/awc/training/tracking.py` (keep the existing functions working):

```python
class RunTracker:
    """Live progress for one experiment folder."""
    def __init__(self, run_dir, total_units: int, unit_name="job"): ...
    def log(self, **fields): ...          # append one JSON line to progress.jsonl (+ timestamp, elapsed_s)
    def unit_done(self, name, **metrics): ...  # increments done count, updates status.json, prints one line
    def set_phase(self, phase: str): ...  # e.g. "build_dataset", "train", "calibrate", "evaluate"
    def finish(self, ok=True, error=None): ...
```

- `experiments/<date>_<name>/progress.jsonl`: one line per epoch / fold / variant, e.g.
  `{"t":"2026-11-22T14:03:11","elapsed_s":42.1,"phase":"train","variant":"gru_v2","seed":43,"fold":2,"epoch":7,"train_loss":0.41,"val_auc_ew":0.71}`
- `experiments/<date>_<name>/status.json` (overwritten, small): `state` (`running|done|failed`), `phase`, `done`, `total`, `pct`, `elapsed_s`, `eta_s`, `best_so_far` (`{"metric":"val_macro_ew_auc","value":0.72,"by":"hgb seed 42"}`), `last_update`, `pid`.
- stdout: one flushed line per unit, e.g. `[m3v2] 7/24 (29%) gru_v2 seed=43 fold=2 val_ew_auc=0.712 | elapsed 1m42 eta 4m10`. Use `print(..., flush=True)`.
- On an exception: `finish(ok=False, error=traceback)` so `status.json` says `failed` with the error. Wrap the main in `try/except`.
- Works from joblib workers: workers return results, the **parent** process calls `unit_done` (no concurrent writes to the same file).

### 0.B Watcher

`scripts/watch_run.py`:

```bash
python scripts/watch_run.py                 # newest experiments/* folder that has status.json
python scripts/watch_run.py <run_dir>       # a specific run
python scripts/watch_run.py --once          # print status once and exit (for you, Cursor)
```

Prints: state, phase, progress bar, elapsed/ETA, best so far, the last 5 lines of `progress.jsonl`. Refreshes every 5 s unless `--once`. If `last_update` is older than 3 min and state is `running`, print `STALLED?`.

### 0.C How you (Cursor) run training from now on

1. Start the full run **in the background** and redirect output to the run folder:
   `python -m awc.training.train_m3_v2 --all > experiments/_last_m3v2.log 2>&1` (background terminal).
2. Right after starting, and then every few minutes, run `python scripts/watch_run.py --once` and tell the user in one line: phase, % done, ETA, best val metric so far.
3. If `status.json` says `failed` or `STALLED?`: read the log, fix, rerun quick, then full.
4. When done: read `metrics.json`, write the step's results into the report and the tracking file (0.D).

### 0.D Task tracking file

Create `docs/m3_v2_tracking.md` and keep it current. One table, one row per step of this prompt:

| Step | Status (todo / running / done / blocked) | Run folder | Key result (val, then test) | Commit | Notes / problems |

Update it at the start (`running`) and end (`done`) of every step. The user reads this file to know where you are.

**Tests:** `tests/test_tracking.py`: tracker writes `progress.jsonl` and `status.json`, `pct`/`eta` correct after 2 of 4 units, `finish(ok=False)` sets `failed`. Use `tmp_path` and `AWC_EXPERIMENTS_DIR`.

**Commit:** `Model 3 v2 · Step 0: live run tracking (status.json, progress.jsonl, watch_run)`.

---

## Step 1 · Freeze the evaluation protocol (before looking at any new number)

**Goal:** an evaluation that matches the claim "warn before breakdown", with honest error bars.

### 1.A Write the definitions first

Add a section `### Model 3 v2 evaluation protocol (frozen 2026-11-22)` to `docs/PLAN.md` with exactly these definitions, then commit **before** computing new numbers:

1. **Early-warning target (EW-h)**, horizon h ∈ {1, 2} (h = 2 is the headline):
   - For a set with breakdown at rep *b*: reps *t* with *b − h ≤ t < b* are **positive**; reps *t < b − h* are **negative**; reps *t ≥ b* are **excluded** (the breakdown already happened, warning is useless).
   - For a set with no breakdown: all reps are negative.
   - Reps 0 and 1 are excluded everywhere (they define the speed reference).
2. **Macro within-exercise AUC (headline metric):** AUC of the EW-2 target computed **per exercise** (only exercises with ≥ 5 positives and ≥ 5 negatives in that split), then the unweighted mean. Also report the pooled AUC, but it is not the headline.
3. **Set-level metrics at the operating point** (threshold from val, Step 5): % of breakdown sets warned ≥ 1 rep before *b*, median lead (reps), false alarms per session. A false alarm = the first alert in a set fires in a no-breakdown set, or at *t < b − h* in a breakdown set (count at most one per set).
4. **Uncertainty:** 95 % bootstrap CI, resampling **sets** (1,000 resamples, seed 0). Paired bootstrap for differences (same resampled sets for both models): report Δ and its CI and the fraction of resamples where Δ ≤ 0.
5. **Controls (must be in every table):**
   - `C-pos`: logistic regression on **causal** position only: `rep_idx` and `time_since_start` (never `rep_idx / n`: the set length `n` is not known live).
   - `C-ex`: exercise one-hot + causal position (the old control, made causal).
   - `B1`: continuous speed-loss score `1 − speed_t / mean(speed_0, speed_1)`.
   - `B1-trend`: B1 plus slope of speed over the last 3 reps (a stronger rule; logistic regression on 2 features).
   > Note: the old control used `rep_idx/(n−1)`, which uses the future set length. Say this in the report: part of its 0.773 came from that leak.
6. **Data splits:**
   - **Official split** (headline, comparable with v1): train = MM-Fit train, model/threshold selection = val, test = `test_unseen`.
   - **Session-grouped 5-fold CV over all 21 MM-Fit sessions** (secondary, for stabler numbers): `GroupKFold` by session; inside each training fold, hold out 3 sessions as inner val for early stopping / thresholds. Report mean ± std over folds and the pooled-out-of-fold bootstrap CI.

### 1.B Implement it

- `src/awc/evaluation/m3_eval.py`: `ew_targets(n, b, h)`, `macro_within_exercise_auc(df)`, `set_level_alerts(df, thr, h)`, `bootstrap_ci(df, metric_fn, n=1000)`, `paired_bootstrap(df_a, df_b, metric_fn)`.
  The input everywhere is a **per-rep predictions table** with columns: `session, exercise, set_id, rep_idx, n_reps, breakdown_i, score, split, model, seed, fold`.
- Every Model 3 run (old and new) must save `predictions.parquet` in its run folder in that format. This is what makes re-scoring possible without retraining.
- `tests/test_m3_eval.py`: EW target on a hand-made set (b=5, h=2 → reps 3,4 positive, 2 negative, 5+ excluded); a perfect score gives macro AUC 1.0; a constant score gives 0.5; an exercise with too few positives is skipped; bootstrap CI contains the point estimate.

### 1.C Re-score v1 under the new protocol

Retrain B1–B5 and the controls with the existing `train_m3.py` (add `--save-preds`), then score them with `m3_eval.py`. Output `reports/m3_v2_protocol_rescore.md`: old pooled AUC → new macro EW-2 AUC with CI, for B1–B5 and all controls. This is the **honest v1 baseline** that v2 must beat.

**Commit:** `Model 3 v2 · Step 1: frozen early-warning protocol + v1 re-scored`.

---

## Step 2 · Labels that are not circular

**Goal:** a target the model cannot get by copying its own speed input.

Implement in `src/awc/features/fatigue_dataset.py` (keep the old label as `label_v1`):

1. **Sensitivity of the speed label:** breakdown threshold at 15 / 20 / 25 % (`--speed-drop`). Report breakdown rate per exercise for each in `data/processed/m3/breakdown_stats_v2.json`.
2. **Robust breakdown (headline label, `label_v2`):** breakdown at rep *b* only if speed loss ≥ 20 % **and** it persists (rep *b+1* also ≥ 15 % loss, or *b* is the last rep). Single slow reps (a pause, a hesitation) no longer count. Reference speed = **median** of reps 0–2 instead of mean of 0–1 if the set has ≥ 6 reps. Write the exact rule in the docstring and in PLAN.md.
3. **Forecasting target (auxiliary, not circular by construction):** `vl_next_k` = velocity loss of rep *t+k* (k = 2) relative to the reference, available only when *t+k* exists. The model sees reps ≤ *t* and predicts the future. Evaluate with Spearman and MAE; compare against "persistence" (predict `vl_t`) and "linear trend extrapolation from the last 3 reps" baselines.
4. **Independent check with Model 2 (optional, only if Step 2.1–2.3 are done and time allows):** on the 4 MM-Fit sessions with MediaPipe pose from video (`data/interim/mmfit_video/w00, w12, w13, w20.parquet`), run the Model 2 v2 gym model (`models/m2_gym.pickle`, exercises it knows) per rep and test: is P(bad form) higher **after** the speed breakdown than before it (paired, per set)? This checks that the speed label means "the movement degrades", not just "slower". Report it, do not use it as a training label (only 4 sessions, and only for exercises Model 2 knows).

**Tests:** robust rule ignores a single slow rep; `vl_next_k` is NaN at the last k reps; labels never use rep > t+k.

**Commit:** `Model 3 v2 · Step 2: robust breakdown label + forecasting target`.

---

## Step 3 · Features v2 (causal)

**Goal:** features that describe fatigue *dynamics*, not exercise identity.

New module `src/awc/features/fatigue_features_v2.py`, function `build_features_v2(set_df, session_df) -> DataFrame` (one row per rep). All features at rep *t* use reps ≤ *t* and earlier sets only.

1. **Relative to set start** (velocity-based-training style):
   `speed_rel` = speed_t / ref (ref = median of reps 0–1, or 0–2 when available), `duration_rel`, `rom_rel`, `vl_t` = 1 − speed_rel.
2. **Trend:** slope of `speed_rel` over the last 3 reps (and last 5), rep-to-rep Δ speed, cumulative velocity loss, max loss so far, number of reps so far with loss > 10 %.
3. **Variability:** rolling std of duration over the last 3 reps (fatigue → irregular tempo), ROM drop vs best ROM so far.
4. **Heart rate (MM-Fit `sw_l_hr`, ~1 Hz; missing in w05, w10, w18 → mask):**
   `hr_now − hr_set_start`, HR slope over the last 10 s, `hr_set_start − hr_session_min` (how far from rest), **recovery before this set** = HR drop during the previous rest (HR at end of previous set − HR at start of this set) / rest duration, `hr_mask`.
5. **Session context:** index of this set within the exercise, rest time since the previous set (s), total reps done in the session so far, total reps of the same exercise so far, minutes since session start.
6. **Within-session personal reference** (what B3/B4 tried, done properly): this set's rep-0 speed / rep-0 speed of the first set of the same exercise in the session (`has_prev_set` mask when it is set 1). This measures across-set fatigue.
7. **Exercise:** one-hot, kept **separately** so you can train with and without it (ablation).
8. Normalisation: z-score with stats from **train only**, saved to `data/processed/m3/stats_v2.json`.

Use the Spark rep table (`data/processed/rep_table.parquet`) as input; if a new column needs session-wide aggregation (rest time, cumulative reps), compute it **in Spark** in `src/awc/bigdata/history.py` (`--m3-v2-features`) so the big-data part stays real, and write `data/processed/m3/features_v2.parquet`. Print counts per split.

**Tests:** `tests/test_fatigue_features_v2.py`: changing rep *t+1* never changes any feature at rep *t*; `hr_mask=0` rows have HR features = 0; first set has `has_prev_set=0`; rest time ≥ 0.

**Commit:** `Model 3 v2 · Step 3: causal fatigue features v2 (trend, HR recovery, session context)`.

---

## Step 4 · Models v2 and the benchmark

**Goal:** find what actually works on small data, with the right comparison.

New script `src/awc/training/train_m3_v2.py` (uses `RunTracker`, saves `predictions.parquet`, `metrics.json`, `config.json`, model files under `models/m3v2_<name>.*`).

### 4.A Model families (all predict EW-2 risk per rep)

| Name | Model | Notes |
|---|---|---|
| `lr` | logistic regression, L2, class_weight balanced | C chosen on val |
| `hgb` | `HistGradientBoostingClassifier` | small grid on val: max_depth {3,5}, learning_rate {0.05,0.1}, max_iter {200,400}, `class_weight="balanced"` |
| `gru_v2` | GRU over the rep sequence, hidden 16, dropout 0.3, weight decay 1e-3, early stopping on val macro EW AUC, BCE with pos_weight; auxiliary head = `vl_next_2` regression (MSE, weight 0.3) | 3 seeds |
| `tcn` | tiny causal 1-D CNN (2 layers, kernel 3, causal padding), same heads | 3 seeds; deep-learning alternative |

Loss / label for training = EW-2 (with reps ≥ b excluded, same as evaluation).

### 4.B Ablations (on the best family by val, and on `lr` for readability)

| Variant | Inputs |
|---|---|
| V-full | all Step 3 features |
| V-noHR | without HR features (RQ2: does heart rate help?) |
| V-noPersonal | without the within-session personal reference (6.) and set index (RQ3) |
| V-noEx | without exercise one-hot (does it generalise across exercises?) |
| V-speedOnly | only speed features (1. + 2.) |

Keep the names B1–B5 in the report as a mapping to the old variants so the story stays continuous (B2 ≈ V-full general, B4 ≈ V-full with personal, etc.). Write the mapping table explicitly.

### 4.C Runs

- Official split: every model × variant × seed. Then session-grouped 5-fold CV for the top 3 configurations + all controls.
- Parallelise over (model, variant, seed, fold) with joblib. Total units go into `RunTracker(total_units=...)`.
- `--quick`: 1 seed, 3 epochs, 2 variants, 1 fold.

### 4.D Output

`reports/m3_v2_benchmark.md`:
- Main table: model × variant → val macro EW-2 AUC, test macro EW-2 AUC [95 % CI], pooled AUC, per-exercise AUC columns.
- Controls in the same table (C-pos, C-ex, B1, B1-trend).
- Paired bootstrap: best model vs B1-trend, vs C-ex; V-full vs V-noHR (RQ2); V-full vs V-noPersonal (RQ3). Δ, CI, p(Δ≤0).
- Forecasting: Spearman / MAE of `vl_next_2` for gru_v2, tcn vs persistence and trend baselines.
- Session-grouped CV table.
- Old (v1, from Step 1.C) → new for every row that has an old value.
- Feature importance for `hgb` (permutation importance on val) and `lr` coefficients: which signals matter?

**Commit:** `Model 3 v2 · Step 4: LR / HGB / GRU / TCN benchmark with ablations`.

---

## Step 5 · Calibration and the alert operating point

1. Calibrate the selected model's probabilities on val (isotonic if ≥ 200 val positives, otherwise Platt). Report Brier score and a reliability plot (`reports/figures/m3v2_reliability.png`) before/after.
2. Choose the **stop threshold** on val: the lowest threshold with ≤ 1 false alarm per session (definition from Step 1.A.3). Choose the **slow-down threshold** as the threshold with ≤ 3 false alarms per session.
3. On test: % of breakdown sets warned ≥ 1 rep ahead, median lead (reps and seconds), FA per session, with bootstrap CIs. Same numbers for B1 at 25 % and B1-trend at their own val-chosen thresholds.
4. Save `models/m3v2_selected.json` with: model file, feature list, normalisation stats path, calibrator, both thresholds, horizon, label rule, git commit. The coach will load **only** this file.

**Commit:** `Model 3 v2 · Step 5: calibration + val-chosen alert thresholds`.

---

## Step 6 · Coach integration (policy v2)

Update `src/awc/coach/policy.py` (keep the old class as `PolicyV1` for comparison):

1. No fatigue cue before rep 3 (warm-up gating).
2. "Stop" only if calibrated risk ≥ stop threshold for **2 reps in a row** (hysteresis). "Slow down" if ≥ slow threshold. At most one message per rep, 2-rep cooldown after any message.
3. Form cue (from Model 2 v2) only if its confidence ≥ 0.6 **and** the same verdict on 2 consecutive reps / windows.
4. Thresholds come from `models/m3v2_selected.json`, never hard-coded.
5. Wire it into the replay coach and the station post-set analysis (`src/awc/coach/live.py`, `src/awc/station/analyze.py`): per rep compute features v2 → Model 3 v2 → policy v2.
6. Replay test on MM-Fit `w20` (test_unseen) and on one own session: number of messages per set, when "stop" fires vs the labelled breakdown. Table in the report.

**Tests:** gating (no cue at rep 0–2), hysteresis (one high rep alone does not stop), cooldown, thresholds loaded from the JSON.

**Commit:** `Model 3 v2 · Step 6: coach policy v2 (gating, hysteresis, val thresholds)`.

---

## Step 7 · Our own recordings

### 7.A What can be done now (no new recordings)

Run Model 3 v2 on `data/interim/own_rep_table.parquet` (sets with `use == True`, not `segmentation_failed`):
- per set: predicted risk curve, B1 curve, measured velocity loss, whether a robust breakdown happens, RPE.
- Report honestly: all own sets have RPE 10 and 1–2 sets per exercise, so **no RPE correlation and no cross-session baseline can be measured yet.** Say that in one sentence.
- Check: is the label rule even sensible on our sets? (e.g. `tricep_extensions` median velocity loss −1.15 → speed *increases*: probably a segmentation / speed-signal problem; list such exercises and exclude them from Model 3 with a reason).

### 7.B What must be recorded (write it, do not wait for it)

Write `docs/m3_recording_plan.md` for the user, short and concrete:
- Per person, **≥ 3 sessions on different days**, same exercises each time: squats, push-ups, bicep curls (these have the most breakdowns in MM-Fit), lunges if possible.
- Per exercise **3 sets with 90 s rest**, set 1 at a light load (target RPE 5–6), set 2 moderate (RPE 7–8), set 3 **to near failure** (RPE 9). Varied RPE is the whole point: with everything at RPE 10 there is nothing to correlate.
- Type the real reps and the RPE right after each set in the gym app. Watch on the left wrist. Camera at 45°, whole body.
- Optional per session: resting HR in the first minute (sit still).

### 7.C Code that is ready for the new data (runs automatically once it exists)

- `scripts/analysis/m3_own_eval.py`: if ≥ 2 sessions per person exist, compute the **cross-session personal baseline** (rep-0 speed and HR rise of the same exercise in that person's **earlier** sessions) and compare general vs personal; Spearman(predicted end-of-set risk, RPE); fine-tune `lr`/`hgb` on own train sessions (time-ordered per person, last session = test). If the data is not there, print exactly what is missing (`need ≥2 sessions for yassine, found 1 day with fatigue sets`) and exit 0.
- Test with a small synthetic own table (`tests/test_m3_own.py`).

**Commit:** `Model 3 v2 · Step 7: own-data evaluation + recording plan`.

---

## Step 8 · Optional: external fatigue data (time-box 45 min, ask before downloading > 2 GB)

Search for a **free, openly downloadable** dataset (no access request, CC-BY or similar) with resistance-exercise repetitions and a fatigue measure (RPE per set, velocity per rep, or reps to failure), ideally with IMU or video. Write findings to `docs/m3_external_data.md`: name, link, licence, size, subjects, what labels, how it maps to our features, verdict (use / skip). Do **not** invent datasets; only list ones you opened and checked. If one fits, propose a Step 8b (train on MM-Fit + it, test on MM-Fit test_unseen) but do not run it without the user's OK.

---

## Step 9 · Report, page, and the final message

1. `reports/m3_v2.md`: story in this order — problem (circular label, wrong metric) → protocol → labels → features → benchmark with CIs → ablations (RQ2 HR, RQ3 personal) → calibration / operating point → coach behaviour → own data → limits. Old v1 → new for every number.
2. Honest conclusion block. Fill **one** of these, based on the numbers, not on what we hoped:
   - "Model 3 v2 beats the strongest rule (B1-trend) by X AUC, CI [..] excludes 0; heart rate adds / does not add Y."
   - "Speed dynamics alone are the strongest signal; the learned model matches but does not beat a trend rule; heart rate does not help at set level on MM-Fit. The contribution is the protocol + calibrated, hysteresis coach + personal-baseline pipeline ready for own data."
3. HTML benchmark page like Model 2's (`reports/m2_benchmark` style, light/dark): `reports/m3_v2_benchmark.html` with the main table, CI bars per model, per-exercise AUC heatmap, reliability plot, one replay timeline (risk curve + B1 + breakdown marker + coach messages) for one w20 set.
4. Update `reports/results.md` (via `src/awc/evaluation/collect.py`), README log and Progress table, `docs/m3_v2_tracking.md`.
5. Run the full test suite (`python -m pytest -q`); all tests must pass.

**Commit:** `Model 3 v2 · Step 9: report, benchmark page, results`.

### Final message to the user (paste this format in the chat at the end)

```
Model 3 v2 — done steps: 0..9 (or: stopped at N because ...)
Headline (test_unseen, macro EW-2 AUC [95% CI]):
  best model <name>: 0.xx [..]   B1-trend: 0.xx [..]   C-ex: 0.xx [..]   v1 B4 re-scored: 0.xx [..]
RQ2 (HR): Δ = ... [CI]   RQ3 (personal): Δ = ... [CI]
Operating point: warned ≥1 rep ahead X% of breakdown sets, FA/session Y
Own data: ...
Not reached / problems: ...
Files: reports/m3_v2.md, reports/m3_v2_benchmark.html, docs/m3_v2_tracking.md
Commits: <hashes>
```

---

## Targets (honest, may not be reached — report either way)

- Macro EW-2 AUC: best model ≥ B1-trend + 0.03, with the paired-bootstrap CI of Δ above 0.
- Best model ≥ C-ex (the causal exercise + position control).
- ≥ 40 % of breakdown sets warned ≥ 1 rep ahead at ≤ 1 false alarm per session.
- `vl_next_2` forecast: Spearman better than the persistence baseline.
- Own data (once recorded): Spearman(predicted end-of-set risk, RPE) ≥ 0.4.

## Order and rough effort

| Step | Effort | Needs new recordings? |
|---|---|---|
| 0 tracking | 30 min | no |
| 1 protocol + re-score | 2–3 h | no |
| 2 labels | 1–2 h | no |
| 3 features (Spark) | 2–3 h | no |
| 4 benchmark | 2–3 h (+ run time) | no |
| 5 calibration | 1 h | no |
| 6 coach | 1–2 h | no |
| 7 own data | 1 h now, more later | 7.C yes |
| 8 external data | 45 min, optional | no |
| 9 report + page | 2 h | no |

If time is short: 0 → 1 → 2 → 3 → 4 (lr + hgb + gru_v2 only, official split only) → 5 → 9.
