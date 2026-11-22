# Model 3 v2 benchmark

Run: `experiments/20261122_m3v2_benchmark`.
Headline: **macro within-exercise EW-2 AUC** on `test_unseen` (protocol frozen 2026-11-22).

**Caveat (label_v2):** the robust breakdown is rare. On `test_unseen` only **bicep_curls** (9 pos) and **pushups** (6 pos) meet the ≥5/≥5 rule for macro AUC. Val has only 9 EW positives total, so val “macro” often falls back to **pooled** EW AUC for model selection. CIs are wide. Old Step-1 numbers used **label_v1** breakdowns — not a like-for-like comparison.

## Mapping to v1 variants

| v2 | v1 story |
|---|---|
| V-full | ≈ B2 (general + HR) / B4 (with personal) |
| V-noHR | ≈ B5 / B3 (no HR) |
| V-noPersonal | RQ3 ablation |
| V-noEx | cross-exercise generalisation |
| V-speedOnly | ≈ speed rule features only |

## Main table

| Model | Val macro EW-2 | Test macro EW-2 [95% CI] | Pooled EW-2 | Old (v1 re-score) |
|---|---:|---:|---:|---:|
| lr_V-noPersonal | 0.813 ± 0.000 | 0.836 [0.465, 0.957] | 0.824 | — |
| lr_V-full | 0.789 | 0.821 [0.481, 0.955] | 0.827 | — |
| tcn_V-noHR | 0.787 ± 0.011 | 0.814 [0.514, 0.943] | 0.814 | — |
| lr_V-noHR | 0.752 | 0.799 [0.499, 0.953] | 0.831 | — |
| gru_v2_V-speedOnly | 0.680 ± 0.019 | 0.728 [0.517, 0.915] | 0.764 | — |
| hgb_V-noHR | 0.917 ± 0.006 | 0.726 [0.484, 0.921] | 0.840 | — |
| hgb_V-speedOnly | 0.852 ± 0.009 | 0.726 [0.590, 0.897] | 0.792 | — |
| gru_v2_V-noHR | 0.819 ± 0.011 | 0.724 [0.439, 0.897] | 0.801 | — |
| tcn_V-full | 0.802 ± 0.015 | 0.698 [0.367, 0.901] | 0.774 | — |
| lr_V-noEx | 0.714 | 0.688 [0.309, 0.924] | 0.682 | — |
| C-ex | — | 0.685 [0.483, 0.933] | 0.803 | 0.629 |
| lr_V-speedOnly | 0.631 | 0.685 [0.399, 0.911] | 0.741 | — |
| hgb_V-noPersonal | 0.948 ± 0.009 | 0.679 [0.414, 0.945] | 0.808 | — |
| gru_v2_V-full | 0.774 ± 0.038 | 0.676 [0.312, 0.898] | 0.780 | — |
| hgb_V-noEx | 0.924 ± 0.011 | 0.672 [0.414, 0.925] | 0.766 | — |
| tcn_V-noPersonal | 0.816 ± 0.025 | 0.671 [0.457, 0.893] | 0.800 | — |
| hgb_V-full | 0.943 ± 0.010 | 0.663 [0.397, 0.943] | 0.804 | — |
| tcn_V-noEx | 0.738 ± 0.034 | 0.648 [0.379, 0.893] | 0.735 | — |
| tcn_V-speedOnly | 0.765 ± 0.020 | 0.644 [0.487, 0.888] | 0.760 | — |
| gru_v2_V-noEx | 0.736 ± 0.051 | 0.639 [0.326, 0.873] | 0.710 | — |
| B1 | — | 0.615 [0.437, 0.875] | 0.643 | 0.664 |
| gru_v2_V-noPersonal | 0.843 ± 0.016 | 0.610 [0.290, 0.863] | 0.762 | — |
| C-pos | — | 0.513 [0.206, 0.849] | 0.505 | 0.607 |
| C-ex-leaky | — | 0.497 [0.170, 0.773] | 0.814 | 0.383 |
| B1-trend | — | 0.430 [0.333, 0.733] | 0.486 | 0.528 |

## Paired bootstrap

- **Best (lr_V-noPersonal) vs B1-trend**: Δ=+0.360 CI=[−0.010, 0.543] p(Δ≤0)=0.029 — beats the weak trend rule; CI barely clears 0.
- **Best vs C-ex**: Δ=+0.105 CI=[−0.214, 0.362] p(Δ≤0)=0.35 — **not** significant.
- **Best vs B1**: Δ=+0.175 CI=[−0.136, 0.419] p(Δ≤0)=0.13 — **not** significant.
- **RQ2 (HR) lr_V-full vs lr_V-noHR**: Δ=+0.022 CI=[−0.061, 0.067] p(Δ≤0)=0.38 — HR does **not** help.
- **RQ3 (personal) lr_V-full vs lr_V-noPersonal**: Δ=−0.015 CI=[−0.069, 0.064] p(Δ≤0)=0.55 — personal features do **not** help (noPersonal is slightly better).

**Target check:** best ≥ B1-trend + 0.03 with CI of Δ above 0 — **partially** (point Δ large, CI lower edge ≈ 0). Best ≥ C-ex — point yes, CI does not exclude 0. `vl_next_2` vs persistence — **missed**.

## Forecasting `vl_next_2`

- **gru_v2**: Spearman=0.256, MAE=0.127, n=1033
- **tcn**: Spearman=0.187, MAE=0.132, n=1033
- **persistence**: Spearman=**0.379**, MAE=0.555, n=1033

Learned forecast Spearman is **worse** than persistence (target not reached). MAE is better than persistence because the model shrinks predictions.

## Feature importance (top)

### hgb
- `hr_above_session_min`: 0.1111474813602474
- `max_vl_so_far`: 0.08525186397526827
- `time_since_start`: 0.054846335697399565
- `cum_vl`: 0.03577014002545922
- `ex_lunges`: 0.02665939261683945
- `ex_squats`: 0.015530096381160274
- `rom_drop_vs_best`: 0.015348245135479211
- `hr_delta_set`: 0.007146753955264651
- `exercise_reps_so_far`: 0.004218948899800012
- `ex_pushups`: 0.003964357155846599
### lr
- `session_reps_so_far`: -3.2914291897481593
- `minutes_since_session_start`: 2.9942106152822445
- `ex_squats`: -1.652706810815088
- `ex_lunges`: -1.4629320299830864
- `time_since_start`: -1.446438866368356
- `ex_bicep_curls`: 1.2058364653390574
- `exercise_reps_so_far`: 0.8165210078909398
- `cum_vl`: 0.7955793935589404
- `ex_dumbbell_shoulder_press`: 0.6494199093062625
- `has_prev_set`: -0.6321301245235575


## Calibration and operating point (Step 5)

Selected: `m3v2_lr_V-noPersonal_s42` · calibrator **platt** (val positives=9).
Brier val: 0.152 → 0.014. Figure: `reports/figures/m3v2_reliability.png`.
Val-chosen thresholds: stop=0.037 (≤1 FA/sess), slow=0.035 (≤3 FA/sess).

Test @ stop: warned ≥1 rep ahead **31%** of breakdown sets, median lead=2.0, FA/session=1.00.
B1 @ 25%: warned=15%, FA/session=2.40.

Saved `models/m3v2_selected.json`.
