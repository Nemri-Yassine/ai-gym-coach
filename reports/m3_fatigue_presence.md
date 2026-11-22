# Fatigue presence in MM-Fit (F3)

**Decision: NO-GO** — usable exercises (train+val): dumbbell_shoulder_press, pushups.

Rule (frozen in `docs/PLAN.md`): usable if ≥25% sets with last `vl_v2`≥15%, negative MCV slope in ≥65% of sets (sign test p<0.01), and SNR≥1. GO if ≥3 usable exercises (jumping jacks excluded).

## Within-set slowdown (train+val)

| Exercise | n | med last vl | IQR | %≥10% | %≥15% | %≥20% | med slope | %neg slope | p | CV2–4 | SNR | usable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| bicep_curls | 37 | 0.032 | [-0.108,0.163] | 35% | 32% | 16% | -0.0013 | 51% | 0.5 | 0.096 | 0.33 | no |
| dumbbell_rows | 40 | 0.033 | [-0.058,0.093] | 25% | 15% | 5% | -0.0077 | 78% | 0.00034 | 0.061 | 0.55 | no |
| dumbbell_shoulder_press | 39 | 0.084 | [-0.036,0.156] | 41% | 28% | 13% | -0.0138 | 77% | 0.000533 | 0.069 | 1.22 | yes |
| jumping_jacks | 35 | 0.004 | [-0.055,0.067] | 17% | 6% | 6% | 0.0070 | 37% | 0.955 | 0.049 | 0.09 | no |
| lateral_shoulder_raises | 35 | 0.073 | [0.036,0.135] | 29% | 23% | 11% | -0.0175 | 80% | 0.000254 | 0.055 | 1.32 | no |
| lunges | 38 | -0.174 | [-0.445,-0.009] | 11% | 5% | 3% | -0.0017 | 58% | 0.209 | 0.223 | -0.78 | no |
| pushups | 41 | 0.105 | [0.034,0.248] | 56% | 39% | 34% | -0.0109 | 83% | 1.27e-05 | 0.092 | 1.15 | yes |
| situps | 39 | 0.087 | [-0.028,0.178] | 41% | 31% | 23% | -0.6942 | 64% | 0.0541 | 0.055 | 1.58 | no |
| squats | 40 | -0.007 | [-0.090,0.050] | 10% | 0% | 0% | 0.0050 | 48% | 0.682 | 0.058 | -0.13 | no |
| tricep_extensions | 40 | 0.003 | [-0.096,0.122] | 35% | 22% | 15% | -0.0036 | 68% | 0.0192 | 0.071 | 0.04 | no |

## Test (information only)

| Exercise | n | med last vl | %≥15% | %neg slope | p | SNR |
|---|---:|---:|---:|---:|---:|---:|
| bicep_curls | 13 | -0.152 | 15% | 23% | 0.989 | -0.45 |
| dumbbell_rows | 15 | -0.076 | 0% | 13% | 1 | -1.01 |
| dumbbell_shoulder_press | 12 | 0.046 | 25% | 58% | 0.387 | 0.49 |
| jumping_jacks | 12 | 0.031 | 33% | 50% | 0.613 | 0.55 |
| lateral_shoulder_raises | 12 | 0.008 | 17% | 67% | 0.194 | 0.14 |
| lunges | 15 | -0.509 | 7% | 60% | 0.304 | -1.99 |
| pushups | 15 | 0.106 | 33% | 80% | 0.0176 | 2.32 |
| situps | 13 | -0.076 | 8% | 38% | 0.867 | -1.60 |
| squats | 15 | -0.002 | 20% | 53% | 0.5 | -0.03 |
| tricep_extensions | 15 | 0.032 | 13% | 27% | 0.982 | 0.31 |

## Across-set fatigue (train+val)

| Exercise | median ref_mcv(set k)/set1 | median ΔHR start (rough) |
|---|---:|---:|
| bicep_curls | 1.000 | -1.10 |
| dumbbell_rows | 1.000 | -1.14 |
| dumbbell_shoulder_press | 1.000 | 0.58 |
| jumping_jacks | 1.000 | -1.37 |
| lateral_shoulder_raises | 1.000 | -3.44 |
| lunges | 1.000 | 0.38 |
| pushups | 1.000 | -1.40 |
| situps | 1.000 | -1.91 |
| squats | 1.000 | 0.06 |
| tricep_extensions | 1.000 | -5.14 |

## Old label sanity vs vl_v2

| Exercise | v1 breakdown sets | label_v2 sets | survived with vl_v2 |
|---|---:|---:|---:|
| bicep_curls | 29 | 15 | 7 |
| dumbbell_rows | 4 | 1 | 1 |
| dumbbell_shoulder_press | 9 | 7 | 3 |
| jumping_jacks | 1 | 1 | 1 |
| lateral_shoulder_raises | 6 | 2 | 2 |
| lunges | 12 | 0 | 0 |
| pushups | 23 | 15 | 13 |
| situps | 7 | 2 | 2 |
| squats | 17 | 1 | 0 |
| tricep_extensions | 7 | 3 | 2 |

Example plots under `C:/Users/yassi/OneDrive/Bureau/projet DL BIG DATA/reports/figures/m3_fatigue/`.

## HR during sets

- Median HR rise per set: **0.05** bpm (IQR [-4.0, 4.7]).
- Spearman(hr_rise, n_reps) ≈ 0.081.
- Spearman(hr_rise, set_idx) ≈ -0.005.

## Conclusion

MM-Fit sets are not taken to fatigue; per-rep velocity loss is within the measurement noise; MM-Fit cannot train or validate an early-warning model.
Skip F4; continue to F5 (own data + coach on velocity v2) and F6 (report).
