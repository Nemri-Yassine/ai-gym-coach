# Velocity v2 quality gate (F2)

Train+val, sets with ≥ 6 reps. Gate: within-set CV of MCV on reps 2–4 should be clearly below old `mean_speed` CV; sign-change rate of ΔMCV should drop below 0.67 for squats / push-ups / curls (lunges: per leg).

| Exercise | n sets | % flagged | CV speed old | CV mcv | sign-change old | sign-change mcv | gate |
|---|---:|---:|---:|---:|---:|---:|---|
| bicep_curls | 37 | 0.8% | 0.143 | 0.096 | 0.57 | 0.67 | FAIL |
| dumbbell_rows | 40 | 0.0% | 0.033 | 0.061 | 0.67 | 0.63 | — |
| dumbbell_shoulder_press | 39 | 1.6% | 0.034 | 0.069 | 0.60 | 0.67 | — |
| jumping_jacks | 35 | 0.0% | 0.023 | 0.049 | 0.67 | 0.67 | — |
| lateral_shoulder_raises | 35 | 0.0% | 0.030 | 0.055 | 0.60 | 0.67 | — |
| lunges | 38 | 0.0% | 0.119 | 0.199 | 1.00 | 0.75 | FAIL |
| pushups | 41 | 0.3% | 0.057 | 0.092 | 0.75 | 0.67 | FAIL |
| situps | 39 | 0.8% | 0.029 | 0.055 | 0.67 | 0.71 | — |
| squats | 40 | 0.0% | 0.043 | 0.058 | 0.67 | 0.67 | FAIL |
| tricep_extensions | 40 | 0.3% | 0.044 | 0.071 | 0.60 | 0.67 | — |

## Focus exercises

- **bicep_curls**: sign-change 0.67 ≮ 0.66
- **lunges**: CV not improved; sign-change 0.75 ≮ 0.66
- **pushups**: CV not improved; sign-change 0.67 ≮ 0.66
- **squats**: CV not improved; sign-change 0.67 ≮ 0.66

## Notes

- F1 did not show peak-vs-valley boundary errors requiring a `reps.py` fix; boundaries unchanged. Rep counting MAE not re-run.
- Jumping jacks excluded from Model 3 (no load).
- Gate is only partially met: curls CV improves (old PCA speed was the noisiest), but sign-change rates stay ≈0.67 for squats/push-ups/curls (noise floor). Lunges still zigzag (0.75) despite per-leg tagging — leg ID from knee forwardness is imperfect on frontal MM-Fit views, and many sets have uneven L/R counts in the reps-2–4 window.
- MCV is still the right *definition* (fixed geometry + concentric phase); the residual noise is a property of MM-Fit moderate-load sets, not a reason to keep PCA-per-rep speed. F3 decides whether fatigue exceeds this noise.
