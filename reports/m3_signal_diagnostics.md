# Model 3 · speed signal diagnostics (F1)

Train + val sets with ≥ 6 reps. Reference = median of reps **2–4**.
Figures: `reports/figures/m3_signal/` (60 plots, 6 random train sets/exercise, seed 0).

| Exercise | n sets | rep0 speed >20% | rep1 speed >20% | last speed >20% | rep0 dur >20% | median rep0/ref dur | sign-change Δspeed | median CV speed 2–4 | median end loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bicep_curls | 37 | 54% | 62% | 51% | 59% | 0.95 | 0.58 | 0.16 | -4.9% |
| dumbbell_rows | 40 | 10% | 0% | 10% | 2% | 0.95 | 0.62 | 0.03 | -1.3% |
| dumbbell_shoulder_press | 39 | 13% | 5% | 15% | 10% | 0.99 | 0.65 | 0.03 | -0.5% |
| jumping_jacks | 35 | 3% | 3% | 0% | 11% | 1.06 | 0.64 | 0.02 | 3.6% |
| lateral_shoulder_raises | 35 | 11% | 6% | 6% | 17% | 0.97 | 0.60 | 0.03 | -0.9% |
| lunges | 38 | 18% | 55% | 21% | 34% | 1.01 | 0.84 | 0.11 | 5.0% |
| pushups | 41 | 27% | 20% | 17% | 15% | 0.98 | 0.67 | 0.06 | 6.9% |
| situps | 39 | 8% | 3% | 18% | 3% | 0.97 | 0.65 | 0.03 | 5.6% |
| squats | 40 | 42% | 5% | 5% | 25% | 0.84 | 0.68 | 0.04 | -2.3% |
| tricep_extensions | 40 | 8% | 12% | 18% | 2% | 0.97 | 0.63 | 0.04 | 0.1% |

## Conclusions

- **Worst first-rep outliers:** curls (rep0 54%, rep1 62%), squats (rep0 42%), push-ups (rep0 27%), lunges (rep1 55%). Rows/presses/jacks look cleaner on this metric.
- **Rep 0 duration:** squats median rep0/ref = **0.84** (often a short partial); curls/lunges often include setup noise rather than a clean longer first rep on this split.
- **Lunges zigzag:** sign-change rate **0.84** (noise baseline ~0.67) — left/right legs alternate, so one speed series is not comparable.
- **Almost no end-of-set slowdown:** median end loss vs reps 2–4 is −5%…+7% (curls **faster**). Mid-set CV of speed is small (0.02–0.16) but loss is the same order → little measurable fatigue under this definition.
- **Root cause:** `history._rom_and_duration` refits `movement_signal` (PCA) **per rep**; speed = ROM / whole-rep duration, not concentric velocity.
- **Next:** fixed geometric signal + concentric MCV + flag first/partial reps; per-leg for lunges; exclude jumping jacks from Model 3.
