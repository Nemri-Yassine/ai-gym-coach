# Own recordings · velocity v2 (F5)

Source: `C:\Users\yassi\OneDrive\Bureau\projet DL BIG DATA\data\interim\own_rep_table.parquet`. Figures: `C:\Users\yassi\OneDrive\Bureau\projet DL BIG DATA\reports\figures\m3_own/`.

## Median velocity loss at last unflagged rep (eval, not segmentation_failed)

| Exercise | old velocity_loss | vl_v2 (new) |
|---|---:|---:|
| bicep_curls | -0.197 | 0.116 |
| dumbbell_rows | -0.354 | 0.098 |
| dumbbell_shoulder_press | -0.020 | 0.107 |
| jumping_jacks | -0.021 | 0.114 |
| lateral_shoulder_raises | -0.698 | 0.245 |
| pushups | 0.056 | 0.224 |
| situps | 0.083 | -0.062 |
| squats | 0.222 | 0.234 |
| tricep_extensions | -1.353 | -0.030 |

Absurd legacy values (tricep_extensions −1.35, lateral_shoulder_raises −0.70) are gone under vl_v2; remaining triceps overshoots are flagged when ROM > 150% of set median.

## Coach replay (MM-Fit w20, first 5 labelled sets)

family=rule stop=0.2

| Set | Exercise | Messages |
|---:|---|---|
| 0 | squats | r2:Good rep. (0.08); r5:Good rep. (0.00); r8:Good rep. (0.11) |
| 1 | squats | r1:Good rep. (0.00); r4:Good rep. (0.00); r7:Good rep. (0.15) |
| 2 | squats | r0:Good rep. (0.11); r3:Good rep. (0.07); r6:Good rep. (0.09); r9:Good rep. (0.00) |
| 3 | pushups | r2:Good rep. (0.04); r5:Good rep. (0.05); r8:Good rep. (0.09) |
| 4 | pushups | r2:Good rep. (0.02); r5:Good rep. (0.00); r8:Good rep. (0.10) |

Plots for every own set under `C:/Users/yassi/OneDrive/Bureau/projet DL BIG DATA/reports/figures/m3_own/`.
