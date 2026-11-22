# Model 3 v2 tracking

One row per step. Updated at the start (`running`) and end (`done`) of each step.

| Step | Status (todo / running / done / blocked) | Run folder | Key result (val, then test) | Commit | Notes / problems |
|---|---|---|---|---|---|
| 0 | done | — | tracker: pct 50 and eta = elapsed after 2/4 units; failed state on error | `5b4893f` | Live run tracker: status.json, progress.jsonl, watch_run.py |
| 1 | done | `experiments/20261122_m3_v1_protocol_rescore_eval` | val n/a · test macro EW-2: B1 0.664 [0.511,0.791]; B4 0.432; C-ex 0.629; C-ex-leaky 0.383 (old pooled 0.773) | `0465586` | Protocol frozen before numbers; B2–B5 collapse under EW-2 |
| 2 | done | `data/processed/m3/breakdown_stats_v2.json` | label_v2 rates: curls 0.407, pushups 0.323, squats 0.031 (was 0.422 v1) | `abd1e78` | Robust rule ignores single slow reps; optional M2 form check deferred |
| 3 | done | `data/processed/m3/features_v2.parquet` | 5918 rows (train 2911 / val 825 / test_unseen 1311) | `7de7d15` | Causal trend+HR+session features; Spark `--m3-v2-features` |
| 4 | done | `experiments/20261122_m3v2_benchmark` | val ~0.81 (pooled fallback) · test macro lr_V-noPersonal 0.836 [0.465,0.957]; RQ2/RQ3 null; forecast < persistence | (this commit) | label_v2 rare → macro only curls+pushups; HGB overfits val |
| 5 | todo | | | | Calibration + val-chosen alert thresholds |
| 6 | todo | | | | Coach policy v2 |
| 7 | todo | | | | Own-data evaluation + recording plan |
| 8 | todo | | | | Optional external fatigue data |
| 9 | todo | | | | Report, benchmark page, results |
