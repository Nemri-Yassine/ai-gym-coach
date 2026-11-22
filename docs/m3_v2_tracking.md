# Model 3 v2 tracking

One row per step. Updated at the start (`running`) and end (`done`) of each step.

| Step | Status (todo / running / done / blocked) | Run folder | Key result (val, then test) | Commit | Notes / problems |
|---|---|---|---|---|---|
| 0 | done | — | tracker: pct 50 and eta = elapsed after 2/4 units; failed state on error | `5b4893f` | Live run tracker: status.json, progress.jsonl, watch_run.py |
| 1 | done | `experiments/20261122_m3_v1_protocol_rescore_eval` | test macro EW-2: B1 0.664 [0.511,0.791]; B4 0.432; C-ex 0.629; C-ex-leaky 0.383 | `0465586` | Protocol frozen before numbers; B2–B5 collapse under EW-2 |
| 2 | done | `data/processed/m3/breakdown_stats_v2.json` | label_v2 rates: curls 0.407, pushups 0.323, squats 0.031 (was 0.422 v1) | `abd1e78` | Robust rule; optional M2 form check deferred |
| 3 | done | `data/processed/m3/features_v2.parquet` | 5918 rows (train 2911 / val 825 / test_unseen 1311) | `7de7d15` | Causal trend+HR+session; Spark `--m3-v2-features` |
| 4 | done | `experiments/20261122_m3v2_benchmark` | best lr_V-noPersonal test 0.836 [0.465,0.957]; RQ2/RQ3 null; forecast < persistence | `ec49d1b` | label_v2 rare → macro only curls+pushups |
| 5 | done | `experiments/20261122_m3v2_calibrate` | Brier 0.152→0.014; stop≈0.037; test warned ~31%, FA/sess=1.0 | `c50fb08` | Target 40% warned missed |
| 6 | done | — | PolicyV2 gating/hysteresis/cooldown tests green | `c50fb08` | Thresholds from m3v2_selected.json |
| 7 | done | — | own eval exits with missing-session message | `c50fb08` | Recording plan written |
| 8 | done | — | Elshafei Zenodo candidate; PERSIST restricted | `c50fb08` | No download without OK |
| 9 | done | — | reports/m3_v2.md + m3_v2_benchmark.html | `c50fb08` | Honest conclusion: protocol+coach+pipeline |
| F0 | done | — | pytest: 122 passed, 1 skipped | `5e47aef` | Committed v2 config/metrics/status + preds &lt;5MB |
| F1 | done | `experiments/20261122_m3_signal_diagnostics` | curls rep0/1 off 54%/62%; lunges sign-change 0.84; median end loss ≈0 | `16a2027` | 60 plots; PCA-per-rep is the root cause |
| F2 | done | `experiments/20261122_m3_velocity_v2_quality` | curls CV 0.143→0.096; squats/pushups/lunges gate FAIL (sign-change ≈0.67–0.75); flagged ~0–1.3% | `afe53e7` | Fixed geometry + MCV + flags; gate partial; see `reports/m3_velocity_v2_quality.md` |
| F3 | done | `experiments/20261122_m3_fatigue_presence` | **NO-GO** (2 usable: shoulder_press, pushups); curls SNR 0.33; squats med last vl −0.7% | `6de8b8e` | Skip F4 → F5 |
| F4 | skipped | — | NO-GO from F3 | — | — |
| F5 | done | `experiments/20261122_m3_own_vl_v2` | own vl_v2 last: triceps −1.35→−0.03, lateral −0.70→0.25; coach family=rule stop=0.20 | `2e9e2f7`/`86ee6e2` | Recording plan updated |
| F6 | done | — | pytest: **129 passed, 1 skipped**; report Fix round NO-GO | `c66d29c` | `reports/m3_v2.md` + HTML updated |
| F3-fix | done | `experiments/20261122_m3_fatigue_presence` | across-set: set 1 no longer counted against itself; medians 0.92–1.06, every 95 % CI includes 1.0 | (this commit) | NO-GO unchanged; `tests/test_m3_across_set.py` |
