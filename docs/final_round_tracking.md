# Final round tracking

One row per step. Branch `final-round` (from `model3-v2`). Do not push.

| Step | Status | Run folder | Key result | Commit | Notes |
|---|---|---|---|---|---|
| A | done | `experiments/20261123_after_session` | report + log + dashboard; all-RPE-10 warns; second run skips import and cached pose. Real sessions: 0 sets usable for Model 3, baseline ≤ 1/3 days | (this commit) | Pytest 133 passed, 1 skipped. Synthetic 2-set test (pose mocked) plus `--new --quick` on the recordings already on disk. |
| B1 | done (via B5 table) | `experiments/20261212_m1_camera` | own confusions: lateral→jumping jacks, triceps→rows/rest, sit-ups→push-ups on every model | (this commit) | Full pose-statistics shift study not done |
| B2 | done | `experiments/20261212_m1_*_pose_aug*` | transformer MM-Fit 0.836→0.884/0.893; CNN 0.785→0.840 | (this commit) | No MM-Fit train-split video added (none downloaded); pose+IMU not retrained |
| B3 | done | `experiments/20261212_m1_camera` | fallback chosen on MM-Fit val: only seed 42 (thr 0.1) → own 0.75; off by default | (this commit) | LOPO unchanged from Nov 10 |
| B4 | blocked | — | test clips: within ±1 on 6/6 | — | needs `scripts/review_reps.py` hand counts on own sets |
| B5 | done | `experiments/20261212_m1_camera` | own set acc 0.70→0.70, macro-F1 0.46→0.50; live model switched | (this commit) | Targets ≥0.80 / ≥0.65 not reached |
| T | done | `experiments/20261212_test_clips` | M1 4/6, reps ±1 6/6, M2 pairs 2/3 (tempo-matched 2/3), M3 0 false stops | (this commit) | n = 6 public clips |
| C1 | todo | | | | `collect.py` sources |
| C2 | todo | | | | Final report v2 |
| C3 | todo | | | | Final deck |
| C4 | todo | | | | Study guide |
| D | not asked | | | | Elshafei download only if the user says yes |
