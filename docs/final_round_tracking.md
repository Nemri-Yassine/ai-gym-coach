# Final round tracking

One row per step. Branch `final-round` (from `model3-v2`). Do not push.

| Step | Status | Run folder | Key result | Commit | Notes |
|---|---|---|---|---|---|
| A | done | `experiments/20261123_after_session` | report + log + dashboard; all-RPE-10 warns; second run skips import and cached pose. Real sessions: 0 sets usable for Model 3, baseline ≤ 1/3 days | (this commit) | Pytest 133 passed, 1 skipped. Synthetic 2-set test (pose mocked) plus `--new --quick` on the recordings already on disk. |
| B1 | todo | | | | Camera-gap diagnosis |
| B2 | todo | | | | Train on MediaPipe-like pose |
| B3 | todo | | | | Leave-one-person-out + non_activity fallback |
| B4 | todo | | | | Rep counting on our camera |
| B5 | todo | | | | `reports/m1_camera.md` |
| C1 | todo | | | | `collect.py` sources |
| C2 | todo | | | | Final report v2 |
| C3 | todo | | | | Final deck |
| C4 | todo | | | | Study guide |
| D | not asked | | | | Elshafei download only if the user says yes |
