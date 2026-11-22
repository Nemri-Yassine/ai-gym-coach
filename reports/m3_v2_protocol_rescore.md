# Model 3 v1 re-scored under the v2 early-warning protocol

Frozen definitions: `docs/PLAN.md` § Model 3 v2 evaluation protocol (2026-11-22).

- Predictions: `experiments/20261122_m3_v1_protocol_rescore/predictions.parquet` (B1–B5 retrain + controls)
- Eval / CIs: `experiments/20261122_m3_v1_protocol_rescore_eval/` (1,000 set bootstraps, seed 0)

Headline metric is **macro within-exercise EW-2 AUC** on `test_unseen`.
The old pooled risk AUC mixes post-breakdown positives and between-exercise differences;
the v1 exercise-only control also used `rep_idx/(n−1)` (future set length) — that leak is why part of its **0.773** looked strong.

| Model | Old pooled risk AUC | Re-scored pooled v1-risk AUC | Macro EW-2 AUC [95% CI] | Pooled EW-2 AUC |
|---|---:|---:|---:|---:|
| B1 | 0.751 | 0.725 | **0.664 [0.511, 0.791]** | 0.626 |
| B1-trend | — | 0.646 | 0.528 [0.412, 0.735] | 0.540 |
| B2 | 0.729 | 0.738 | 0.378 [0.207, 0.569] | 0.648 |
| B3 | 0.689 | 0.712 | 0.390 [0.203, 0.592] | 0.529 |
| B4 | 0.641 | 0.657 | 0.432 [0.194, 0.642] | 0.520 |
| B5 | 0.760 | 0.772 | 0.401 [0.237, 0.611] | 0.642 |
| C-pos | — | 0.512 | 0.607 [0.428, 0.764] | 0.702 |
| C-ex | — | 0.659 | 0.629 [0.414, 0.808] | 0.795 |
| C-ex-leaky | 0.773 | 0.773 | 0.383 [0.207, 0.588] | 0.733 |

## Honest reading (v1 under the claim)

- Under EW-2, **B1 (continuous speed loss)** is the strongest v1 system: macro **0.664**. Causal position (`C-pos` 0.607) and causal exercise+position (`C-ex` 0.629) are close behind.
- Learned GRU variants **B2–B5 all fall to ~0.38–0.43** macro EW-2 — worse than chance on the early-warning window — even though their old pooled risk AUCs looked fine (0.64–0.76). They were ranking easy post-breakdown positives, not warning before breakdown.
- **B4 (ours) 0.641 → 0.432** under the frozen protocol. Still does not beat B1.
- **C-ex-leaky** keeps pooled v1-risk AUC **0.773** (matches the published control) but drops to **0.383** macro EW-2 once post-breakdown reps are excluded and the metric is within-exercise. The leak + wrong label window inflated the old story.
- **B1-trend** (B1 + last-3 speed slope, LR on EW-2) does **not** beat plain B1 here (0.528 vs 0.664). Reported honestly; v2 must beat B1 / B1-trend with CI, not hope.

### Per-exercise EW-2 AUC (test_unseen, exercises with ≥5 pos and ≥5 neg)

| Model | squats | lunges | pushups | bicep_curls | shoulder_press |
|---|---:|---:|---:|---:|---:|
| B1 | 0.925 | 0.419 | 0.414 | 0.766 | 0.797 |
| C-ex | 0.590 | 0.814 | 0.415 | 0.696 | — |
| B4 | 0.633 | 0.229 | 0.590 | 0.277 | — |

## Notes

- `C-ex-leaky` = v1 exercise one-hot + `rep_idx/(n−1)` trained on the v1 risk label (diagnostic only).
- `C-ex` / `C-pos` / `B1-trend` are the frozen causal controls (trained on EW-2, train split only).
- B2–B5 scores are the mean over seeds 42–44.
- This table is the **honest v1 baseline** that Model 3 v2 must beat.
