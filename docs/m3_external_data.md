# External fatigue datasets (Step 8 · checked 2026-11-22)

Only datasets we opened and checked. No invented links. No download > 2 GB without asking.

| Name | Link | Licence | Size / subjects | Labels | Maps to our features? | Verdict |
|---|---|---|---|---|---|---|
| Elshafei & Shihab biceps curls | [Zenodo 3698242](https://zenodo.org/record/3698242) · [Sensors 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC7865622/) | CC BY 4.0 | 20 people, 3000 curls, wrist IMU 50 Hz + watch HR | Fatigue / RPE (set-level, HR-validated) | Angular velocity loss ≈ our `vl_t`; HR available; **no skeleton / camera pose** | **Candidate** for IMU-only fatigue head. Propose Step 8b (ask before download). |
| RPE from IMU+EMG (2025) | [Zenodo 17259403](https://doi.org/10.5281/zenodo.17259403) · [arXiv](https://arxiv.org/pdf/2510.03197v1.pdf) | check Zenodo | 69 sets / ~1003 reps; IMU + EMG; **per-rep RPE** | Per-rep RPE | Strong RPE target; no video pose | **Interesting** for RPE correlation; different modality. Ask before use. |
| PERSIST (squat RPE) | [Zenodo 7437230](https://zenodo.org/records/7437230) | restricted | 12 males, flywheel squats, IMU+ECG+MoCap | RPE per set | MoCap could map to skeleton | **Skip** — access request required (not free open download). |
| BigThree100 | [site](https://digital-media-lab.uni-bremen.de/BigThree100/) | unclear from landing page | squat/bench/deadlift video+IMU | unclear fatigue labels | Video+IMU | **Skip for now** — browse-only; fatigue/RPE not confirmed on the open page. |

## Proposed Step 8b (do not run without OK)

Train / fine-tune `lr` or `hgb` on MM-Fit EW-2 + Elshafei curls (IMU velocity-loss features only), test still on MM-Fit `test_unseen`. Goal: see if external RPE/fatigue labels regularise the speed-dynamics head. Need user OK before downloading.
