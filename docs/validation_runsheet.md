# Validation run-sheet (checked 2026-12-13)

Every command below was run on this laptop the day before and worked.
Run from the project root, in PowerShell, venv python: `.venv\Scripts\python.exe`.

## Before the jury (10 min)

1. Start **Docker Desktop**, then `docker start awc-kafka` (stop the `malvision-mlops-*` containers to free CPU: `docker stop $(docker ps -q --filter name=malvision)`).
2. Open in the browser: `reports/validation2/AI_Workout_Coach_Week2.html`, `reports/m3_v2_benchmark.html`.
3. Open the folder `reports/final/demo/` (6 annotated test-clip videos).
4. Charge the iPhone and the watch. Firewall rule for port 8443 must allow Public networks.

## Demo order (~12 min)

| # | Show | Command / file | What it proves |
|---|---|---|---|
| 1 | Deck: question → pipeline → our data | `AI_Workout_Coach_Week2.html` | the story |
| 2 | **Live gym station** (iPhone camera + watch HR) | `.venv\Scripts\python.exe -m awc.station` → scan QR, PIN shown in console | real-life use, watch vital data |
| 3 | Correct vs wrong form videos | `reports/final/demo/squats_10s_correct.mp4` / `_wrong.mp4`, curls pair | M1 + reps + M2 + M3 together |
| 4 | Kafka live replay | 4 terminals, `docs/demo.md` §C | streaming, e2e latency |
| 5 | One-command after-session | `.venv\Scripts\python.exe scripts/after_session.py yassine/2026-11-10_SQUAT --quick` → open `reports/sessions/yassine_2026-11-10_SQUAT.md` | full pipeline + quality gate |
| 6 | Spark history | `.venv\Scripts\python.exe -m awc.bigdata.history --own --cores local[2]` | Big Data part |
| 7 | Tests | `.venv\Scripts\python.exe -m pytest -q` (3 min, run before, show the result) | 137 passed, 1 skipped |

Fallback if Kafka/Docker fails: `.venv\Scripts\python.exe -m awc.coach.live --replay w20 --no-voice --max-sets 3` (no broker).
Fallback if the iPhone won't connect: show `reports/validation2/demo/week2/*.mp4`.

## Slides (`reports/final/deck/index.html`, 18 slides)

Open `reports/final/deck/index.html` in Chrome or Edge (double-click works; keep the `media/` folder next to it). Full screen with F11, ← → to move, videos play on their slide. Charts have a *Table* button. To serve it instead: `.venv\Scripts\python.exe -m http.server 8770 --directory reports/final/deck` → http://localhost:8770.

Order: title → goal & RQs → pipeline → data → gym station → Model 1 (×2) → Model 2 (×2) → Model 3 (×4, incl. four people) → Big Data → problems (Iheb's knee injury first) → goals scorecard → next → questions.

## The "wow" moment: a teacher tries it (3 minutes)

The station now shows **all three models on one card about 8 s after the set** (pose extraction is most of that): exercise + reps (Model 1), form (Model 2), and a bar per rep with the coach's decision (Model 3: green / amber / red, *Keep going · Slow down · Stop*).

1. Before the jury: `.venv\Scripts\python.exe -m awc.station` (add `--show-form` to show the form score), phone on the tripod at ~45° in front, about 3 m away, whole body in frame. Start a session named `jury`.
2. Invite one teacher: "Do 10 squats, then go faster for 3, then slow the last 3 on purpose." (Slowing on purpose makes the last bars turn red: it shows the rule live without anyone getting tired.)
3. Press start/stop. About 8 seconds after the video is saved the card appears (fill the wait: "it is extracting the skeleton from every frame"): say "exercise recognised, reps counted, and each bar is one rep compared with your own first reps".
4. Backup if Wi-Fi fails: open the Model 3 slide (our own push-up set, same card logic) or the video.

Coach fixes 2026-12-13 (all tests pass, results re-run): a Stop is never held back by the 2-rep pause after a message; a "Good rep" no longer mutes a fatigue cue; each set starts with a fresh coach. Tested on Iheb's push-up set: pushups, 14 reps, *Slow down* at rep 14 (1.1 s from cached pose; about 8 s live).

## Demo video (`reports/final/AI_Workout_Coach_Demo.mp4`, 2:01, no sound: narrate it)

Rebuild: `.venv\Scripts\python.exe scripts/docs/build_final_video.py` (~3 min). One colour per section.

| Time | On screen | Say |
|---|---|---|
| 0:00 | Title, pipeline, gym station | Apps count what you did; we say when to stop. Camera + watch → 3 models → coach. |
| 0:11 | **Model 1** numbers, our squats, one failure | 0.884 on new people, reps 0.49; 0.70 on our phone; lateral raises confused with jumping jacks. |
| 0:29 | **Model 2** form demo, curls pair | Knees inward caught on an unseen person; wrong curls 0.11 vs 0.53. |
| 0:47 | **Model 3** Iheb's push-ups (1.5×) | Flat speed, last rep 43 % slower → Slow down at rep 14. Watch link dropped in this set. |
| 1:04 | **Model 3 · four people** (2×) | Iheb shoulder press → Stop at rep 16; coach friend's squat class → her lifting speed drops 22 % in the slow section → Slow down rep 8 (then she speeds up on "Faster!" and the bars go green); friend's push-ups on handles → speed drops 23–46 % from rep 9 → Slow down rep 10, Stop rep 11 (same result on the full-res and cropped copies); Yassine's squats → keep going. Same code for everyone, grey = warm-up. |
| 1:27 | Model 3 findings + real fatigue | MM-Fit NO-GO; on labelled fatigue the rule stops 4/5 fatigued, 0/8 fresh. |
| 1:38 | Big Data | Spark scaling, Kafka topics, 137 tests. |
| 1:42 | Problems | Iheb's knee injury first; then data, camera, BLE, tooling. |
| 1:49 | Goals scorecard | 5 reached, RQ3 trend, 4 not reached: say why. |
| 1:56 | Next | Coach friend's to-failure videos; sessions once Iheb has recovered. |

## Numbers to quote

- M1 (unseen MM-Fit people): macro-F1 **0.884** pose-only with camera augmentation (was 0.836); 0.880 pose + watch IMU.
- M1 on our own phone: set accuracy **0.70** [0.48, 0.85], macro-F1 0.50. Below target; confusions lateral→jumping jacks, triceps→rows.
- Reps: MAE **0.49** on 616 MM-Fit sets; test clips within ±1 on 6/6.
- M2 form (EC3D, leave-one-person-out): squat 56 % ST-GCN, lunge 72 %, plank 83 % RF; test clips: wrong form scored lower on 2/3 pairs, still 2/3 after tempo control.
- M3: honest **NO-GO** on MM-Fit (not enough fatigue in the data; CIs include 1.0). Coach uses a velocity-loss rule; 0 false stops on test clips.
- **M3 on external fatigue labels (Elshafei curls, `reports/m3_elshafei.md`)**: fatigued reps at **0.77×** own baseline speed vs 1.04× fresh, rep 1.76 s → 3.01 s. Our stop rule: **4/5 fatigued sets stopped, 0/8 fresh sets**. Personal baseline AUC **0.894** vs general 0.840 (CIs overlap: trend, not proof). Only 4 real people (dataset has copies; we checked), HR missing when fatigued → RQ2 still open.
- **Long public sets (PushUpBench, `reports/m3_pushupbench.md`)**: 12 clips, up to 50 reps / 108 s. M1 10/12, reps MAE **0.92**, ±1 on 11/12 (49/50 on the longest; note: clips from two sources, 04996ace and 87fe2aa4, are 3D-animated avatars, the rest are real people). Coach: **0 stops** on 12 sets (no false alarms), *Slow down* on 2 (knee push-ups rep 6, curls rep 18, both over the 20 % line). M2: squats all *good* (0.79–0.82); push-up variants and curls *check form*: no form labels, likely false alarms on variants M2 never saw.
- Spark: 1.46 M rows synced, 5,918 rep rows; Kafka: pose ~30 msg/s.
- Kafka e2e latency: 75 ms median measured Nov 7; 338 ms on Dec 13 with other containers running. Quote the one you get on the day.

## Expected questions

- *Does Model 3 work at all, if MM-Fit was NO-GO?* Yes on data that reaches fatigue: on the Elshafei labelled-fatigue curls our rule stopped 4/5 fatigued sets and 0/8 fresh ones; on 12 long public sets with no slowdown it never stopped.
- *Does heart rate / personal baseline help (RQ2/RQ3)?* Not on MM-Fit: no difference, and our own sets are all RPE 10. On Elshafei the personal baseline trends better (0.894 vs 0.840) but with 4 people that is not proof, and HR is missing when fatigued. The protocol, the quality gate (`reports/own_data_status.md`) and the to-failure recording plan (`docs/m3_recording_plan.md`) are ready for data with varied effort.
- *Who guarantees the reps are right?* Hand-count review UI `scripts/review_reps.py`; own rep MAE is not claimed until counts are verified.
