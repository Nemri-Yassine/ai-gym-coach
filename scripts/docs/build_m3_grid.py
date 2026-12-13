"""Model 3 on four real sets at once (2x2): two where the coach steps in, two where it stays quiet.

Same pipeline as everywhere else (pose -> reps -> per-rep speed loss -> PolicyV2 decision), run
fresh on each video. Writes reports/final/deck/media/m3_multi.mp4 and exposes `m3_grid_segment`
for build_final_video.py.

    python scripts/docs/build_m3_grid.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1].parent
sys.path.insert(0, str(ROOT / "src"))
_spec = importlib.util.spec_from_file_location("vb", ROOT / "scripts" / "docs" / "build_final_video.py")
vb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vb)

OWN = ROOT / "data" / "raw" / "own_recordings"
PUB = Path("C:/awc_tmp/external/pushupbench")
CACHE = Path("C:/awc_tmp/external/m3grid/_pose")

CLIPS = [
    dict(video=OWN / "partner/2026-11-10_SHOULDERDUMB2/sets/set01.mp4", exercise="dumbbell_shoulder_press",
         who="Iheb", what="Shoulder press", tag="OUR GYM"),
    dict(video=ROOT / "data/raw/external/friend_squats/squats_class_0-54s.mp4", exercise="squats",
         who="Coach friend", what="Squat class", tag="FRIEND'S SQUAT CLASS · FIRST 54 S", speed=2.5),
    dict(video=OWN / "yassine/2026-11-10_SQUAT/sets/set01.mp4", exercise="squats",
         who="Yassine", what="Squats", tag="OUR GYM"),
    dict(video=ROOT / "data/raw/external/friend_squats/orig_set2_handles.mp4", exercise="pushups",
         who="Friend's video", what="Push-ups on handles", tag="SECOND SET · 17 REPS"),
]
VID_W, VID_H = 300, 390


def _find_pub(name: str) -> Path:
    hits = list(PUB.rglob(name))
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


def analyse(c: dict) -> dict:
    from awc.coach.live import _decide_on_set, _risk_from_kinematics
    from awc.coach.policy import PolicyV2, load_m3v2_selected
    from awc.coach.voice import Voice
    from awc.features.pose_video import extract_pose
    from awc.features.rep_kinematics import compute_set_kinematics
    from awc.features.reps import count_reps
    from awc.features.skeleton import normalize

    video = c["video"] if c["video"].is_file() else _find_pub(c["video"].name)
    CACHE.mkdir(parents=True, exist_ok=True)
    cp = CACHE / (video.parent.parent.name + "_" + video.stem + ".npy")
    if cp.is_file():
        pose = np.load(cp)
    else:
        pose, _fps, _n = extract_pose(video)
        np.save(cp, pose)
    good = np.where(np.isfinite(pose).all(axis=(1, 2)))[0]
    pose_n = normalize(pose[good])
    n, bounds = count_reps(pose_n, exercise=c["exercise"])
    kin, _ = compute_set_kinematics(pose_n, bounds, c["exercise"])
    selected = load_m3v2_selected()
    risk = [_risk_from_kinematics(kin, i, selected=selected) for i in range(len(kin))]
    msgs, _ = _decide_on_set(pose_n, c["exercise"], None, PolicyV2(selected=selected), Voice(enabled=False), selected=selected)
    events = {}
    for m in msgs:
        t = (m.get("msg") or "").lower()
        if "stop" in t:
            events[m["rep"]] = "stop"
        elif "slow" in t:
            events.setdefault(m["rep"], "slow")
    rep_end_s = [good[min(e, len(good) - 1)] / 30.0 for _s, e in bounds]
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(vb.fit(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), VID_W, VID_H))
    cap.release()
    return dict(c, video=video, risk=[0.0 if not np.isfinite(r) else float(r) for r in risk], events=events,
                rep_end_s=rep_end_s, frames=frames, fps=fps, dur=len(frames) / fps, reps=int(n))


def _verdict(a, done):
    stop = [k for k in done if a["events"].get(k) == "stop"]
    slow = [k for k in done if a["events"].get(k) == "slow"]
    if stop:
        return f"STOP · rep {stop[0] + 1}", vb.STOP
    if slow:
        return f"Slow down · rep {slow[0] + 1}", vb.WARN
    return "Keep going", vb.OK


def m3_grid_segment(speed: float = 2.0, hold_s: float = 3.0, subtitle: str | None = None, title: str | None = None):
    vb.set_accent("m3")
    clips = [analyse(c) for c in CLIPS]
    for a in clips:
        print(f"  {a['who']} · {a['what']}: {a['reps']} reps, events {a['events']}", flush=True)
    base, d = vb.canvas()
    vb.text(d, (60, 40), title or "Model 3 · four people, one rule", 54, "bold")
    vb.text(d, (60, 112), subtitle or "Each bar = one rep, compared with that person's own first reps · videos sped up 2–2.5×", 26, "regular", vb.MUTED)
    boxes = [(50, 180), (985, 180), (50, 620), (985, 620)]
    PW, PH = 885, 420
    for (x0, y0), a in zip(boxes, clips):
        vb.panel(d, (x0, y0, x0 + PW, y0 + PH))
        vb.text(d, (x0 + 340, y0 + 20), f"{a['who']} · {a['what']}", 30, "bold")
        vb.text(d, (x0 + 340, y0 + 58), a["tag"], 16, "bold", vb.ACCENT)
    lx = 60
    for col, lab in [((70, 78, 96), "warm-up (reps 1–3, no cue)"), (vb.OK, "as fast"), (vb.WARN, "10–20 % slower"), (vb.STOP, "≥ 20 % slower → Slow down · 2 in a row → Stop")]:
        d.rounded_rectangle((lx, H_LEG + 4, lx + 18, H_LEG + 22), radius=4, fill=col)
        vb.text(d, (lx + 26, H_LEG), lab, 20, "regular", vb.MUTED)
        lx += 26 + vb.tw(lab, 20) + 34
    base_np = vb.to_np(base)
    n_total = int(max(a["dur"] / a.get("speed", speed) for a in clips) * vb.FPS + hold_s * vb.FPS)

    def fn(i):
        t0 = i / vb.FPS
        im = Image.fromarray(base_np.copy())
        dd = ImageDraw.Draw(im)
        for (x0, y0), a in zip(boxes, clips):
            t = t0 * a.get("speed", speed)  # per-clip playback speed (display only)
            fr = a["frames"][min(len(a["frames"]) - 1, int(t * a["fps"]))]
            im.paste(Image.fromarray(fr), (x0 + 15 + (VID_W - fr.shape[1]) // 2, y0 + 15 + (VID_H - fr.shape[0]) // 2))
            done = [k for k, e in enumerate(a["rep_end_s"]) if e <= t]
            L, R, T, B = x0 + 380, x0 + PW - 25, y0 + 80, y0 + 290
            ymax = 0.5
            yv = lambda v: B - min(ymax, max(0.0, v)) / ymax * (B - T)
            for v in (0.0, 0.2, 0.4):
                dd.line((L, yv(v), R, yv(v)), fill=(46, 54, 72), width=1)
                vb.text(dd, (L - 10, yv(v)), f"{int(v * 100)}%", 16, "regular", vb.MUTED, anchor="rm")
            for xx in range(L, R, 14):
                dd.line((xx, yv(0.2), xx + 7, yv(0.2)), fill=(200, 90, 90), width=2)
            slot = (R - L) / max(1, a["reps"])
            bw = min(34, slot * 0.7)
            for k in done:
                v = a["risk"][k] if k < len(a["risk"]) else 0.0
                col = (70, 78, 96) if k < 3 else (vb.STOP if v >= 0.2 else (vb.WARN if v >= 0.1 else vb.OK))
                bx = L + k * slot + (slot - bw) / 2
                dd.rounded_rectangle((bx, min(yv(v), B - 4), bx + bw, B), radius=4, fill=col)
            verdict, col = _verdict(a, done)
            vb.text(dd, (x0 + 340, y0 + 318), verdict, 44, "bold", col)
            vb.text(dd, (x0 + 340, y0 + 374), f"rep {len(done)} of {a['reps']}", 22, "regular", vb.MUTED)
        return vb.to_np(im)

    return n_total, fn


H_LEG = 1050 - 6


def main():
    import imageio_ffmpeg
    n, fn = m3_grid_segment()
    out = ROOT / "reports" / "final" / "deck" / "media" / "m3_multi.mp4"
    w = imageio_ffmpeg.write_frames(str(out), (vb.W, vb.H), fps=vb.FPS, codec="libx264", pix_fmt_out="yuv420p",
                                    quality=7, macro_block_size=8, output_params=["-movflags", "+faststart"])
    w.send(None)
    for i in range(n):
        w.send(np.ascontiguousarray(fn(i)))
    w.close()
    cv2.imwrite("C:/awc_tmp/m3grid_last.jpg", cv2.cvtColor(fn(n - 1), cv2.COLOR_RGB2BGR))
    cv2.imwrite("C:/awc_tmp/m3grid_mid.jpg", cv2.cvtColor(fn(n // 2), cv2.COLOR_RGB2BGR))
    print("->", out, round(n / vb.FPS, 1), "s")


if __name__ == "__main__":
    main()
