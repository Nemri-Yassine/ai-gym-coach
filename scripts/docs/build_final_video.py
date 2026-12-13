"""Build the full project demo video for the final validation.

One 1920x1080 MP4, no audio (narrate live), ~2.5 min:
title -> pipeline -> data -> gym station -> Model 1 -> Model 2 -> Model 3 -> Big Data -> results -> next steps.

Every number on screen comes from the project's own outputs (reports/, experiments/,
the per-rep coach replay below). Model 3 footage is rendered here from the real
coach replay on partner/2026-11-10_PUSHUP set 1 (velocity v2 + PolicyV2 rule).

    python scripts/docs/build_final_video.py            # -> reports/final/AI_Workout_Coach_Demo.mp4
    python scripts/docs/build_final_video.py --preview  # a few PNG frames only
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "final" / "AI_Workout_Coach_Demo.mp4"
W, H, FPS = 1920, 1080, 30

BG = (12, 16, 24)
PANEL = (22, 28, 40)
INK = (236, 240, 248)
MUTED = (140, 150, 170)
ACCENT = (110, 140, 255)
OK = (80, 200, 120)
WARN = (240, 180, 60)
STOP = (240, 90, 90)

WK2 = ROOT / "reports" / "validation2" / "demo" / "week2"
FIN = ROOT / "reports" / "final" / "demo"
FIG = ROOT / "reports" / "figures"
PUSH = ROOT / "data" / "raw" / "own_recordings" / "partner" / "2026-11-10_PUSHUP"


# ---------------------------------------------------------------- drawing

_FONTS: dict = {}


def font(size: int, weight: str = "regular") -> ImageFont.FreeTypeFont:
    files = {"regular": "segoeui.ttf", "bold": "segoeuib.ttf", "semi": "seguisb.ttf",
             "light": "segoeuil.ttf", "mono": "consola.ttf", "sym": "seguisym.ttf"}
    key = (size, weight)
    if key not in _FONTS:
        _FONTS[key] = ImageFont.truetype(f"C:/Windows/Fonts/{files[weight]}", size)
    return _FONTS[key]


SECTION = {  # one colour per section (cards read the global ACCENT when they are built)
    "intro": (110, 140, 255), "m1": (51, 140, 237), "m2": (152, 135, 239), "m3": (231, 102, 36),
    "big": (0, 184, 148), "problems": (251, 179, 21), "goals": (10, 172, 35),
}
_BG_CACHE: dict = {}


def set_accent(name: str):
    global ACCENT
    ACCENT = SECTION[name]


def _themed_bg(col) -> Image.Image:
    """Dark background with a soft glow of the section colour (top right) and a colour bar on top."""
    if col not in _BG_CACHE:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        glow = np.exp(-(((xx - W * 0.92) / (W * 0.45)) ** 2 + ((yy + H * 0.15) / (H * 0.75)) ** 2))
        glow2 = np.exp(-(((xx + W * 0.05) / (W * 0.35)) ** 2 + ((yy - H * 1.05) / (H * 0.5)) ** 2))
        a = (0.20 * glow + 0.08 * glow2)[..., None]
        img = np.array(BG, np.float32) * (1 - a) + np.array(col, np.float32) * a
        bar = np.linspace(0, 1, W, dtype=np.float32)[None, :, None]
        light = np.minimum(255, np.array(col, np.float32) * 1.35)
        img[:8] = np.array(col, np.float32) * (1 - bar) + light * bar
        _BG_CACHE[col] = Image.fromarray(img.clip(0, 255).astype(np.uint8))
    return _BG_CACHE[col]


def canvas() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    im = _themed_bg(ACCENT).copy()
    return im, ImageDraw.Draw(im)


def trim(seg, seconds: float):
    n, fn = seg
    return min(n, int(seconds * FPS)), fn


def text(d, xy, s, size=40, weight="regular", fill=INK, anchor="la"):
    d.text(xy, s, font=font(size, weight), fill=fill, anchor=anchor)


def tw(s, size, weight="regular") -> int:
    return int(font(size, weight).getlength(s))


def panel(d, box, fill=PANEL, r=18, outline=None):
    if fill == PANEL:  # tint panels with the section colour
        fill = tuple(int(p * 0.86 + a * 0.14) for p, a in zip(PANEL, ACCENT))
        if outline is None:
            outline = tuple(int(p * 0.6 + a * 0.4) for p, a in zip(PANEL, ACCENT))
    d.rounded_rectangle(box, radius=r, fill=fill, outline=outline, width=2)


def footer(d, label: str):
    text(d, (60, H - 50), "AI WORKOUT COACH", 20, "bold", ACCENT)
    text(d, (W - 60, H - 50), label, 20, "regular", MUTED, anchor="ra")


def to_np(im: Image.Image) -> np.ndarray:
    return np.asarray(im, dtype=np.uint8)


# ---------------------------------------------------------------- segments
# A segment is (n_frames, frame_fn(i) -> np.ndarray HxWx3 RGB).


def still(im: Image.Image, seconds: float):
    arr = to_np(im)
    return int(seconds * FPS), lambda i: arr


def reveal(build, steps: int, seconds: float, step_s: float = 0.7):
    """build(k) -> Image with the first k items drawn; k grows every step_s."""
    cache = {}

    def fn(i):
        k = min(steps, 1 + int(i / (step_s * FPS)))
        if k not in cache:
            cache[k] = to_np(build(k))
        return cache[k]
    return int(seconds * FPS), fn


def video_frames(path: Path, start: float = 0.0, end: float | None = None):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    ok = True
    while ok:
        ok, fr = cap.read()
        if ok:
            frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    dur = len(frames) / fps
    end = dur if end is None else min(end, dur)
    out_n = int((end - start) * FPS)
    idx = [min(len(frames) - 1, int((start + j / FPS) * fps)) for j in range(out_n)]
    return [frames[k] for k in idx]


def fit(frame: np.ndarray, box_w: int, box_h: int) -> np.ndarray:
    h, w = frame.shape[:2]
    s = min(box_w / w, box_h / h)
    return cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


def clip(path: Path, start=0.0, end=None, caption: str | None = None, tag: str | None = None):
    """Full-screen clip (already 1920x1080 annotated, or letterboxed) + optional caption bar."""
    frames = video_frames(path, start, end)
    cap_img = None
    if caption or tag:
        cap_img = Image.new("RGBA", (W, 70), (0, 0, 0, 0))
        cd = ImageDraw.Draw(cap_img)
        label = caption or ""
        wbox = tw(label, 30, "semi") + (tw(tag, 22, "bold") + 40 if tag else 0) + 60
        cd.rounded_rectangle((W // 2 - wbox // 2, 4, W // 2 + wbox // 2, 64), radius=14, fill=(8, 10, 16, 215))
        x = W // 2 - wbox // 2 + 30
        if tag:
            cd.text((x, 22), tag, font=font(22, "bold"), fill=ACCENT)
            x += tw(tag, 22, "bold") + 40
        cd.text((x, 14), label, font=font(30, "semi"), fill=INK)

    def fn(i):
        fr = frames[i]
        if fr.shape[0] != H or fr.shape[1] != W:
            small = fit(fr, W, H)
            base = np.full((H, W, 3), BG, np.uint8)
            y0, x0 = (H - small.shape[0]) // 2, (W - small.shape[1]) // 2
            base[y0:y0 + small.shape[0], x0:x0 + small.shape[1]] = small
            fr = base
        if cap_img is None:
            return fr
        im = Image.fromarray(fr)
        im.paste(cap_img, (0, H - 100), cap_img)
        return to_np(im)
    return len(frames), fn


def side_by_side(left: Path, right: Path, title: str, l_label: str, r_label: str,
                 l_note: str, r_note: str, l_col, r_col, sub: str):
    lf, rf = video_frames(left), video_frames(right)
    n = min(len(lf), len(rf))
    bw, bh = 900, 506
    base, d = canvas()
    text(d, (60, 50), title, 50, "bold")
    text(d, (60, 118), sub, 26, "regular", MUTED)
    for k, (lab, note, col) in enumerate([(l_label, l_note, l_col), (r_label, r_note, r_col)]):
        x = 40 + k * (bw + 40) + 20
        text(d, (x, 196), lab, 30, "semi", INK)
        panel(d, (x, 760, x + bw, 860), r=14)
        text(d, (x + 24, 786), note, 36, "bold", col)
    footer(d, "Model 2 · form check")
    base_np = to_np(base)

    def fn(i):
        out = base_np.copy()
        for k, frames in enumerate((lf, rf)):
            fr = fit(frames[i], bw, bh)
            x = 40 + k * (bw + 40) + 20
            out[240:240 + fr.shape[0], x:x + fr.shape[1]] = fr
        return out
    return n, fn


def fade(seg, fade_s: float = 0.35):
    n, fn = seg
    f = max(1, int(fade_s * FPS))

    def g(i):
        fr = fn(i)
        a = min(1.0, (i + 1) / f, (n - i) / f)
        if a >= 1.0:
            return fr
        return (fr.astype(np.float32) * a).astype(np.uint8)
    return n, g


# ---------------------------------------------------------------- cards

def title_card():
    im, d = canvas()
    d.rectangle((0, 0, 14, H), fill=ACCENT)
    text(d, (140, 300), "AI Workout Coach", 110, "bold")
    text(d, (144, 450), "Most apps tell you what you did.", 50, "light", MUTED)
    text(d, (144, 515), "Ours tells you when to stop.", 50, "semi", INK)
    text(d, (144, 680), "Phone camera  +  Galaxy Watch 7   ·   3 models trained by us   ·   Spark + Kafka", 30, "regular", MUTED)
    text(d, (144, 760), "Yassine Nemri  ·  Iheb Lamouchi", 34, "semi", ACCENT)
    text(d, (144, 810), "Deep Learning & Big Data  ·  2026–2027", 28, "regular", MUTED)
    return still(im, 5)


def section_card(num: str, title: str, question: str, seconds=3.2):
    # full-bleed diagonal gradient in the section colour
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    t = ((xx / W) * 0.65 + (yy / H) * 0.35)[..., None]
    c = np.array(ACCENT, np.float32)
    img = c * 0.55 * (1 - t) + np.array(BG, np.float32) * t
    im = Image.fromarray(img.clip(0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    text(d, (140, 330), num, 200, "bold", INK)
    text(d, (380, 380), title, 76, "bold", INK)
    text(d, (384, 490), question, 38, "regular", (215, 222, 238))
    return still(im, seconds)


def pipeline_card():
    boxes = [
        ("Phone camera", "iPhone / Poco, 30 fps", (90, 250)),
        ("Galaxy Watch 7", "heart rate over BLE", (90, 560)),
        ("Skeleton", "MediaPipe, 18 joints", (520, 250)),
        ("Kafka", "pose + HR streams", (520, 560)),
        ("Model 1", "which exercise + reps", (950, 170)),
        ("Model 2", "is this rep good?", (950, 405)),
        ("Model 3", "fatigue → risk", (950, 640)),
        ("Coach", "Keep going · Slow down · Stop", (1390, 405)),
        ("Spark", "session history, baselines", (1390, 700)),
    ]
    links = [(0, 2), (1, 3), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (8, 6)]

    def build(k):
        im, d = canvas()
        text(d, (60, 50), "How it works", 56, "bold")
        text(d, (60, 128), "Capture → stream → three models → one decision", 28, "regular", MUTED)
        bw, bh = 400, 150
        centers = {}
        for j, (t, s, (x, y)) in enumerate(boxes):
            centers[j] = (x + bw // 2, y + bh // 2, x, y)
        for a, b in links:
            if a < k and b < k:
                xa, ya, *_ = centers[a]
                xb, yb, *_ = centers[b]
                d.line((xa, ya, xb, yb), fill=(60, 72, 100), width=5)
        for j, (t, s, (x, y)) in enumerate(boxes[:k]):
            col = ACCENT if t.startswith("Model") else (OK if t == "Coach" else (70, 80, 105))
            panel(d, (x, y, x + bw, y + bh), outline=col)
            text(d, (x + 28, y + 26), t, 40, "bold", INK)
            text(d, (x + 28, y + 88), s, 26, "regular", MUTED)
        footer(d, "Pipeline")
        return im
    return reveal(build, len(boxes), 8.5, 0.55)


def data_card():
    cards = [
        ("MM-Fit", "21 sessions · 10 people · 10 exercises", ["Pose 2D/3D + watch IMU + heart rate", "70.8 M sensor rows · 6,160 reps", "→ Model 1, reps, Model 3"]),
        ("EC3D", "Good vs bad reps", ["371 reps · 8 mistake types", "squat · lunge · plank", "→ Model 2"]),
        ("Our recordings", "iPhone + Galaxy Watch 7", ["2 people · 22 sets · 9 exercises", "video + heart rate + typed RPE", "→ real-life test (never trained on)"]),
    ]
    im, d = canvas()
    text(d, (60, 50), "Data", 56, "bold")
    text(d, (60, 128), "Public datasets to train, our own gym recordings to test", 28, "regular", MUTED)
    for j, (t, s, lines) in enumerate(cards):
        x = 60 + j * 610
        panel(d, (x, 230, x + 570, 820), outline=ACCENT if j == 2 else None)
        text(d, (x + 36, 270), t, 52, "bold", ACCENT if j == 2 else INK)
        text(d, (x + 36, 350), s, 28, "semi", MUTED)
        for k, line in enumerate(lines):
            text(d, (x + 36, 470 + k * 80), line, 30, "regular", INK)
    footer(d, "Data")
    return still(im, 6)


def station_card():
    shot = Image.open(ROOT / "scripts" / "docs" / "assets" / "station.jpg").convert("RGB")
    shot = shot.crop((0, 0, 800, 350))
    # hide the phone PIN, QR code and PIN-bearing URL
    for box in [(26, 95, 182, 250), (192, 106, 300, 142), (192, 142, 440, 162)]:
        region = shot.crop(box).filter(ImageFilter.GaussianBlur(10))
        shot.paste(region, box[:2])
    shot = shot.resize((1120, 490), Image.LANCZOS)
    im, d = canvas()
    text(d, (60, 50), "Capture: our gym station", 56, "bold")
    text(d, (60, 128), "Laptop + iPhone over Wi-Fi (HTTPS / WebRTC) + Galaxy Watch heart rate over Bluetooth", 28, "regular", MUTED)
    im.paste(shot, (60, 220))
    d.rectangle((60, 220, 1180, 710), outline=(60, 72, 100), width=2)
    bullets = [
        ("Scan QR", "phone camera streams to laptop"),
        ("Watch HR", "BLE, clock-synced (3.5 ms RTT)"),
        ("Each set", "video + HR + reps + RPE saved"),
        ("After set", "pose → M1 → reps → M2 → HR"),
        ("One command", "after_session.py → report"),
    ]
    for k, (a, b) in enumerate(bullets):
        y = 230 + k * 100
        text(d, (1240, y), a, 32, "bold", ACCENT)
        text(d, (1240, y + 44), b, 26, "regular", INK)
    text(d, (60, 760), "Live demo during the presentation.", 30, "semi", OK)
    footer(d, "Real-life capture")
    return still(im, 7)


def numbers_card(title: str, sub: str, items: list[tuple[str, str, str]], label: str, seconds=6.0):
    im, d = canvas()
    text(d, (60, 50), title, 56, "bold")
    text(d, (60, 128), sub, 28, "regular", MUTED)
    n = len(items)
    cw = (W - 120 - (n - 1) * 40) // n
    for j, (big, what, note) in enumerate(items):
        x = 60 + j * (cw + 40)
        panel(d, (x, 260, x + cw, 760))
        col = STOP if note.startswith("!") else (OK if note.startswith("+") else ACCENT)
        text(d, (x + 40, 300), big, 110, "bold", col)
        text(d, (x + 40, 470), what, 32, "semi", INK)
        y = 540
        for line in note.lstrip("!+").split("|"):
            text(d, (x + 40, y), line.strip(), 26, "regular", MUTED)
            y += 40
    footer(d, label)
    return still(im, seconds)


def figure_card(title: str, sub: str, fig: Path, notes: list[str], label: str, seconds=6.0):
    im, d = canvas()
    text(d, (60, 50), title, 56, "bold")
    text(d, (60, 128), sub, 28, "regular", MUTED)
    f = Image.open(fig).convert("RGB")
    s = min(1000 / f.width, 760 / f.height)
    f = f.resize((int(f.width * s), int(f.height * s)), Image.LANCZOS)
    panel(d, (50, 210, 70 + f.width, 230 + f.height), fill=(255, 255, 255), r=10)
    im.paste(f, (60, 220))
    for k, line in enumerate(notes):
        col = INK
        if line.startswith("!"):
            col, line = STOP, line[1:]
        elif line.startswith("+"):
            col, line = OK, line[1:]
        text(d, (1140, 260 + k * 70), line, 32, "semi", col)
    footer(d, label)
    return still(im, seconds)


def m3_nogo_card():
    im, d = canvas()
    text(d, (60, 50), "Model 3 · what we found", 56, "bold")
    text(d, (60, 128), "We tested whether fatigue can be learned from the public data — and report the answer honestly", 28, "regular", MUTED)
    rows = [
        (STOP, "MM-Fit: NO-GO", "Sets stop before people tire: median end-of-set speed loss ≈ 0, all 95% CIs include 1.0"),
        (WARN, "RQ2 heart rate · RQ3 personal baseline", "No gain on MM-Fit (Δ = +0.02 / −0.02) — the data cannot answer it"),
        (OK, "What works: velocity-loss rule", "Causal per-rep speed loss → Slow down / Stop (2 reps in a row ≥ 0.20)"),
        (OK, "0 false stops", "on 6 new public clips; slows down at the real end of a set (left)"),
        (ACCENT, "Ready for the real test", "To-failure recording plan + quality gate: sets with varied RPE over 3 days"),
    ]
    for k, (col, a, b) in enumerate(rows):
        y = 230 + k * 150
        d.rounded_rectangle((60, y, 72, y + 110), radius=6, fill=col)
        text(d, (100, y + 4), a, 40, "bold", col)
        text(d, (100, y + 62), b, 28, "regular", INK)
    footer(d, "Model 3 · fatigue")
    return still(im, 9)


def bigdata_card():
    im, d = canvas()
    text(d, (60, 50), "Big Data: Spark + Kafka", 56, "bold")
    text(d, (60, 128), "Real outputs from our runs", 28, "regular", MUTED)
    f = Image.open(FIG / "spark_runtime.png").convert("RGB")
    f = f.resize((int(f.width * 1.15), int(f.height * 1.15)), Image.LANCZOS)
    panel(d, (50, 210, 70 + f.width, 230 + f.height), fill=(255, 255, 255), r=10)
    im.paste(f, (60, 220))
    text(d, (60, 260 + f.height), "Spark sync of MM-Fit: 1,460,366 rows", 30, "semi")
    text(d, (60, 305 + f.height), "57.7 s → 40.9 s → 37.1 s on 1 / 2 / 4 cores", 28, "regular", MUTED)
    text(d, (60, 350 + f.height), "Rep history: 5,918 MM-Fit reps + 269 own reps", 28, "regular", MUTED)
    tx, ty = 840, 220
    panel(d, (tx, ty, W - 60, 900), fill=(6, 8, 12), r=14)
    lines = [
        ("$ python -m awc.streaming.pose_producer --video w20", ACCENT),
        ("  frames 1345 · 29.7 msg/s → topic pose.keypoints", INK),
        ("$ python -m awc.streaming.hr_producer --source replay", ACCENT),
        ("  44 messages · 1.0 msg/s → topic watch.hr", INK),
        ("$ python -m awc.coach.live --kafka --replay w20", ACCENT),
        ("  18 reps scored → topic coach.events", INK),
        ("  model latency  1.3 ms (median)", OK),
        ("  end-to-end     camera frame → message", INK),
        ("", INK),
        ("$ python -m awc.bigdata.history --own", ACCENT),
        ("  own_rep_table.parquet · velocity v2 per rep", INK),
        ("$ python -m pytest -q", ACCENT),
        ("  137 passed, 1 skipped", OK),
    ]
    for k, (s, col) in enumerate(lines):
        text(d, (tx + 30, ty + 30 + k * 49), s, 26, "mono", col)
    footer(d, "Big Data")
    return still(im, 8)


def results_card():
    rows = [
        ("Model 1 · exercise", "0.884 macro-F1", "unseen MM-Fit people", "0.70 set accuracy", "our phone, zero-shot"),
        ("Reps", "0.49 MAE", "616 MM-Fit sets", "±1 on 6/6", "new public clips"),
        ("Model 2 · form", "56 / 72 / 83 %", "squat / lunge / plank (LOPO)", "2/3 pairs", "wrong < correct, tempo-matched"),
        ("Model 3 · fatigue", "NO-GO on MM-Fit", "honest negative result", "0 false stops", "slow-down at real set end"),
        ("Big Data", "1.46 M rows", "Spark · Kafka 30 msg/s", "137 tests", "all green"),
    ]
    im, d = canvas()
    text(d, (60, 50), "Results", 56, "bold")
    text(d, (60, 128), "Benchmarks on data the models never saw", 28, "regular", MUTED)
    xs = [60, 560, 1220]
    text(d, (xs[1], 200), "PUBLIC BENCHMARK", 22, "bold", MUTED)
    text(d, (xs[2], 200), "REAL LIFE", 22, "bold", MUTED)
    for k, (a, b1, b2, c1, c2) in enumerate(rows):
        y = 250 + k * 140
        panel(d, (50, y, W - 50, y + 120), r=14)
        text(d, (xs[0] + 30, y + 36), a, 34, "bold")
        text(d, (xs[1], y + 14), b1, 40, "bold", STOP if "NO-GO" in b1 else ACCENT)
        text(d, (xs[1], y + 70), b2, 24, "regular", MUTED)
        text(d, (xs[2], y + 14), c1, 40, "bold", OK)
        text(d, (xs[2], y + 70), c2, 24, "regular", MUTED)
    footer(d, "Results")
    return still(im, 9)


SER1, SER2 = (51, 140, 237), (231, 102, 36)
GOOD, WARNS, CRIT = (10, 172, 35), (251, 179, 21), (220, 60, 61)


def m3_real_card():
    """Elshafei labelled fatigue: speed vs own first set per set + rule outcome (reports/m3_elshafei.md)."""
    sets = [("P0", 0, 1.17), ("P0", 0, 1.13), ("P0", 1, 0.75),
            ("P1", 0, 0.91), ("P1", 0, 0.89), ("P1", 1, 0.77), ("P1", 1, 0.72),
            ("P3", 0, 1.04), ("P3", 0, 1.05), ("P3", 1, 1.28),
            ("P4", 0, 1.03), ("P4", 0, 1.12), ("P4", 1, 0.79)]
    im, d = canvas()
    text(d, (60, 50), "Model 3 · on data that does reach fatigue", 56, "bold")
    text(d, (60, 128), "Elshafei biceps curls (labelled fresh / fatigued sets, wrist IMU) · 4 real people · test only", 28, "regular", MUTED)
    panel(d, (50, 210, 1150, 900))
    L, R, T, B, ymax = 150, 1120, 300, 800, 1.4
    y = lambda v: B - v / ymax * (B - T)
    for v in (0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4):
        d.line((L, y(v), R, y(v)), fill=(36, 44, 60), width=1)
        text(d, (L - 14, y(v)), f"{v:.1f}×", 20, "regular", MUTED, anchor="rm")
    for x in range(L, R, 18):
        d.line((x, y(0.8), x + 9, y(0.8)), fill=(170, 178, 196), width=2)
    d.rounded_rectangle((90, 236, 108, 254), radius=4, fill=SER1); text(d, (118, 232), "fresh set", 22, "regular", MUTED)
    d.rounded_rectangle((250, 236, 268, 254), radius=4, fill=SER2); text(d, (278, 232), "fatigued set", 22, "regular", MUTED)
    for xx in range(450, 490, 14):
        d.line((xx, 245, xx + 8, 245), fill=(170, 178, 196), width=2)
    text(d, (500, 232), "0.80× = 20 % slower → stop zone", 22, "regular", MUTED)
    bw, x = 52, L + 30
    prev = None
    for person, fat, v in sets:
        if prev and person != prev:
            x += 40
        if person != prev:
            group_x = x
        top = y(v)
        d.rounded_rectangle((x, top, x + bw, B), radius=5, fill=SER2 if fat else SER1)
        d.rectangle((x, B - 6, x + bw, B), fill=SER2 if fat else SER1)
        if fat:
            text(d, (x + bw // 2, top - 10), f"{v:.2f}×", 20, "semi", INK, anchor="ms")
        x += bw + 3
        nxt = sets[sets.index((person, fat, v)) + 1][0] if sets.index((person, fat, v)) + 1 < len(sets) else None
        if nxt != person:
            text(d, ((group_x + x) // 2, B + 20), person, 24, "semi", INK, anchor="ma")
        prev = person
    text(d, (90, 860), "Rep speed of each set vs the person's first set. P3's fatigued set is the one the rule missed.", 20, "regular", MUTED)
    tiles = [("4/5", "fatigued sets stopped", GOOD), ("0/8", "fresh sets stopped", GOOD),
             ("0.77× vs 1.04×", "rep speed, fatigued vs fresh", ACCENT), ("0 / 12", "stops on long public sets", GOOD)]
    for k, (big, lab, col) in enumerate(tiles):
        yy = 210 + k * 175
        panel(d, (1190, yy, W - 50, yy + 155))
        text(d, (1220, yy + 18), big, 64 if len(big) < 8 else 50, "bold", col)
        text(d, (1220, yy + 108), lab, 24, "semi", INK)
    footer(d, "Model 3 · external fatigue labels")
    return still(im, 10)


def problems_card():
    items = [
        ("Iheb's knee injury", "blocked recording our own sessions (planned 3–6 weeks to failure)", True),
        ("Public data never reaches fatigue", "MM-Fit sets end early → learned fatigue model NO-GO", False),
        ("Camera domain shift", "our phone angle ≠ MM-Fit: 0.88 → 0.70 on our sets", False),
        ("Weak ground truth on our sets", "every set rated RPE 10, reps typed as default 10", False),
        ("Watch Bluetooth drops", "heart rate lost about every 30 s; reconnect + fallback added", False),
        ("Windows tooling", "Kafka only in Docker; Spark needs winutils, storage outside OneDrive", False),
        ("Our own wrong numbers", "cached 0.84 s latency (real 7.8 s), a leaky control: both corrected", False),
        ("External data quality", "fatigue dataset's '10 people' were 4 real + 6 copies", False),
    ]
    im, d = canvas()
    text(d, (60, 50), "Problems we faced", 56, "bold")
    text(d, (60, 128), "What slowed us down, and what we did about it", 28, "regular", MUTED)
    for k, (a, b, hi) in enumerate(items):
        col, row = k % 2, k // 2
        x, yy = 60 + col * 910, 220 + row * 175
        panel(d, (x, yy, x + 870, yy + 150), outline=WARNS if hi else None)
        d.rounded_rectangle((x + 26, yy + 30, x + 76, yy + 80), radius=12, fill=(29, 37, 52))
        text(d, (x + 51, yy + 55), str(k + 1), 28, "bold", ACCENT, anchor="mm")
        text(d, (x + 100, yy + 24), a, 32, "bold", WARNS if hi else INK)
        text(d, (x + 100, yy + 80), b, 23, "regular", MUTED)
    footer(d, "Problems")
    return still(im, 11)


def goals_card():
    rows = [
        ("RQ1 · exercises on new people", "macro-F1 ≥ 0.85", "0.884", "good"),
        ("Count reps", "MAE ≤ 0.50", "0.49 · 0.92 long sets", "good"),
        ("Form check beats old squat mark", "> 53 %", "56 % lab · 0.73 gym", "good"),
        ("Live pipeline (station, Kafka, Spark, HR)", "end to end", "75 ms · 137 tests", "good"),
        ("Stop rule catches real fatigue", "fatigued yes, fresh no", "4/5 · 0/8", "good"),
        ("RQ3 · personal baseline beats general", "better AUC", "0.894 vs 0.840 (4 people)", "warn"),
        ("RQ4 · Model 1 on our phone", "≥ 0.80 / ≥ 0.65", "0.70 / 0.50", "crit"),
        ("Learned fatigue model beats the rule", "better than rule", "NO-GO on MM-Fit", "crit"),
        ("RQ2 · heart rate helps", "better than movement", "no data (HR missing)", "crit"),
        ("Own sessions over weeks", "3–6 weeks", "22 sets, 1 day (injury)", "crit"),
    ]
    chip = {"good": ("✓ Reached", GOOD), "warn": ("◐ Trend only", WARNS), "crit": ("✗ Not reached", CRIT)}
    im, d = canvas()
    text(d, (60, 50), "Goals: reached and not reached", 56, "bold")
    xs = [60, 760, 1150, 1620]
    for x, h in zip(xs, ["GOAL", "TARGET", "RESULT", "STATUS"]):
        text(d, (x + 20, 165), h, 20, "bold", MUTED)
    for k, (g, t, r, s) in enumerate(rows):
        yy = 205 + k * 76
        if k % 2 == 0:
            d.rounded_rectangle((50, yy, W - 50, yy + 68), radius=10, fill=PANEL)
        text(d, (xs[0] + 20, yy + 16), g, 28, "semi", INK)
        text(d, (xs[1] + 20, yy + 18), t, 25, "regular", MUTED)
        text(d, (xs[2] + 20, yy + 16), r, 27, "semi", INK)
        lab, col = chip[s]
        glyph, rest = lab[0], lab[2:]
        wlab = tw(rest, 24, "bold") + 36 + 30
        d.rounded_rectangle((xs[3], yy + 12, xs[3] + wlab, yy + 56), radius=22, fill=tuple(int(c * 0.22) + 8 for c in col))
        d.text((xs[3] + 18, yy + 34), glyph, font=font(24, "sym"), fill=col, anchor="lm")
        d.text((xs[3] + 48, yy + 34), rest, font=font(24, "bold"), fill=col, anchor="lm")
    footer(d, "Scorecard")
    return still(im, 11)


def end_card():
    im, d = canvas()
    d.rectangle((0, 0, 14, H), fill=ACCENT)
    text(d, (140, 250), "Next", 90, "bold")
    steps = [
        "Once Iheb has recovered: record to-failure sets with varied RPE on 3+ days",
        "→ answer RQ2 (heart rate) and RQ3 (personal baseline) on our own data",
        "Adapt Model 1 to the phone camera with our labelled sets",
        "Calibrate Model 2 per person on the first sets",
    ]
    for k, s in enumerate(steps):
        text(d, (144, 400 + k * 70), s, 36, "regular", INK if not s.startswith("→") else MUTED)
    text(d, (144, 760), "Thank you", 60, "bold", ACCENT)
    return still(im, 6)


# ---------------------------------------------------------------- Model 3 live view

def m3_segment(speed: float = 1.0):
    """Raw own push-up set + per-rep speed-loss bars + the real coach messages."""
    data = json.loads((ROOT / "scripts" / "docs" / "assets" / "m3_pushups.json").read_text())
    vl = [0.0 if (v is None or not math.isfinite(v)) else float(v) for v in data["series"]["vl_v2"]]
    risk = [0.0 if (v is None or not math.isfinite(v)) else float(v) for v in data["series"]["risk"]]
    bounds = data["bounds"]
    msgs = {}
    for m in data["coach_messages"]:
        k, s = m.split(":", 1)
        msgs[int(k.replace("rep", "").strip())] = s.strip()
    thresh = 0.20

    frames = video_frames(PUSH / "sets" / "set01.mp4")
    ft = np.loadtxt(PUSH / "frames_set01.csv", delimiter=",", skiprows=1)[:, 1]
    hr = np.loadtxt(PUSH / "hr.csv", delimiter=",", skiprows=1)
    src_fps = 576 / 19.18

    def hr_at(fi):
        """Nearest watch reading within 3 s, else None (BLE link dropped)."""
        t = ft[min(fi, len(ft) - 1)]
        j = int(np.argmin(np.abs(hr[:, 0] - t)))
        return int(hr[j, 1]) if abs(hr[j, 0] - t) <= 3000 else None

    # static background
    base, d = canvas()
    text(d, (700, 50), "Model 3 · when to stop", 56, "bold")
    text(d, (700, 128), "Our recording · partner · push-ups · speed of every rep vs the first reps", 28, "regular", MUTED)
    cx0, cy0, cx1, cy1 = 760, 300, 1840, 720
    panel(d, (700, 230, W - 50, 790))
    ymax = 0.5
    for v in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        y = cy1 - (v / ymax) * (cy1 - cy0)
        d.line((cx0, y, cx1, y), fill=(40, 48, 66), width=1)
        text(d, (cx0 - 14, y), f"{int(v * 100)}%", 20, "regular", MUTED, anchor="rm")
    text(d, (730, 250), "SPEED LOSS PER REP", 22, "bold", MUTED)
    lx = 1150
    for col, lab in [(OK, "keep going"), (WARN, "risk ≥ 0.10"), (STOP, "risk ≥ 0.20 → Slow down  (2 in a row → Stop)")]:
        d.rounded_rectangle((lx, 254, lx + 18, 272), radius=4, fill=col)
        text(d, (lx + 26, 250), lab, 20, "regular", MUTED)
        lx += 26 + tw(lab, 20) + 30
    text(d, (W - 60, H - 50), "Model 3 · fatigue", 20, "regular", MUTED, anchor="ra")
    base_np = to_np(base)

    n_reps = len(bounds)
    slot = (cx1 - cx0) / n_reps

    def fn(i):
        fi = min(len(frames) - 1, int(i * speed / FPS * src_fps))
        im = Image.fromarray(base_np.copy())
        dd = ImageDraw.Draw(im)
        vid = fit(frames[min(int(i * speed), len(frames) - 1)], 600, 950)
        im.paste(Image.fromarray(vid), (60, 50))
        done = [k for k, (s, e) in enumerate(bounds) if e <= fi]
        # threshold line (risk scale shown as text)
        for k in done:
            x = cx0 + k * slot + slot * 0.18
            v = max(0.0, min(ymax, vl[k]))
            y = cy1 - (v / ymax) * (cy1 - cy0)
            col = STOP if risk[k] >= thresh else (WARN if risk[k] >= thresh * 0.5 else OK)
            dd.rounded_rectangle((x, min(y, cy1 - 4), x + slot * 0.64, cy1), radius=6, fill=col)
            text(dd, (x + slot * 0.32, cy1 + 16), str(k + 1), 22, "semi", MUTED, anchor="ma")
        # live readouts
        cur = len(done)
        panel(dd, (700, 820, 1080, 1000))
        text(dd, (730, 836), "REPS", 22, "bold", MUTED)
        text(dd, (730, 866), str(cur), 90, "bold", OK)
        panel(dd, (1100, 820, 1440, 1000))
        text(dd, (1130, 836), "HEART RATE", 22, "bold", MUTED)
        bpm = hr_at(fi)
        if bpm is None:
            text(dd, (1130, 876), "—", 60, "bold", MUTED)
            text(dd, (1130, 950), "no watch signal (BLE drop)", 22, "regular", MUTED)
        else:
            text(dd, (1130, 866), f"{bpm}", 90, "bold", STOP)
            text(dd, (1130 + tw(f"{bpm}", 90, "bold") + 12, 940), "bpm", 26, "regular", MUTED)
        panel(dd, (1460, 820, W - 50, 1000))
        text(dd, (1490, 836), "COACH", 22, "bold", MUTED)
        last = max([k for k in msgs if k in done], default=None)
        if last is not None:
            m = msgs[last]
            col = STOP if "stop" in m.lower() else (WARN if "slow" in m.lower() else OK)
            short = "Slow down" if "slow" in m.lower() else ("STOP" if "stop" in m.lower() else "Good rep")
            text(dd, (1490, 872), short, 56, "bold", col)
            text(dd, (1490, 944), f"rep {last + 1} · risk {risk[last]:.2f}", 24, "regular", MUTED)
        else:
            text(dd, (1490, 880), "…", 56, "bold", MUTED)
        return to_np(im)
    n = int(len(frames) / speed) + int(2.0 * FPS)
    return n, fn


# ---------------------------------------------------------------- main

def _m3_grid():
    """Four people, one rule (scripts/docs/build_m3_grid.py)."""
    spec = importlib.util.spec_from_file_location("m3grid", Path(__file__).with_name("build_m3_grid.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.m3_grid_segment(speed=2.0, hold_s=1.5)


def build_segments():
    """~1:50 cut. Each section sets its colour before its cards are built."""
    set_accent("intro")
    segs = [
        trim(title_card(), 3.5),
        trim(pipeline_card(), 4.5),
        trim(station_card(), 3.5),
    ]
    set_accent("m1")
    segs += [
        section_card("1", "Which exercise? How many reps?", "Model 1 · transformer on the skeleton, trained on MM-Fit", 2.2),
        numbers_card("Model 1 · recognition + rep counting", "Trained on public data, tested on people and cameras it never saw",
                     [("0.884", "macro-F1, unseen people", "MM-Fit test people|target 0.85"),
                      ("0.49", "reps MAE per set", "616 MM-Fit sets|target 0.50"),
                      ("0.70", "set accuracy, our phone", "!our camera, 2 people|target 0.80")],
                     "Model 1", 4.5),
        clip(WK2 / "squats_yassine.mp4", 1.0, 8.0, "Our gym · iPhone + watch · squats recognised, reps counted", "MODEL 1"),
        clip(WK2 / "failure_lateral.mp4", 22.5, 27.0, "Honest failure: lateral raises → jumping jacks", "LIMIT"),
    ]
    set_accent("m2")
    segs += [
        section_card("2", "Is this rep good?", "Model 2 · form check per rep", 2.2),
        clip(WK2 / "form_demo.mp4", 0.0, 8.0, "Correct vs knees inward · person never seen in training", "MODEL 2"),
        trim(side_by_side(FIN / "curls_10s_correct.mp4", FIN / "curls_10s_wrong.mp4",
                          "Model 2 · same exercise, two forms", "Correct curls", "Wrong curls (swinging)",
                          "P(correct) 0.53", "P(correct) 0.11 → check form", ACCENT, STOP,
                          "New people, new camera · wrong form scored lower on 2 of 3 pairs"), 8.0),
    ]
    set_accent("m3")
    segs += [
        section_card("3", "When should you stop?", "Model 3 · speed of every rep vs your baseline → Slow down / Stop", 2.2),
        m3_segment(speed=1.5),
        _m3_grid(),
        trim(m3_nogo_card(), 4.5),
        trim(m3_real_card(), 7.0),
    ]
    set_accent("big")
    segs += [trim(bigdata_card(), 4.0)]
    set_accent("problems")
    segs += [trim(problems_card(), 7.0)]
    set_accent("goals")
    segs += [trim(goals_card(), 7.0)]
    set_accent("intro")
    segs += [trim(end_card(), 4.0)]
    return [fade(s) for s in segs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true", help="write a few PNG frames only")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    segs = build_segments()
    total = sum(n for n, _ in segs)
    print(f"{len(segs)} segments · {total / FPS:.1f} s", flush=True)
    if args.preview:
        pdir = Path(args.out).with_suffix("")
        pdir.mkdir(parents=True, exist_ok=True)
        for j, (n, fn) in enumerate(segs):
            Image.fromarray(fn(n // 2)).save(pdir / f"seg{j:02d}.jpg", quality=85)
        print(f"preview -> {pdir}")
        return
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(str(out), (W, H), fps=FPS, codec="libx264",
                                         pix_fmt_out="yuv420p", quality=8, macro_block_size=8,
                                         output_params=["-movflags", "+faststart"])
    writer.send(None)
    done = 0
    for j, (n, fn) in enumerate(segs):
        for i in range(n):
            writer.send(np.ascontiguousarray(fn(i)))
        done += n
        print(f"  segment {j + 1}/{len(segs)} · {done / FPS:.0f}/{total / FPS:.0f} s", flush=True)
    writer.close()
    print(f"-> {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
