"""Turn a gym session into Model 1–3 results and a Model 3 usability check.

    python scripts/after_session.py yassine/2026-11-23_s01
    python scripts/after_session.py --new
    python scripts/after_session.py --new --quick

Steps, per session: import (if the phone JSON is still in the inbox), pose,
manifest + Spark rep table (velocity v2), Model 1 / 2 v2 / 3 + coach replay,
Model 3 own-data eval, session report, log row. Prints a red/green checklist
at the end. ``--quick`` skips the per-set plots. ``--no-spark`` keeps the
pandas rep table (tests and machines without a Java warmup).
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import io
import json
import re
import subprocess
import sys
import traceback
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

import awc.config as cfg
from awc.data.recordings import USERS
from awc.training.tracking import RunTracker, new_run, save_metrics

STEPS = ("import", "pose", "manifest_spark", "models", "m3_eval", "report", "log")
LOG_COLUMNS = [
    "person", "date", "session", "exercise", "set", "rpe", "typed_reps",
    "counted_reps", "m1_label", "m2_verdict", "last_rep_vl_v2", "coach_stop",
    "usable_m3", "usable_m3_reason",
]
# Nose, both wrists, both ankles: if any stays missing, the body is cut off.
BODY_JOINTS = (0, 4, 7, 10, 13)
POSE_OK = 0.90
JSON_NAME = re.compile(
    r"awc_(yassine|partner)_(\d{4}-\d{2}-\d{2})_(.+)_session\.json$"
)


def _c(text: str, color: str) -> str:
    code = {"red": "31", "green": "32", "yellow": "33"}.get(color, "0")
    return f"\033[{code}m{text}\033[0m"


def _load_script(rel: str):
    path = cfg.ROOT / "scripts" / rel
    name = "awc_script_" + path.stem
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def parse_spec(spec: str) -> tuple[str, str]:
    part = spec.replace("\\", "/").strip("/")
    if "/" not in part:
        raise SystemExit("session must look like person/YYYY-MM-DD_id")
    person, folder = part.split("/", 1)
    if person not in USERS:
        raise SystemExit(f"person must be one of {USERS}, got {person}")
    return person, folder


def session_date(folder: str) -> str:
    return folder.split("_", 1)[0]


def pose_cache_paths(person: str, folder: str, set_n: int) -> tuple[Path, Path]:
    name = f"{folder}_set{int(set_n):02d}"
    base = cfg.OWN_INTERIM / person
    return base / f"{name}.parquet", base / f"{name}_qa.json"


def report_path(person: str, folder: str) -> Path:
    return cfg.session_reports_dir() / f"{person}_{folder}.md"


def plot_path(person: str, folder: str, set_n: int) -> Path:
    return cfg.session_reports_dir() / f"{person}_{folder}_set{int(set_n):02d}.png"


def _read_sets_csv(folder: Path) -> list[dict]:
    path = folder / "sets.csv"
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    out = []
    for row in rows:
        if not row.get("set"):
            continue
        try:
            n = int(float(row["set"]))
        except (TypeError, ValueError):
            continue
        video = folder / "sets" / f"set{n:02d}.mp4"
        out.append({
            "set": n,
            "exercise": (row.get("exercise") or "").strip(),
            "reps": _as_int(row.get("reps")),
            "rpe": _as_int(row.get("rpe")),
            "start_ms": row.get("start_ms"),
            "end_ms": row.get("end_ms"),
            "video_ok": video.is_file() and video.stat().st_size > 0,
            "video": f"sets/set{n:02d}.mp4",
        })
    return out


def _as_int(value):
    if value is None or value == "":
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def disk_rows(person: str, folder: str) -> list[dict]:
    """Manifest-shaped rows from sets.csv, including sets whose video is missing."""
    session = cfg.OWN_DIR / person / folder
    rows = []
    for row in _read_sets_csv(session):
        rows.append({
            "person": person,
            "session_folder": folder,
            "set": row["set"],
            "video": row["video"],
            "exercise": row["exercise"] or "squats",
            "reps": row["reps"],
            "reps_typed": row["reps"],
            "rpe": row["rpe"],
            "video_ok": row["video_ok"],
        })
    return rows


def list_sessions(root: Path | None = None) -> list[tuple[str, str]]:
    root = Path(root) if root is not None else cfg.OWN_DIR
    found = []
    if not root.is_dir():
        return found
    for person_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        if person_dir.name not in USERS:
            continue
        for session_dir in sorted(p for p in person_dir.iterdir() if p.is_dir()):
            if (session_dir / "sets.csv").is_file():
                found.append((person_dir.name, session_dir.name))
    return found


def inbox_sessions(inbox: Path | None = None) -> list[tuple[str, str]]:
    inbox = Path(inbox) if inbox is not None else cfg.PHONE_INBOX
    found = []
    if not inbox.is_dir():
        return found
    for path in sorted(inbox.glob("awc_*_session.json")):
        match = JSON_NAME.match(path.name)
        if match:
            found.append((match.group(1), f"{match.group(2)}_{match.group(3)}"))
    return found


def find_phone_json(person: str, folder: str, inbox: Path | None = None) -> Path | None:
    inbox = Path(inbox) if inbox is not None else cfg.PHONE_INBOX
    if not inbox.is_dir() or "_" not in folder:
        return None
    date, sid = folder.split("_", 1)
    direct = inbox / f"awc_{person}_{date}_{sid}_session.json"
    if direct.is_file():
        return direct
    for path in inbox.glob("awc_*_session.json"):
        match = JSON_NAME.match(path.name)
        if match and match.group(1) == person and f"{match.group(2)}_{match.group(3)}" == folder:
            return path
    return None


def discover(session: str | None, new: bool) -> list[tuple[str, str]]:
    if session:
        return [parse_spec(session)]
    found = list_sessions()
    have = set(found)
    for item in inbox_sessions():
        if item not in have:
            found.append(item)
    if new:
        found = [item for item in found if not report_path(*item).is_file()]
    return found


def import_if_needed(person: str, folder: str) -> str:
    dest = cfg.OWN_DIR / person / folder
    spec = f"{person}/{folder}"
    if (dest / "sets.csv").is_file():
        print(f"import {spec}: skipped (already under own_recordings)", flush=True)
        return "skipped"
    js = find_phone_json(person, folder)
    if js is None:
        raise SystemExit(
            f"import {spec}: folder missing and no phone JSON "
            f"awc_{person}_{folder}_session.json in {cfg.PHONE_INBOX}"
        )
    importer = _load_script("import_phone_session.py")
    importer.import_session(js, out_root=cfg.OWN_DIR)
    print(f"import {spec}: imported {js.name}", flush=True)
    return "ran"


def extract_pose_rows(rows: list[dict], workers: int = 4, force: bool = False) -> list[dict]:
    """Run scripts/process_recording.py for the sessions that still need pose."""
    if not rows:
        return []
    script = cfg.ROOT / "scripts" / "process_recording.py"
    sessions = sorted({(r["person"], r["session_folder"]) for r in rows})
    for person, folder in sessions:
        cmd = [sys.executable, str(script), f"{person}/{folder}", "--workers", str(workers)]
        if force:
            cmd.append("--force")
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    return [
        {"key": f"{r['person']}/{r['session_folder']}/set{int(r['set']):02d}", "status": "ok"}
        for r in rows
    ]


def pose_step(rows: list[dict], workers: int = 4, force: bool = False) -> list[dict]:
    todo, skipped = [], []
    for row in rows:
        if not row.get("video_ok", True):
            skipped.append({
                "key": f"{row['person']}/{row['session_folder']}/set{int(row['set']):02d}",
                "status": "missing_video",
            })
            continue
        parquet, qa = pose_cache_paths(row["person"], row["session_folder"], row["set"])
        if parquet.is_file() and qa.is_file() and not force:
            skipped.append({
                "key": f"{row['person']}/{row['session_folder']}/set{int(row['set']):02d}",
                "status": "cached",
            })
        else:
            todo.append(row)
    ran = extract_pose_rows(todo, workers=workers, force=force) if todo else []
    return skipped + ran


def refresh_manifest_and_spark(use_spark: bool) -> dict:
    import awc.bigdata.history as history
    from awc.data.own_manifest import write_manifest

    cfg.OWN_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    write_manifest(path=cfg.OWN_MANIFEST, root=cfg.OWN_DIR)
    saved = (history.OWN_INTERIM, history.OWN_MANIFEST, history.OWN_REP_TABLE, history.INTERIM)
    history.OWN_INTERIM = cfg.OWN_INTERIM
    history.OWN_MANIFEST = cfg.OWN_MANIFEST
    history.OWN_REP_TABLE = cfg.OWN_REP_TABLE
    history.INTERIM = cfg.INTERIM
    try:
        summary = history.run_own(use_spark=use_spark)
    finally:
        history.OWN_INTERIM, history.OWN_MANIFEST, history.OWN_REP_TABLE, history.INTERIM = saved
    return summary


def rpe_variance_message(rpes: list) -> str | None:
    """Warning when an exercise in this session has no low and no high effort.

    The recording plan needs one set ≤ 7 and one set ≥ 9. All-10 sessions
    cannot teach Model 3 what effort looks like.
    """
    nums = [r for r in rpes if r is not None]
    if not nums:
        return None
    low = any(int(r) <= 7 for r in nums)
    high = any(int(r) >= 9 for r in nums)
    if low and high:
        return None
    if all(int(r) >= 9 for r in nums):
        which = "all sets RPE ≥ 9"
    elif all(int(r) <= 7 for r in nums):
        which = "all sets RPE ≤ 7"
    else:
        which = "RPE does not span ≤ 7 and ≥ 9"
    return (
        f"⚠ all sets RPE ≥ 9 / ≤ 7: Model 3 cannot learn effort from this session"
        f" ({which})"
    )


def _load_pose(person: str, folder: str, set_n: int) -> np.ndarray | None:
    parquet, _qa = pose_cache_paths(person, folder, set_n)
    if not parquet.is_file():
        return None
    df = pd.read_parquet(parquet)
    xs = np.column_stack([df[f"x{i}"].to_numpy(dtype=np.float64) for i in range(18)])
    ys = np.column_stack([df[f"y{i}"].to_numpy(dtype=np.float64) for i in range(18)])
    return np.stack([xs, ys], axis=-1)


def _pose_fractions(person: str, folder: str, set_n: int, pose: np.ndarray | None) -> tuple[float, float]:
    _parquet, qa_path = pose_cache_paths(person, folder, set_n)
    pct = None
    if qa_path.is_file():
        try:
            qa = json.loads(qa_path.read_text(encoding="utf-8"))
            if "pct_detected" in qa:
                pct = float(qa["pct_detected"])
        except (OSError, ValueError, TypeError):
            pct = None
    if pose is None or len(pose) == 0:
        return (0.0 if pct is None else pct), 0.0
    if pct is None:
        n_joints = np.isfinite(pose).all(axis=-1).sum(axis=-1)
        pct = float((n_joints >= 10).mean())
    body = np.isfinite(pose[:, list(BODY_JOINTS), :]).all(axis=(1, 2))
    return float(pct), float(body.mean())


def _video_vote(preds: np.ndarray):
    from collections import Counter

    from awc.config import MMFIT_CLASSES

    na = MMFIT_CLASSES.index("non_activity")
    active = [int(p) for p in preds if int(p) != na]
    if not active:
        return None
    return Counter(active).most_common(1)[0][0]


def _m1_label(pose: np.ndarray) -> str:
    from awc.config import MMFIT_CLASSES
    from awc.station.analyze import WINDOW, _load_m1, _windows

    model = _load_m1()
    if model is None:
        return "unavailable"
    if len(pose) < WINDOW:
        return "too_short"
    finite = np.isfinite(pose).all(axis=(1, 2))
    segment = pose[finite]
    if len(segment) < WINDOW:
        return "too_short"
    windows = _windows(segment)
    if len(windows) == 0:
        return "no_windows"
    import torch

    with torch.no_grad():
        logits = model(torch.from_numpy(windows))
        pred = logits.argmax(1).numpy()
    vote = _video_vote(pred)
    if vote is None:
        return "no_exercise_detected"
    return MMFIT_CLASSES[int(vote)]


def _last_vl(kin: list[dict]):
    if not kin:
        return None
    ok = [r for r in kin if not r.get("rep_flagged") and np.isfinite(r.get("vl_v2", np.nan))]
    pool = ok or [r for r in kin if np.isfinite(r.get("vl_v2", np.nan))]
    if not pool:
        return None
    return float(pool[-1]["vl_v2"])


def _score_one(row: dict, policy, selected, m3, voice) -> dict:
    from awc.coach.live import _decide_on_set, _risk_from_kinematics
    from awc.features.rep_kinematics import compute_set_kinematics
    from awc.features.reps import count_reps
    from awc.features.skeleton import normalize
    from awc.models.m2_gym import check_set

    person, folder, set_n = row["person"], row["session_folder"], int(row["set"])
    exercise = row.get("exercise") or "unknown"
    typed = row.get("reps_typed")
    if typed in (None, ""):
        typed = row.get("reps")
    typed = _as_int(typed)
    rpe = _as_int(row.get("rpe"))
    pose = _load_pose(person, folder, set_n)
    pose_pct, body_frac = _pose_fractions(person, folder, set_n, pose)
    counted = None
    vl_last = None
    m1 = "unavailable"
    m2 = "not covered"
    stop = "no"
    messages: list[str] = []
    series = {"rep": [], "vl_v2": [], "flagged": [], "risk": []}
    if pose is not None:
        try:
            m1 = _m1_label(pose)
        except Exception as exc:  # noqa: BLE001
            m1 = "unavailable"
            print(f"  M1 failed on set {set_n}: {exc}", flush=True)
        good = np.isfinite(pose).all(axis=(1, 2))
        segment = pose[good]
        if len(segment) >= 16 and exercise not in ("", "unknown"):
            pose_n = normalize(segment)
            try:
                counted, bounds = count_reps(pose_n, exercise=exercise)
            except Exception as exc:  # noqa: BLE001
                counted, bounds = None, []
                print(f"  rep count failed on set {set_n}: {exc}", flush=True)
            kin = []
            if bounds:
                try:
                    kin, _sig = compute_set_kinematics(pose_n, bounds, exercise)
                except Exception as exc:  # noqa: BLE001
                    kin = []
                    print(f"  velocity v2 failed on set {set_n}: {exc}", flush=True)
            vl_last = _last_vl(kin)
            for i, item in enumerate(kin):
                series["rep"].append(i)
                vl = item.get("vl_v2", np.nan)
                series["vl_v2"].append(float(vl) if np.isfinite(vl) else np.nan)
                series["flagged"].append(bool(item.get("rep_flagged")))
                try:
                    series["risk"].append(float(_risk_from_kinematics(kin, i, selected=selected)))
                except Exception:  # noqa: BLE001
                    series["risk"].append(float("nan"))
            try:
                form = check_set(
                    exercise, pose_n, person=person, set_key=f"{folder}/set{set_n:02d}",
                )
            except Exception as exc:  # noqa: BLE001
                form = None
                print(f"  Model 2 failed on set {set_n}: {exc}", flush=True)
            if form is None:
                m2 = "not covered"
            else:
                rel = form.get("relative")
                if rel:
                    m2 = f"{form['verdict']} (relative: {rel['verdict']})"
                else:
                    m2 = f"{form['verdict']} (no earlier set of this exercise)"
            if policy is not None and bounds:
                try:
                    msgs, _lat = _decide_on_set(
                        pose_n, exercise, m3, policy, voice, selected=selected,
                    )
                    messages = [f"rep {m['rep']}: {m['msg']}" for m in msgs if m.get("msg")]
                    if any("stop" in (m.get("msg") or "").lower() for m in msgs):
                        stop = "yes"
                except Exception as exc:  # noqa: BLE001
                    print(f"  coach replay failed on set {set_n}: {exc}", flush=True)
    return {
        "person": person,
        "session": folder,
        "date": session_date(folder),
        "set": set_n,
        "exercise": exercise,
        "rpe": rpe,
        "typed_reps": typed,
        "counted_reps": None if counted is None else int(counted),
        "m1_label": m1,
        "m2_verdict": m2,
        "last_rep_vl_v2": None if vl_last is None else round(vl_last, 3),
        "coach_stop": stop,
        "coach_messages": messages,
        "pose_pct": pose_pct,
        "body_frac": body_frac,
        "video_ok": bool(row.get("video_ok", True)),
        "hr_ok": bool(row.get("hr_ok", False)),
        "hr_warn": not bool(row.get("hr_ok", False)),
        "series": series,
    }


def score_session(person: str, folder: str) -> list[dict]:
    """Model 1 label, skeleton reps, Model 2 v2, velocity-v2 coach replay."""
    import awc.models.m2_gym as m2
    from awc.coach.live import _load_m3
    from awc.coach.policy import PolicyV2, load_m3v2_selected
    from awc.coach.voice import Voice
    from awc.data.own_manifest import load_manifest

    rows = [
        r for r in load_manifest(cfg.OWN_MANIFEST)
        if r["person"] == person and r["session_folder"] == folder
    ]
    rows.sort(key=lambda r: int(r["set"]))
    by_disk = {r["set"]: r for r in disk_rows(person, folder)}
    for row in rows:
        disk = by_disk.get(int(row["set"]), {})
        row["video_ok"] = disk.get("video_ok", True)
        row["hr_ok"] = bool(row.get("hr_ok"))
    if not rows:
        # Manifest dropped every set (no video). Still emit a row per sets.csv line.
        rows = disk_rows(person, folder)
        for row in rows:
            row["hr_ok"] = False

    selected = load_m3v2_selected()
    policy = None
    m3 = None
    if selected is not None:
        try:
            policy = PolicyV2(selected=selected)
        except (KeyError, TypeError, ValueError) as exc:
            print(f"coach policy unavailable: {exc}", flush=True)
        if selected.get("family") != "rule":
            pack = _load_m3()
            m3 = None if pack is None else pack[0]
    voice = Voice(enabled=False)
    old_live = m2.OWN_LIVE_DIR
    m2.OWN_LIVE_DIR = cfg.OWN_LIVE_DIR
    cfg.OWN_LIVE_DIR.mkdir(parents=True, exist_ok=True)
    scored = []
    try:
        for row in rows:
            try:
                scored.append(_score_one(row, policy, selected, m3, voice))
            except Exception as exc:  # noqa: BLE001
                print(f"  set {row.get('set')} failed: {exc}", flush=True)
                traceback.print_exc()
                scored.append({
                    "person": person,
                    "session": folder,
                    "date": session_date(folder),
                    "set": int(row["set"]),
                    "exercise": row.get("exercise") or "",
                    "rpe": _as_int(row.get("rpe")),
                    "typed_reps": _as_int(row.get("reps_typed") or row.get("reps")),
                    "counted_reps": None,
                    "m1_label": "unavailable",
                    "m2_verdict": "not covered",
                    "last_rep_vl_v2": None,
                    "coach_stop": "no",
                    "coach_messages": [],
                    "pose_pct": 0.0,
                    "body_frac": 0.0,
                    "video_ok": bool(row.get("video_ok", False)),
                    "hr_ok": bool(row.get("hr_ok", False)),
                    "hr_warn": True,
                    "series": {"rep": [], "vl_v2": [], "flagged": [], "risk": []},
                    "error": str(exc),
                })
    finally:
        m2.OWN_LIVE_DIR = old_live
        voice.close()
    return scored


def _rpe_ok_for_exercise(scored: list[dict], exercise: str) -> bool:
    rpes = [s["rpe"] for s in scored if s["exercise"] == exercise]
    return rpe_variance_message(rpes) is None and any(r is not None for r in rpes)


def apply_usability(scored: list[dict]) -> list[dict]:
    for row in scored:
        reasons = []
        if row["rpe"] is None:
            reasons.append("RPE missing")
        if row["typed_reps"] is None:
            reasons.append("typed reps missing")
        if not row.get("video_ok"):
            reasons.append("video missing")
        if float(row.get("pose_pct") or 0) < POSE_OK:
            reasons.append(f"pose {float(row.get('pose_pct') or 0):.0%} < 90%")
        if float(row.get("body_frac") or 0) < POSE_OK:
            reasons.append(f"whole body in frame {float(row.get('body_frac') or 0):.0%} < 90%")
        counted, typed = row.get("counted_reps"), row.get("typed_reps")
        if typed is not None and (counted is None or abs(int(counted) - int(typed)) > 1):
            reasons.append(f"reps counted {counted} vs typed {typed}")
        if row["rpe"] is not None and not _rpe_ok_for_exercise(scored, row["exercise"]):
            reasons.append("RPE does not span ≤7 and ≥9 in this session")
        row["usable_m3"] = "yes" if not reasons else "no"
        row["usable_m3_reason"] = "ok" if not reasons else "; ".join(reasons)
    return scored


def run_m3_eval() -> str:
    mod = _load_script("analysis/m3_own_eval.py")
    mod.OWN_REP_TABLE = cfg.OWN_REP_TABLE
    buf = io.StringIO()
    with redirect_stdout(buf):
        mod.main()
    text = buf.getvalue().strip()
    if not text:
        text = "Model 3 own eval produced no output."
    print(text, flush=True)
    return text


def _fmt(value) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "—"
    return str(value)


def plot_set(row: dict, path: Path, stop_thresh: float | None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = row.get("series") or {}
    reps = series.get("rep") or []
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True)
    ax = axes[0]
    if reps:
        vl = np.asarray(series.get("vl_v2") or [], dtype=float)
        flagged = np.asarray(series.get("flagged") or [False] * len(reps))
        ax.plot(reps, vl, color="#1f4e79", marker="o", label="vl_v2")
        if flagged.any():
            ax.scatter(
                np.asarray(reps)[flagged], vl[flagged],
                color="#c0392b", zorder=3, label="flagged",
            )
        ax.axhline(0.0, color="#999", lw=0.6)
        ax.legend(frameon=False, fontsize=8)
    ax.set_ylabel("velocity loss v2")
    ax.set_title(
        f"{row['exercise']} set {int(row['set'])}  ·  "
        f"RPE { _fmt(row['rpe']) }  ·  typed { _fmt(row['typed_reps']) } / "
        f"counted { _fmt(row['counted_reps']) }"
    )
    ax = axes[1]
    if reps:
        risk = np.asarray(series.get("risk") or [], dtype=float)
        ax.plot(reps, risk, color="#b9770e", marker="o", label="rule risk")
        if stop_thresh is not None:
            ax.axhline(stop_thresh, color="#c0392b", ls="--", lw=0.8, label=f"stop {stop_thresh:.2f}")
        ax.legend(frameon=False, fontsize=8)
    ax.set_xlabel("rep")
    ax.set_ylabel("risk")
    note = "coach: " + ("; ".join(row.get("coach_messages") or []) or "no message")
    note += f"  ·  stop {row.get('coach_stop')}"
    fig.text(0.01, 0.01, note[:240], fontsize=8, color="#333")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _baseline_line(person: str, exercise: str) -> str:
    from awc.data.own_manifest import load_manifest

    rows = []
    if cfg.OWN_MANIFEST.is_file():
        rows = load_manifest(cfg.OWN_MANIFEST)
    days, sessions = set(), set()
    for row in rows:
        if row["person"] == person and row["exercise"] == exercise:
            sessions.add(row["session_folder"])
            days.add(session_date(row["session_folder"]))
    # Days are the recording-plan unit (different calendar days).
    n = len(days)
    return (
        f"{exercise}: {len(sessions)} session(s), {n} day(s). "
        f"Model 3 personal baseline needs ≥ 3 sessions on different days: {n}/3"
    )


def build_checklist(scored: list[dict]) -> list[tuple[str, str]]:
    """(level, text) with level in pass / fail / warn / info."""
    lines: list[tuple[str, str]] = []
    by_ex: dict[str, list] = {}
    for row in scored:
        n = int(row["set"])
        label = f"set {n}"
        if row["rpe"] is None:
            lines.append(("fail", f"{label} RPE missing"))
        else:
            lines.append(("pass", f"{label} RPE {row['rpe']}"))
        if row["typed_reps"] is None:
            lines.append(("fail", f"{label} typed reps missing"))
        else:
            lines.append(("pass", f"{label} typed reps {row['typed_reps']}"))
        if row.get("video_ok"):
            lines.append(("pass", f"{label} video"))
        else:
            lines.append(("fail", f"{label} video missing"))
        if row.get("hr_ok"):
            lines.append(("pass", f"{label} HR"))
        else:
            lines.append(("warn", f"{label} HR missing (warn, not a fail)"))
        pct = float(row.get("pose_pct") or 0)
        if pct >= POSE_OK:
            lines.append(("pass", f"{label} pose on {pct:.0%} of frames (≥ 90%)"))
        else:
            lines.append(("fail", f"{label} pose on {pct:.0%} of frames (< 90%)"))
        body = float(row.get("body_frac") or 0)
        if body >= POSE_OK:
            lines.append(("pass", f"{label} whole body in frame ({body:.0%})"))
        else:
            lines.append(("fail", f"{label} whole body in frame {body:.0%} (< 90%)"))
        counted, typed = row.get("counted_reps"), row.get("typed_reps")
        if typed is None:
            lines.append(("fail", f"{label} no typed reps to compare"))
        elif counted is not None and abs(int(counted) - int(typed)) <= 1:
            lines.append(("pass", f"{label} reps counted {counted} vs typed {typed} (±1)"))
        else:
            lines.append(("fail", f"{label} reps counted {counted} vs typed {typed} (need ±1)"))
        by_ex.setdefault(row["exercise"], []).append(row["rpe"])
    for exercise, rpes in by_ex.items():
        msg = rpe_variance_message(rpes)
        if msg:
            lines.append(("warn", f"{msg} [{exercise}]"))
        else:
            lines.append(("pass", f"{exercise}: RPE spans a light set and a near-failure set"))
        lines.append(("info", _baseline_line(scored[0]["person"] if scored else "", exercise)))
    return lines


def _print_checklist(person: str, folder: str, scored: list[dict], lines: list[tuple[str, str]]) -> None:
    usable = bool(scored) and all(row["usable_m3"] == "yes" for row in scored)
    print("", flush=True)
    print(f"---- {person}/{folder} ----", flush=True)
    color = {"pass": "green", "fail": "red", "warn": "yellow", "info": "yellow"}
    tag = {"pass": "PASS", "fail": "FAIL", "warn": "WARN", "info": "    "}
    for level, text in lines:
        print(f"  {_c(tag[level], color[level])}  {text}", flush=True)
    if usable:
        print(_c("  READY  usable for Model 3", "green"), flush=True)
    else:
        print(_c("  NOT READY  not usable for Model 3", "red"), flush=True)


def write_session_report(person: str, folder: str, scored: list[dict], lines, m3_text: str, quick: bool) -> Path:
    path = report_path(person, folder)
    path.parent.mkdir(parents=True, exist_ok=True)
    stop_thresh = None
    try:
        from awc.coach.policy import load_m3v2_selected
        selected = load_m3v2_selected()
        if selected:
            stop_thresh = float((selected.get("thresholds") or {}).get("stop"))
    except (TypeError, ValueError):
        stop_thresh = None
    parts = [
        f"# {person} / {folder}",
        "",
        "Generated by `scripts/after_session.py`. Own recordings are test data: nothing here is used to train.",
        "",
        "## Sets",
        "",
    ]
    for row in scored:
        parts.append(
            f"### Set {int(row['set'])} · {row['exercise']}\n\n"
            f"- RPE: {_fmt(row['rpe'])}\n"
            f"- Typed reps: {_fmt(row['typed_reps'])} · counted: {_fmt(row['counted_reps'])}\n"
            f"- Model 1: {row['m1_label']}\n"
            f"- Model 2 v2: {row['m2_verdict']}\n"
            f"- Last-rep vl_v2: {_fmt(row['last_rep_vl_v2'])}\n"
            f"- Coach stop: {row['coach_stop']}\n"
            f"- Usable for Model 3: {row['usable_m3']} ({row['usable_m3_reason']})\n"
        )
        if row.get("coach_messages"):
            parts.append("- Coach: " + "; ".join(row["coach_messages"]))
        if quick:
            parts.append("- Plot skipped (`--quick`).")
        else:
            fig = plot_path(person, folder, row["set"])
            try:
                plot_set(row, fig, stop_thresh)
                parts.append(f"- Plot: [{fig.name}]({fig.name})")
            except Exception as exc:  # noqa: BLE001
                parts.append(f"- Plot failed: {exc}")
        parts.append("")
    parts.append("## Quality\n")
    for level, text in lines:
        parts.append(f"- {level.upper()}: {text}")
    parts.append("\n## Model 3 own evaluation\n")
    parts.append("```")
    parts.append(m3_text)
    parts.append("```")
    parts.append("")
    path.write_text("\n".join(parts), encoding="utf-8")
    print(f"report {path}", flush=True)
    return path


def upsert_log(scored: list[dict]) -> Path:
    path = cfg.own_session_log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = []
    if path.is_file():
        with path.open(newline="", encoding="utf-8") as handle:
            existing = list(csv.DictReader(handle))
    drop = {(row["person"], row["session"], str(int(row["set"]))) for row in scored}
    kept = [
        row for row in existing
        if (row.get("person"), row.get("session"), str(row.get("set"))) not in drop
    ]
    for row in scored:
        kept.append({
            "person": row["person"],
            "date": row["date"],
            "session": row["session"],
            "exercise": row["exercise"],
            "set": int(row["set"]),
            "rpe": "" if row["rpe"] is None else row["rpe"],
            "typed_reps": "" if row["typed_reps"] is None else row["typed_reps"],
            "counted_reps": "" if row["counted_reps"] is None else row["counted_reps"],
            "m1_label": row["m1_label"],
            "m2_verdict": row["m2_verdict"],
            "last_rep_vl_v2": "" if row["last_rep_vl_v2"] is None else row["last_rep_vl_v2"],
            "coach_stop": row["coach_stop"],
            "usable_m3": row["usable_m3"],
            "usable_m3_reason": row["usable_m3_reason"],
        })
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LOG_COLUMNS)
        writer.writeheader()
        writer.writerows(kept)
    print(f"log {path} ({len(scored)} set rows upserted, {len(kept)} total)", flush=True)
    return path


def _gap_rpe(rpes: list) -> str:
    msg = rpe_variance_message(rpes)
    if msg is None and any(r is not None for r in rpes):
        return "ok"
    if not any(r is not None for r in rpes):
        return "no RPE"
    return "need a set ≤7 and a set ≥9"


def _gap_baseline(n_days: int) -> str:
    if n_days >= 3:
        return f"ok ({n_days}/3 days)"
    return f"{n_days}/3 days"


def _gap_lopo(n_people: int) -> str:
    if n_people >= 2:
        return f"ok ({n_people} people)"
    return f"{n_people} person (need 2)"


def write_data_status() -> Path:
    """Person × exercise table and what is still missing for Model 3 and Model 1."""
    from awc.data.own_manifest import load_manifest

    path = cfg.own_data_status_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = load_manifest(cfg.OWN_MANIFEST) if cfg.OWN_MANIFEST.is_file() else []
    log_rows = []
    log_path = cfg.own_session_log_path()
    if log_path.is_file():
        with log_path.open(newline="", encoding="utf-8") as handle:
            log_rows = list(csv.DictReader(handle))
    groups: dict[tuple[str, str], dict] = {}
    for row in rows:
        key = (row["person"], row["exercise"])
        g = groups.setdefault(key, {
            "sessions": set(), "days": set(), "sets": 0, "rpes": [], "eval_sets": 0,
        })
        g["sessions"].add(row["session_folder"])
        g["sets"] += 1
        # Test sets (note "tt") are not a real effort range. The gap uses eval sets only.
        if row.get("use") == "eval":
            g["eval_sets"] += 1
            g["days"].add(session_date(row["session_folder"]))
            if row.get("rpe") is not None:
                g["rpes"].append(int(row["rpe"]))
    people_for: dict[str, set] = {}
    for (person, exercise) in groups:
        people_for.setdefault(exercise, set()).add(person)
    usable_for: dict[tuple[str, str], int] = {}
    for row in log_rows:
        if str(row.get("usable_m3", "")).lower() == "yes":
            key = (row.get("person", ""), row.get("exercise", ""))
            usable_for[key] = usable_for.get(key, 0) + 1
    lines = [
        "# Own data status",
        "",
        "Regenerated by `scripts/after_session.py`. "
        "A set is usable for Model 3 when it has RPE, typed reps, a video, "
        "pose on ≥ 90 % of frames, the whole body in frame, a skeleton rep count "
        "within ±1 of the typed reps, and that exercise in the session has both "
        "a set ≤ 7 and a set ≥ 9. Missing heart rate is a warning only. "
        "RPE range, days and column (a) use eval sets only (a note of `tt` is a test, not effort).",
        "",
        "| person | exercise | sessions | days | sets | RPE range | usable sets | (a) M3 RPE correlation | (b) personal baseline | (c) M1 leave-one-person-out |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    if not groups:
        lines.append("| — | — | 0 | 0 | 0 | — | 0 | no sessions yet | 0/3 days | 0 people |")
    for (person, exercise) in sorted(groups):
        g = groups[(person, exercise)]
        rpes = g["rpes"]
        if rpes:
            rpe_txt = f"{min(rpes)}–{max(rpes)}"
            gap_a = _gap_rpe(rpes)
        elif g["eval_sets"] == 0:
            rpe_txt = "—"
            gap_a = "no eval set"
        else:
            rpe_txt = "—"
            gap_a = "no RPE"
        n_days = len(g["days"])
        lines.append(
            f"| {person} | {exercise} | {len(g['sessions'])} | {n_days} | {g['sets']} | "
            f"{rpe_txt} | {usable_for.get((person, exercise), 0)} | "
            f"{gap_a} | {_gap_baseline(n_days)} | "
            f"{_gap_lopo(len(people_for.get(exercise, set())))} |"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"dashboard {path}", flush=True)
    return path


def _run_one(person: str, folder: str, tracker: RunTracker, args) -> dict:
    spec = f"{person}/{folder}"

    status = import_if_needed(person, folder)
    tracker.unit_done(f"{spec} import", status=status)

    rows = disk_rows(person, folder)
    pose_results = pose_step(rows, workers=args.workers, force=args.force)
    n_cached = sum(1 for r in pose_results if r.get("status") == "cached")
    n_ran = sum(1 for r in pose_results if r.get("status") == "ok")
    pose_status = "cached" if rows and n_cached == len([r for r in rows if r.get("video_ok", True)]) and n_ran == 0 else "ran"
    print(
        f"pose {spec}: {n_ran} ran, {n_cached} cached, "
        f"{sum(1 for r in pose_results if r.get('status') == 'missing_video')} missing video",
        flush=True,
    )
    tracker.unit_done(f"{spec} pose", status=pose_status, ran=n_ran, cached=n_cached)

    try:
        summary = refresh_manifest_and_spark(use_spark=not args.no_spark)
        n_reps = summary.get("rep_rows")
        print(f"manifest + rep table {spec}: {n_reps} rep rows", flush=True)
        tracker.unit_done(f"{spec} manifest_spark", status="ran", rep_rows=n_reps or 0)
    except Exception as exc:  # noqa: BLE001
        print(f"manifest + rep table failed: {exc}", flush=True)
        traceback.print_exc()
        tracker.unit_done(f"{spec} manifest_spark", status="failed")

    scored = apply_usability(score_session(person, folder))
    for row in scored:
        print(
            f"  set {row['set']} {row['exercise']}: M1 {row['m1_label']}  "
            f"reps {row['counted_reps']}/{row['typed_reps']}  M2 {row['m2_verdict']}  "
            f"vl_v2 {row['last_rep_vl_v2']}  stop {row['coach_stop']}",
            flush=True,
        )
    tracker.unit_done(f"{spec} models", status="ran", sets=len(scored))

    try:
        m3_text = run_m3_eval()
        tracker.unit_done(f"{spec} m3_eval", status="ran")
    except Exception as exc:  # noqa: BLE001
        m3_text = f"Model 3 own eval failed: {exc}"
        print(m3_text, flush=True)
        tracker.unit_done(f"{spec} m3_eval", status="failed")

    lines = build_checklist(scored)
    write_session_report(person, folder, scored, lines, m3_text, quick=args.quick)
    tracker.unit_done(f"{spec} report", status="ran")

    upsert_log(scored)
    tracker.unit_done(f"{spec} log", status="ran", sets=len(scored))
    return {"person": person, "folder": folder, "scored": scored, "lines": lines}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Process a gym session into model results")
    parser.add_argument("session", nargs="?", default=None, help="person/YYYY-MM-DD_id")
    parser.add_argument("--new", action="store_true", help="every session that has no report yet")
    parser.add_argument("--quick", action="store_true", help="skip per-set plots")
    parser.add_argument("--no-spark", action="store_true", help="pandas rep table, no Spark")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true", help="recompute pose even if cached")
    args = parser.parse_args(argv)
    if not args.session and not args.new:
        parser.error("pass person/YYYY-MM-DD_id or --new")

    sessions = discover(args.session, args.new)
    if not sessions:
        print("no new sessions", flush=True)
        write_data_status()
        return 0

    run_dir = new_run("after_session", {
        "sessions": [f"{p}/{f}" for p, f in sessions],
        "quick": bool(args.quick),
        "spark": not bool(args.no_spark),
    })
    summaries = []
    with RunTracker(run_dir, total_units=len(STEPS) * len(sessions), unit_name="step", tag="after-session") as tracker:
        tracker.set_phase("session")
        for person, folder in sessions:
            summaries.append(_run_one(person, folder, tracker, args))
        write_data_status()
        for item in summaries:
            _print_checklist(item["person"], item["folder"], item["scored"], item["lines"])
    n_sets = sum(len(item["scored"]) for item in summaries)
    n_usable = sum(1 for item in summaries for row in item["scored"] if row["usable_m3"] == "yes")
    save_metrics(run_dir, {"sessions": len(sessions), "sets": n_sets, "usable_m3_sets": n_usable})
    return 0


if __name__ == "__main__":
    sys.exit(main())
