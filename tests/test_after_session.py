"""One-command session pipeline on a synthetic recording (no real dataset)."""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import awc.config as cfg


def _load():
    root = Path(__file__).resolve().parents[1]
    name = "after_session"
    path = root / "scripts" / "after_session.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_rpe_warning_when_all_ten():
    mod = _load()
    text = mod.rpe_variance_message([10, 10])
    assert text is not None
    assert "all sets RPE ≥ 9 / ≤ 7" in text
    assert "Model 3 cannot learn effort from this session" in text
    assert mod.rpe_variance_message([6, 10]) is None
    assert mod.rpe_variance_message([7, 9]) is None
    low = mod.rpe_variance_message([5, 6])
    assert low is not None and "≤ 7" in low


def _squat_pose(n: int = 240, cycles: int = 8) -> np.ndarray:
    """Standing skeleton with the ankles bobbing, so the leg counter has a signal."""
    pose = np.zeros((n, 18, 2), dtype=np.float32)
    pose[:, 0, 1] = 1.7
    pose[:, 1, 1] = 1.45
    pose[:, 2] = (0.25, 1.25)
    pose[:, 5] = (-0.25, 1.25)
    pose[:, 3] = (0.35, 1.0)
    pose[:, 6] = (-0.35, 1.0)
    pose[:, 4] = (0.4, 0.85)
    pose[:, 7] = (-0.4, 0.85)
    pose[:, 8] = (0.12, 0.85)
    pose[:, 11] = (-0.12, 0.85)
    pose[:, 9] = (0.14, 0.45)
    pose[:, 12] = (-0.14, 0.45)
    t = np.arange(n)
    ankle = 0.05 + 0.35 * np.sin(2 * np.pi * cycles * t / n)
    pose[:, 10, 0] = 0.14
    pose[:, 13, 0] = -0.14
    pose[:, 10, 1] = ankle
    pose[:, 13, 1] = ankle
    pose[:, 14] = (0.04, 1.62)
    pose[:, 15] = (-0.04, 1.62)
    pose[:, 16] = (0.08, 1.58)
    pose[:, 17] = (-0.08, 1.58)
    return pose


def _write_session(root: Path) -> Path:
    session = root / "yassine" / "2099-01-01_s01"
    (session / "sets").mkdir(parents=True)
    for name in ("set01.mp4", "set02.mp4"):
        (session / "sets" / name).write_bytes(b"\x00" * 64)
    with (session / "sets.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["set", "exercise", "start_ms", "end_ms", "reps", "rpe", "form_label"])
        writer.writerow([1, "squats", 1000, 9000, 8, 10, "correct"])
        writer.writerow([2, "squats", 20000, 28000, 8, 10, "correct"])
    with (session / "hr.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["pc_ts_ms", "bpm"])
        writer.writerow([2000, 100])
        writer.writerow([5000, 120])
        writer.writerow([22000, 110])
        writer.writerow([26000, 140])
    for n, start in ((1, 1000), (2, 20000)):
        with (session / f"frames_set{n:02d}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["frame", "pc_ts_ms"])
            for i in range(12):
                writer.writerow([i, start + i * 33])
    return session


def test_after_session_report_log_and_cached_rerun(tmp_path, monkeypatch, capsys):
    mod = _load()
    real_manifest = cfg.OWN_MANIFEST
    real_table = cfg.OWN_REP_TABLE
    manifest_mtime = real_manifest.stat().st_mtime if real_manifest.is_file() else None
    table_mtime = real_table.stat().st_mtime if real_table.is_file() else None

    own = tmp_path / "own"
    _write_session(own)
    interim = tmp_path / "interim"
    monkeypatch.setattr(cfg, "OWN_DIR", own)
    monkeypatch.setattr(cfg, "OWN_MANIFEST", tmp_path / "own_manifest.csv")
    monkeypatch.setattr(cfg, "OWN_INTERIM", interim / "own")
    monkeypatch.setattr(cfg, "OWN_REP_TABLE", interim / "own_rep_table.parquet")
    monkeypatch.setattr(cfg, "INTERIM", interim)
    monkeypatch.setattr(cfg, "OWN_LIVE_DIR", interim / "own_live")
    monkeypatch.setattr(cfg, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(cfg, "PHONE_INBOX", tmp_path / "inbox")
    monkeypatch.setenv("AWC_EXPERIMENTS_DIR", str(tmp_path / "experiments"))

    calls = {"n": 0}

    def fake_pose(rows, workers=4, force=False):
        calls["n"] += 1
        pose = _squat_pose()
        for row in rows:
            parquet, qa = mod.pose_cache_paths(row["person"], row["session_folder"], row["set"])
            parquet.parent.mkdir(parents=True, exist_ok=True)
            data = {f"x{i}": pose[:, i, 0] for i in range(18)}
            data.update({f"y{i}": pose[:, i, 1] for i in range(18)})
            pd.DataFrame(data).to_parquet(parquet, index=False)
            qa.write_text(json.dumps({"pct_detected": 1.0}), encoding="utf-8")
        return [{"status": "ok"} for _ in rows]

    monkeypatch.setattr(mod, "extract_pose_rows", fake_pose)

    assert mod.main(["yassine/2099-01-01_s01", "--quick", "--no-spark", "--workers", "1"]) == 0
    first = capsys.readouterr().out
    assert "Model 3 cannot learn effort from this session" in first
    assert calls["n"] == 1

    report = tmp_path / "reports" / "sessions" / "yassine_2099-01-01_s01.md"
    assert report.is_file()
    assert "Model 3 cannot learn effort from this session" in report.read_text(encoding="utf-8")
    log = interim / "own_session_log.csv"
    logged = pd.read_csv(log)
    assert len(logged) == 2
    assert set(logged["rpe"]) == {10}
    assert (logged["usable_m3"] == "no").all()
    status = (tmp_path / "reports" / "own_data_status.md").read_text(encoding="utf-8")
    assert "squats" in status
    assert "need a set ≤7 and a set ≥9" in status
    assert "1/3 days" in status

    assert mod.main(["yassine/2099-01-01_s01", "--quick", "--no-spark", "--workers", "1"]) == 0
    second = capsys.readouterr().out
    assert "skipped" in second
    assert "cached" in second
    assert calls["n"] == 1
    assert len(pd.read_csv(log)) == 2

    assert (real_manifest.stat().st_mtime if real_manifest.is_file() else None) == manifest_mtime
    assert (real_table.stat().st_mtime if real_table.is_file() else None) == table_mtime
