"""Live run tracker: progress.jsonl, status.json, watcher."""
import json
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

from awc.config import ROOT


def test_run_tracker_progress_status_and_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("AWC_EXPERIMENTS_DIR", str(tmp_path))
    from awc.training.tracking import RunTracker, new_run

    run_dir = new_run("tracker_unit", {"purpose": "test"})
    tracker = RunTracker(run_dir, total_units=4, unit_name="job", tag="m3v2")
    tracker.set_phase("train")
    tracker.log(phase_note="epoch", epoch=1, train_loss=0.5)
    tracker.unit_done("job-a", val_auc=0.60)
    tracker.unit_done("job-b", val_auc=0.71)

    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "running"
    assert status["phase"] == "train"
    assert status["done"] == 2
    assert status["total"] == 4
    assert status["pct"] == 50.0
    assert status["eta_s"] == status["elapsed_s"]
    assert status["best_so_far"]["metric"] == "val_auc"
    assert status["best_so_far"]["value"] == 0.71
    assert status["best_so_far"]["by"] == "job-b"
    assert "pid" in status and "last_update" in status

    lines = (run_dir / "progress.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3
    first = json.loads(lines[0])
    assert "t" in first and "elapsed_s" in first
    assert first["phase"] == "train"
    assert first["epoch"] == 1

    tracker.finish(ok=False, error="boom")
    failed = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    assert failed["state"] == "failed"
    assert "boom" in failed["error"]
    assert failed["done"] == 2


def test_watch_run_once_and_stalled(tmp_path, monkeypatch):
    monkeypatch.setenv("AWC_EXPERIMENTS_DIR", str(tmp_path))
    from awc.training.tracking import RunTracker, new_run

    run_dir = new_run("watch_unit", {"purpose": "watch"})
    tracker = RunTracker(run_dir, total_units=4, unit_name="job")
    tracker.set_phase("train")
    tracker.unit_done("only", val_auc=0.5)

    import os

    env = os.environ.copy()
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "watch_run.py"), "--once"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "state: running" in proc.stdout
    assert "phase: train" in proc.stdout
    assert "1/4" in proc.stdout
    assert "val_auc=0.5" in proc.stdout

    status_path = run_dir / "status.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    status["last_update"] = (datetime.now() - timedelta(minutes=5)).isoformat(timespec="seconds")
    status_path.write_text(json.dumps(status), encoding="utf-8")
    # Touch an older sibling so "newest" stays this folder: rewrite mtime after the edit.
    status_path.touch()

    stalled = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "watch_run.py"), str(run_dir), "--once"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert stalled.returncode == 0, stalled.stderr
    assert "STALLED?" in stalled.stdout
    assert "state: running" in stalled.stdout
