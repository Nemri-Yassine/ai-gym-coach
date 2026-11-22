"""Reproducible experiment folders: config.json, metrics.json, figures, live progress."""
import json
import os
import random
import subprocess
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from awc.config import ROOT, experiments_dir

# Higher-is-better keys, first match wins when several are logged together.
_BEST_METRIC_KEYS = (
    "val_macro_ew_auc",
    "val_ew_auc",
    "val_auc",
    "macro_ew_auc",
)


def seed_everything(seed=42):
    """Fix python, numpy and torch RNGs."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def git_commit():
    """Current HEAD hash, or None when the repo has no commit yet."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return None
    return out.strip() or None


def new_run(name, config) -> Path:
    """Create experiments/<YYYYMMDD>_<name>/ and write config.json (includes git_commit).

    Honours AWC_EXPERIMENTS_DIR so pytest quick-trains never touch the real tree.
    """
    run_dir = experiments_dir() / f"{datetime.now():%Y%m%d}_{name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = dict(config)
    payload["git_commit"] = git_commit()
    (run_dir / "config.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return run_dir


def save_metrics(run_dir, metrics: dict):
    """Write metrics.json into an existing run folder."""
    path = Path(run_dir) / "metrics.json"
    path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return path


def _now_iso():
    return datetime.now().isoformat(timespec="seconds")


def _jsonable(value):
    if isinstance(value, (str, bool)) or value is None:
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _fmt_seconds(seconds):
    if seconds is None:
        return "?"
    seconds = max(0, int(round(float(seconds))))
    minutes, secs = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{secs:02d}"
    return f"{secs}s"


def _fmt_metric(value):
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _pick_best_metric(fields):
    """Return (name, value) for the first known AUC key, else any *auc* float."""
    for key in _BEST_METRIC_KEYS:
        if key in fields and isinstance(fields[key], (int, float)) and not isinstance(fields[key], bool):
            return key, float(fields[key])
    for key, value in fields.items():
        if "auc" in str(key).lower() and isinstance(value, (int, float)) and not isinstance(value, bool):
            return str(key), float(value)
    return None


class RunTracker:
    """Live progress for one experiment folder.

    Workers must not share one tracker. Return results from joblib workers and
    call ``unit_done`` in the parent so ``status.json`` and ``progress.jsonl``
    are written from a single process.

    Use as a context manager to record a failed run when the main raises::

        with RunTracker(run_dir, total_units=4) as tracker:
            ...
    """

    def __init__(self, run_dir, total_units: int, unit_name="job", tag="m3v2"):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.total_units = int(total_units)
        self.unit_name = unit_name
        self.tag = tag
        self.done = 0
        self.phase = "init"
        self.best_so_far = None
        self._t0 = time.perf_counter()
        self._state = "running"
        self._finished = False
        self._error = None
        self._write_status()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._finished:
            return False
        if exc_type is not None:
            self.finish(ok=False, error="".join(traceback.format_exception(exc_type, exc, tb)))
        else:
            self.finish(ok=True)
        return False

    def _elapsed(self):
        return time.perf_counter() - self._t0

    def _timing(self):
        elapsed = self._elapsed()
        elapsed_s = round(elapsed, 1)
        if self.done <= 0:
            eta_s = None
        else:
            remaining = self.total_units - self.done
            eta_s = round(elapsed * remaining / self.done, 1)
        pct = (100.0 * self.done / self.total_units) if self.total_units else 0.0
        return elapsed_s, eta_s, pct

    def _consider_best(self, by, fields):
        picked = _pick_best_metric(fields)
        if picked is None:
            return
        metric, value = picked
        current = self.best_so_far
        if current is None:
            self.best_so_far = {"metric": metric, "value": value, "by": str(by)}
            return
        new_rank = _BEST_METRIC_KEYS.index(metric) if metric in _BEST_METRIC_KEYS else len(_BEST_METRIC_KEYS)
        old_rank = (
            _BEST_METRIC_KEYS.index(current["metric"])
            if current["metric"] in _BEST_METRIC_KEYS
            else len(_BEST_METRIC_KEYS)
        )
        if new_rank < old_rank or (metric == current["metric"] and value > current["value"]):
            self.best_so_far = {"metric": metric, "value": value, "by": str(by)}

    def _write_status(self):
        elapsed_s, eta_s, pct = self._timing()
        payload = {
            "state": self._state,
            "phase": self.phase,
            "done": self.done,
            "total": self.total_units,
            "pct": pct,
            "elapsed_s": elapsed_s,
            "eta_s": eta_s,
            "best_so_far": self.best_so_far,
            "last_update": _now_iso(),
            "pid": os.getpid(),
            "unit_name": self.unit_name,
        }
        if self._error is not None:
            payload["error"] = self._error
        text = json.dumps(payload, indent=2)
        tmp = self.run_dir / "status.json.tmp"
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(self.run_dir / "status.json")

    def log(self, **fields):
        """Append one JSON line to progress.jsonl (timestamp and elapsed_s added)."""
        elapsed_s, _, _ = self._timing()
        record = {"t": _now_iso(), "elapsed_s": elapsed_s, "phase": self.phase}
        clean = {key: _jsonable(value) for key, value in fields.items()}
        record.update(clean)
        path = self.run_dir / "progress.jsonl"
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
            handle.flush()
        by = clean.get("variant") or clean.get("unit") or self.unit_name
        extra = []
        if "seed" in clean:
            extra.append(f"seed {clean['seed']}")
        if "fold" in clean:
            extra.append(f"fold {clean['fold']}")
        if extra:
            by = f"{by} {' '.join(extra)}"
        self._consider_best(by, clean)
        if not self._finished:
            self._write_status()
        return record

    def set_phase(self, phase: str):
        """Name the current stage (build_dataset, train, calibrate, evaluate)."""
        self.phase = str(phase)
        if not self._finished:
            self._write_status()

    def unit_done(self, name, **metrics):
        """Count one finished unit, refresh status.json, print one line."""
        self.done += 1
        self._consider_best(name, {key: _jsonable(value) for key, value in metrics.items()})
        self.log(unit=name, **metrics)
        elapsed_s, eta_s, pct = self._timing()
        bits = " ".join(f"{key}={_fmt_metric(value)}" for key, value in metrics.items())
        gap = " " if bits else ""
        print(
            f"[{self.tag}] {self.done}/{self.total_units} ({pct:.0f}%) {name}{gap}{bits}"
            f" | elapsed {_fmt_seconds(elapsed_s)} eta {_fmt_seconds(eta_s)}",
            flush=True,
        )

    def finish(self, ok=True, error=None):
        """Mark the run done or failed. ``error`` is stored in status.json."""
        self._finished = True
        self._state = "done" if ok else "failed"
        self._error = None if error is None else str(error)
        self._write_status()


def newest_run_dir(root=None):
    """Newest directory under the experiments root that contains status.json."""
    base = Path(root) if root is not None else experiments_dir()
    if not base.is_dir():
        return None
    found = []
    for path in base.iterdir():
        status = path / "status.json"
        if path.is_dir() and status.is_file():
            found.append((status.stat().st_mtime, path))
    if not found:
        return None
    found.sort(key=lambda item: item[0])
    return found[-1][1]
