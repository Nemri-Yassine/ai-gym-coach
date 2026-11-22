"""Print live status for the newest experiment run (or a chosen folder).

    python scripts/watch_run.py                 # newest experiments/* with status.json
    python scripts/watch_run.py <run_dir>       # a specific run
    python scripts/watch_run.py --once          # print once and exit
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from awc.training.tracking import _fmt_seconds, newest_run_dir

STALL_SECONDS = 180
BAR_WIDTH = 24


def _load_status(run_dir: Path):
    path = run_dir / "status.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _last_progress(run_dir: Path, n=5):
    path = run_dir / "progress.jsonl"
    if not path.is_file():
        return []
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return lines[-n:]


def _is_stalled(status):
    if status.get("state") != "running":
        return False
    stamp = status.get("last_update")
    if not stamp:
        return False
    try:
        updated = datetime.fromisoformat(stamp)
    except ValueError:
        return False
    return (datetime.now() - updated).total_seconds() > STALL_SECONDS


def _bar(pct):
    pct = 0.0 if pct is None else float(pct)
    filled = int(round(BAR_WIDTH * max(0.0, min(100.0, pct)) / 100.0))
    return "[" + ("#" * filled) + ("-" * (BAR_WIDTH - filled)) + f"] {pct:.0f}%"


def render_status(run_dir: Path) -> str:
    status = _load_status(run_dir)
    if status is None:
        return f"no status.json in {run_dir}"
    best = status.get("best_so_far")
    if best:
        best_line = f"best: {best.get('metric')}={best.get('value')} by {best.get('by')}"
    else:
        best_line = "best: —"
    lines = [
        f"run: {run_dir}",
        f"state: {status.get('state')}    phase: {status.get('phase')}",
        (
            f"{_bar(status.get('pct'))}  "
            f"{status.get('done')}/{status.get('total')}  "
            f"elapsed {_fmt_seconds(status.get('elapsed_s'))}  "
            f"eta {_fmt_seconds(status.get('eta_s'))}"
        ),
        best_line,
    ]
    if status.get("error"):
        lines.append(f"error: {status['error']}")
    if _is_stalled(status):
        lines.append("STALLED?")
    lines.append("--- last 5 ---")
    recent = _last_progress(run_dir, 5)
    if recent:
        lines.extend(recent)
    else:
        lines.append("(no progress yet)")
    return "\n".join(lines)


def resolve_run_dir(arg):
    if arg:
        return Path(arg)
    found = newest_run_dir()
    if found is None:
        return None
    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description="Watch a Model 3 (or any) experiment run.")
    parser.add_argument("run_dir", nargs="?", help="experiment folder (default: newest with status.json)")
    parser.add_argument("--once", action="store_true", help="print status once and exit")
    args = parser.parse_args(argv)
    while True:
        run_dir = resolve_run_dir(args.run_dir)
        if run_dir is None:
            print("no experiment folder with status.json", flush=True)
            return 1
        print(render_status(run_dir), flush=True)
        if args.once:
            return 0
        print(flush=True)
        time.sleep(5)


if __name__ == "__main__":
    sys.exit(main())
