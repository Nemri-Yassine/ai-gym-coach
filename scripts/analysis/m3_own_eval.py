"""Own-data Model 3 evaluation (runs once enough sessions exist).

    python scripts/analysis/m3_own_eval.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from awc.config import OWN_REP_TABLE, REPORTS


def _keep_eval(series: pd.Series) -> pd.Series:
    """True for eval rows. The rep table stores use as 'eval'; older tests used a bool."""
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return series.astype(str).str.strip().str.lower().isin(("eval", "true", "1", "yes"))


def main():
    if not OWN_REP_TABLE.is_file():
        print("missing data/interim/own_rep_table.parquet", flush=True)
        return 0
    df = pd.read_parquet(OWN_REP_TABLE)
    if "use" in df.columns:
        df = df[_keep_eval(df["use"])]
    if "segmentation_failed" in df.columns:
        failed = df["segmentation_failed"]
        if not pd.api.types.is_bool_dtype(failed):
            failed = failed.astype(str).str.strip().str.lower().isin(("true", "1", "yes"))
        df = df[~failed.fillna(False)]
    if df.empty:
        print("no usable own reps", flush=True)
        return 0

    # session / person days
    if "person" not in df.columns and "user" in df.columns:
        df = df.rename(columns={"user": "person"})
    people = sorted(df["person"].astype(str).unique()) if "person" in df.columns else []
    # approximate session day from session id / session_date
    day_col = "session_date" if "session_date" in df.columns else "session"
    missing = []
    for person in people:
        days = df.loc[df["person"].astype(str) == person, day_col].astype(str).nunique()
        if days < 2:
            missing.append(f"need ≥2 sessions for {person}, found {days} day(s) with fatigue sets")
    if missing:
        for line in missing:
            print(line, flush=True)
        print(
            "All own sets so far are RPE≈10 with 1–2 sets/exercise, so no RPE correlation "
            "and no cross-session baseline can be measured yet.",
            flush=True,
        )
        return 0

    print("enough sessions — cross-session baseline / RPE correlation not fully wired yet", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
