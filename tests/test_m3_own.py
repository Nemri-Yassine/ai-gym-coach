"""Own-data Model 3 helper exits cleanly when data is insufficient."""
import pandas as pd


def test_m3_own_eval_missing_sessions(tmp_path, monkeypatch, capsys):
    path = tmp_path / "own_rep_table.parquet"
    df = pd.DataFrame({
        "person": ["yassine"] * 4,
        "session": ["s1"] * 4,
        "session_date": ["2026-11-09"] * 4,
        "exercise": ["squats"] * 4,
        "set_id": [0, 0, 1, 1],
        "rep_idx": [0, 1, 0, 1],
        "mean_speed": [1.0, 0.9, 1.0, 0.8],
        "use": [True] * 4,
        "segmentation_failed": [False] * 4,
    })
    df.to_parquet(path, index=False)
    import scripts.analysis.m3_own_eval as mod
    monkeypatch.setattr(mod, "OWN_REP_TABLE", path)
    rc = mod.main()
    assert rc == 0
    out = capsys.readouterr().out
    assert "need ≥2 sessions for yassine" in out


def test_m3_own_eval_string_use_column(tmp_path, monkeypatch, capsys):
    """The Spark rep table stores use as the string 'eval', not a bool."""
    path = tmp_path / "own_rep_table.parquet"
    df = pd.DataFrame({
        "person": ["yassine"] * 2,
        "session": ["yassine/2026-11-10_SQUAT"] * 2,
        "session_date": ["2026-11-10"] * 2,
        "exercise": ["squats"] * 2,
        "use": ["eval", "eval"],
        "segmentation_failed": [False, False],
    })
    df.to_parquet(path, index=False)
    import scripts.analysis.m3_own_eval as mod
    monkeypatch.setattr(mod, "OWN_REP_TABLE", path)
    assert mod.main() == 0
    out = capsys.readouterr().out
    assert "need ≥2 sessions for yassine" in out
    assert "no usable own reps" not in out
