"""Unit tests for velocity v2 (fixed signal + concentric MCV). Synthetic only."""
from __future__ import annotations

import numpy as np
import pytest

from awc.features.rep_kinematics import (
    L_ANKLE,
    L_HIP,
    L_KNEE,
    R_ANKLE,
    R_HIP,
    R_KNEE,
    compute_set_kinematics,
    fixed_signal,
    flag_reps,
    reference_mcv,
    velocity_loss_v2,
)

FPS = 30


def _empty_pose(T: int) -> np.ndarray:
    pose = np.zeros((T, 18, 2), dtype=np.float64)
    # neutral standing-ish
    for j in range(18):
        pose[:, j, 1] = 1.0
    pose[:, R_ANKLE, 1] = 0.0
    pose[:, L_ANKLE, 1] = 0.0
    pose[:, R_HIP, 1] = 1.0
    pose[:, L_HIP, 1] = 1.0
    return pose


def _squat_set(n_reps=8, fpr=40, still_pre=0, mcv_scale=None):
    """Synthetic squat: hip height sine per rep. mcv_scale[i] multiplies concentric speed."""
    T = still_pre + n_reps * fpr
    pose = _empty_pose(T)
    bounds = []
    if mcv_scale is None:
        mcv_scale = np.ones(n_reps)
    for r in range(n_reps):
        a = still_pre + r * fpr
        b = a + fpr - 1
        bounds.append((a, b))
        # Same ROM; slower concentric = more concentric frames (lower MCV).
        scale = float(max(mcv_scale[r], 0.2))
        n_conc = int(round((fpr // 2) / scale))
        n_conc = min(max(n_conc, 8), fpr - 6)
        n_ecc = fpr - n_conc
        down = np.linspace(1.0, 0.4, n_ecc, endpoint=False)
        up = np.linspace(0.4, 1.0, n_conc)
        sig = np.concatenate([down, up])
        pose[a : b + 1, R_HIP, 1] = sig
        pose[a : b + 1, L_HIP, 1] = sig
    if still_pre > 0:
        pose[:still_pre, R_HIP, 1] = 1.0
        pose[:still_pre, L_HIP, 1] = 1.0
        # first bound includes the still period
        a0, b0 = bounds[0]
        bounds[0] = (0, b0)
    return pose, bounds


def test_constant_sine_vl_near_zero_no_flags():
    pose, bounds = _squat_set(n_reps=8, fpr=48, still_pre=0)
    rows, _ = compute_set_kinematics(pose, bounds, "squats", fps=FPS)
    assert not any(r["rep_flagged"] for r in rows)
    vls = [r["vl_v2"] for r in rows if np.isfinite(r["vl_v2"])]
    assert len(vls) >= 5
    assert all(abs(v) < 0.15 for v in vls)


def test_linear_slowdown_vl_monotonic():
    scales = np.linspace(1.0, 0.45, 8)
    pose, bounds = _squat_set(n_reps=8, fpr=60, mcv_scale=scales)
    rows, _ = compute_set_kinematics(pose, bounds, "squats", fps=FPS)
    # unflagged vl should trend up (more loss)
    vls = [r["vl_v2"] for r in rows if not r["rep_flagged"] and np.isfinite(r["vl_v2"])]
    assert len(vls) >= 4
    # last half mean loss > first half mean loss
    mid = len(vls) // 2
    assert np.nanmean(vls[mid:]) > np.nanmean(vls[:mid]) - 1e-6
    assert vls[-1] > vls[1]


def test_still_before_rep0_flags():
    pose, bounds = _squat_set(n_reps=6, fpr=40, still_pre=int(2.2 * FPS))
    rows, _ = compute_set_kinematics(pose, bounds, "squats", fps=FPS)
    assert rows[0]["rep_flagged"] is True
    assert rows[0]["still_s"] > 1.0


def test_lunges_per_leg_vl_near_zero():
    """Alternating fast/slow legs: within-leg vl ≈ 0."""
    n_reps = 8
    fpr = 40
    T = n_reps * fpr
    pose = _empty_pose(T)
    bounds = []
    for r in range(n_reps):
        a = r * fpr
        b = a + fpr - 1
        bounds.append((a, b))
        t = np.linspace(0, 2 * np.pi, fpr)
        # hip dip
        hip = 1.0 - 0.3 * (1 - np.cos(t)) / 2
        pose[a : b + 1, R_HIP, 1] = hip
        pose[a : b + 1, L_HIP, 1] = hip
        # leading leg: even → R lower knee at bottom; odd → L
        mid = a + fpr // 2
        if r % 2 == 0:
            pose[mid, R_KNEE, 1] = 0.2
            pose[mid, L_KNEE, 1] = 0.5
        else:
            pose[mid, R_KNEE, 1] = 0.5
            pose[mid, L_KNEE, 1] = 0.2
        # same ROM/timing both legs → per-leg MCV constant
    rows, _ = compute_set_kinematics(pose, bounds, "lunges", fps=FPS)
    for leg in ("R", "L"):
        vls = [r["vl_v2"] for r in rows if r["leg"] == leg and not r["rep_flagged"] and np.isfinite(r["vl_v2"])]
        if len(vls) >= 2:
            assert all(abs(v) < 0.2 for v in vls)


def test_causal_features_independent_of_future():
    """vl_v2 at t must not depend on mcv of reps > t (reference is causal).

    Whole-set Savitzky–Golay can bleed ~0.25 s across a boundary, so we only
    require exact causality of the reference/vl math, and approx stability of
    early-rep MCV when the last rep is crushed.
    """
    mcvs = np.array([1.0, 1.0, 1.0, 0.9, 0.8, 0.7])
    flags = np.zeros(6, dtype=bool)
    vl_a, _ = velocity_loss_v2(mcvs, flags)
    mcvs_b = mcvs.copy()
    mcvs_b[-1] = 0.1
    vl_b, _ = velocity_loss_v2(mcvs_b, flags)
    assert np.allclose(vl_a[:-1], vl_b[:-1], equal_nan=True)

    pose, bounds = _squat_set(n_reps=6, fpr=48)
    rows_a, _ = compute_set_kinematics(pose, bounds, "squats", fps=FPS)
    a, b = bounds[-1]
    pose2 = pose.copy()
    pose2[a : b + 1, R_HIP, 1] = 0.5
    pose2[a : b + 1, L_HIP, 1] = 0.5
    rows_b, _ = compute_set_kinematics(pose2, bounds, "squats", fps=FPS)
    for i in range(len(bounds) - 2):
        assert rows_a[i]["mcv"] == pytest.approx(rows_b[i]["mcv"], rel=0.02, abs=1e-3)


def test_reference_skips_flagged():
    mcvs = np.array([0.1, 1.0, 1.0, 1.0, 0.5])
    flags = np.array([True, False, False, False, False])
    ref = reference_mcv(mcvs, flags)
    assert ref == pytest.approx(1.0)
    vl, _ = velocity_loss_v2(mcvs, flags)
    assert vl[4] == pytest.approx(0.5)


def test_fixed_signal_squat_shape():
    pose, _ = _squat_set(n_reps=2, fpr=30)
    sig = fixed_signal(pose, "squats")
    assert sig.shape == (60,)
    assert np.nanmax(sig) > np.nanmin(sig)
