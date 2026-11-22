"""Per-rep velocity v2: fixed geometric signal + concentric MCV (comparable across reps).

Unlike ``movement_signal`` (PCA refit per segment), the signal here is joint geometry
computed once on the whole set. Concentric mean velocity (MCV) is the fatigue feature.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter

from awc.config import VIDEO_FPS

# COCO-18 indices
NOSE, NECK = 0, 1
R_SHOULDER, R_ELBOW, R_WRIST = 2, 3, 4
L_SHOULDER, L_ELBOW, L_WRIST = 5, 6, 7
R_HIP, R_KNEE, R_ANKLE = 8, 9, 10
L_HIP, L_KNEE, L_ANKLE = 11, 12, 13

# True = concentric when signal increases; False = when it decreases.
CONCENTRIC_UP = {
    "squats": True,          # hip rises out of the hole
    "lunges": True,
    "pushups": True,         # shoulders rise (push)
    "bicep_curls": True,     # elbow angle opens? curl: wrist rises → angle often decreases at elbow
    "tricep_extensions": True,
    "dumbbell_shoulder_press": True,
    "dumbbell_rows": True,
    "lateral_shoulder_raises": True,
    "situps": True,
    "jumping_jacks": True,
}

# Elbow curl: we use wrist height relative to shoulder (rises on concentric).
# Elbow angle version: smaller angle at top — mark concentric as signal decrease.
CONCENTRIC_UP["bicep_curls"] = True  # wrist−shoulder height


def _angle(a, b, c):
    """Angle at b (degrees) for points a-b-c, shape (T,)."""
    ba = a - b
    bc = c - b
    nba = np.linalg.norm(ba, axis=-1).clip(1e-8)
    nbc = np.linalg.norm(bc, axis=-1).clip(1e-8)
    cos = np.sum(ba * bc, axis=-1) / (nba * nbc)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def fixed_signal(pose, exercise: str) -> np.ndarray:
    """One scalar signal per frame for the whole set (T,). Pose is normalised (y up)."""
    pose = np.asarray(pose, dtype=np.float64)
    ex = exercise
    if ex in ("squats",):
        ankles = (pose[:, R_ANKLE, 1] + pose[:, L_ANKLE, 1]) / 2
        hips = (pose[:, R_HIP, 1] + pose[:, L_HIP, 1]) / 2
        return hips - ankles
    if ex == "lunges":
        # primary signal: mean hip−ankle; leg id uses knees separately
        ankles = (pose[:, R_ANKLE, 1] + pose[:, L_ANKLE, 1]) / 2
        hips = (pose[:, R_HIP, 1] + pose[:, L_HIP, 1]) / 2
        return hips - ankles
    if ex == "pushups":
        shoulders = (pose[:, R_SHOULDER, 1] + pose[:, L_SHOULDER, 1]) / 2
        wrists = (pose[:, R_WRIST, 1] + pose[:, L_WRIST, 1]) / 2
        return shoulders - wrists
    if ex == "bicep_curls":
        # mean wrist height relative to same-side shoulder
        r = pose[:, R_WRIST, 1] - pose[:, R_SHOULDER, 1]
        l = pose[:, L_WRIST, 1] - pose[:, L_SHOULDER, 1]
        return (r + l) / 2
    if ex in ("tricep_extensions", "dumbbell_shoulder_press"):
        r = pose[:, R_WRIST, 1] - pose[:, R_SHOULDER, 1]
        l = pose[:, L_WRIST, 1] - pose[:, L_SHOULDER, 1]
        return (r + l) / 2
    if ex == "dumbbell_rows":
        # working arm ≈ lower mean wrist vs hip (use both, mean)
        r = pose[:, R_WRIST, 1] - pose[:, R_HIP, 1]
        l = pose[:, L_WRIST, 1] - pose[:, L_HIP, 1]
        return (r + l) / 2
    if ex == "lateral_shoulder_raises":
        r = pose[:, R_WRIST, 1] - pose[:, R_SHOULDER, 1]
        l = pose[:, L_WRIST, 1] - pose[:, L_SHOULDER, 1]
        return (r + l) / 2
    if ex == "situps":
        # trunk: shoulder–hip angle vs vertical proxy (nose unused)
        mid_sh = (pose[:, R_SHOULDER] + pose[:, L_SHOULDER]) / 2
        mid_hip = (pose[:, R_HIP] + pose[:, L_HIP]) / 2
        # angle of torso vector vs +y
        v = mid_sh - mid_hip
        return np.degrees(np.arctan2(v[:, 0], v[:, 1].clip(1e-8)))
    if ex == "jumping_jacks":
        return (pose[:, R_WRIST, 1] + pose[:, L_WRIST, 1]) / 2
    # fallback
    mid_hip = (pose[:, R_HIP, 1] + pose[:, L_HIP, 1]) / 2
    return mid_hip


def smooth_signal(sig, fps=VIDEO_FPS, window_s=0.25, order=2):
    sig = np.asarray(sig, dtype=np.float64)
    w = max(5, int(round(window_s * fps)))
    if w % 2 == 0:
        w += 1
    if len(sig) < w:
        return sig.copy()
    return savgol_filter(sig, window_length=w, polyorder=min(order, w - 1))


def velocity(sig, fps=VIDEO_FPS):
    """Finite difference velocity (units per second)."""
    sig = np.asarray(sig, dtype=np.float64)
    if len(sig) < 2:
        return np.zeros_like(sig)
    v = np.gradient(sig) * float(fps)
    return v


def _concentric_mask(sig, vel, concentric_up: bool):
    """Frames where the lifter is in the concentric phase."""
    if concentric_up:
        return vel > 0
    return vel < 0


def lunge_leading_leg(pose, start, end) -> str:
    """Leading leg at the bottom: more forward knee (else lower)."""
    seg = np.asarray(pose[start:end + 1], dtype=np.float64)
    hips = (seg[:, R_HIP, 1] + seg[:, L_HIP, 1]) / 2
    i = int(np.nanargmin(hips))
    r_fwd = abs(seg[i, R_KNEE, 0] - seg[i, R_HIP, 0])
    l_fwd = abs(seg[i, L_KNEE, 0] - seg[i, L_HIP, 0])
    if abs(r_fwd - l_fwd) > 1e-3:
        return "R" if r_fwd > l_fwd else "L"
    return "R" if seg[i, R_KNEE, 1] <= seg[i, L_KNEE, 1] else "L"


def _main_concentric_slice(s, concentric_up: bool):
    """Indices (lo, hi) of the main bottom→top (or top→bottom) lift inside a rep."""
    if len(s) < 3 or not np.isfinite(s).any():
        return None
    i_min = int(np.nanargmin(s))
    i_max = int(np.nanargmax(s))
    if concentric_up:
        if i_max <= i_min:
            if i_min >= len(s) - 2:
                return None
            i_max = i_min + int(np.nanargmax(s[i_min:]))
        lo, hi = i_min, i_max
    else:
        if i_min <= i_max:
            if i_max >= len(s) - 2:
                return None
            i_min = i_max + int(np.nanargmin(s[i_max:]))
        lo, hi = i_max, i_min
    if hi - lo < 2:
        return None
    return lo, hi


def rep_metrics_from_signal(sig, vel, start, end, concentric_up=True, fps=VIDEO_FPS):
    """MCV / PCV / phases / ROM for one rep window on a fixed signal.

    Prefer the main bottom→top slice: MCV = displacement / duration (VBT).
    Fall back to mean |v| on the concentric-sign mask when the slice is ambiguous.
    """
    if end <= start:
        return {k: np.nan for k in ("mcv", "pcv", "conc_s", "ecc_s", "rom_v2", "still_s")}
    s = sig[start:end + 1]
    v = vel[start:end + 1]
    rom = float(np.nanmax(s) - np.nanmin(s)) if len(s) else np.nan
    rom_rate = (rom * fps / max(len(s), 1)) if np.isfinite(rom) else 0.0
    still_thr = max(0.05 * rom_rate, 1e-4)
    still = np.abs(v) < still_thr
    still_s = float(still.sum() / fps)

    sl = _main_concentric_slice(s, concentric_up)
    conc_mask = _concentric_mask(s, v, concentric_up)
    # Prefer VBT definition when the main lift is a clear majority of ROM
    use_slice = False
    if sl is not None and np.isfinite(rom) and rom > 1e-8:
        lo, hi = sl
        disp = float(abs(s[hi] - s[lo]))
        if disp >= 0.7 * rom:
            use_slice = True
    if use_slice:
        lo, hi = sl
        disp = float(abs(s[hi] - s[lo]))
        conc_s = float((hi - lo) / fps)
        ecc_s = float(max(len(s) - (hi - lo), 0) / fps)
        mcv = float(disp / conc_s) if conc_s > 1e-6 else np.nan
        pcv = float(np.nanmax(np.abs(v[lo:hi + 1])))
    elif conc_mask.any():
        vc = v[conc_mask]
        mcv = float(np.nanmean(np.abs(vc)))
        pcv = float(np.nanmax(np.abs(vc)))
        conc_s = float(conc_mask.sum() / fps)
        ecc_s = float((~conc_mask).sum() / fps)
    else:
        mcv = pcv = conc_s = ecc_s = np.nan
    return {
        "mcv": mcv, "pcv": pcv, "conc_s": conc_s, "ecc_s": ecc_s,
        "rom_v2": rom, "still_s": still_s,
    }


def flag_reps(metrics_list):
    """Return boolean flags (bad first / partial). metrics_list: list of dicts in order."""
    n = len(metrics_list)
    flags = np.zeros(n, dtype=bool)
    if n == 0:
        return flags
    roms = np.array([m["rom_v2"] for m in metrics_list], dtype=np.float64)
    durs = np.array([
        (m["conc_s"] if np.isfinite(m["conc_s"]) else 0) + (m["ecc_s"] if np.isfinite(m["ecc_s"]) else 0)
        for m in metrics_list
    ], dtype=np.float64)
    med_rom = float(np.nanmedian(roms[1:4])) if n >= 4 else float(np.nanmedian(roms))
    med_dur = float(np.nanmedian(durs[1:4])) if n >= 4 else float(np.nanmedian(durs))
    set_med_rom = float(np.nanmedian(roms))
    for i, m in enumerate(metrics_list):
        bad = False
        if i == 0:
            if np.isfinite(med_rom) and np.isfinite(m["rom_v2"]) and m["rom_v2"] < 0.70 * med_rom:
                bad = True
            if np.isfinite(med_dur) and np.isfinite(durs[0]) and durs[0] > 1.50 * med_dur:
                bad = True
            if np.isfinite(m["still_s"]) and m["still_s"] > 1.0:
                bad = True
        if np.isfinite(set_med_rom) and np.isfinite(m["rom_v2"]):
            if m["rom_v2"] < 0.60 * set_med_rom:
                bad = True
            # junk overshoot (camera / end-of-set stretch) — same spirit as partial
            if m["rom_v2"] > 1.50 * set_med_rom:
                bad = True
        flags[i] = bad
    return flags


def reference_mcv(mcvs, flags):
    """Median MCV of first 3 unflagged reps from rep 1 on (rep 0 only if unflagged)."""
    mcvs = np.asarray(mcvs, dtype=np.float64)
    flags = np.asarray(flags, dtype=bool)
    chosen = []
    for i in range(len(mcvs)):
        if flags[i]:
            continue
        if i == 0 and len(chosen) == 0:
            # allow unflagged rep 0 only if we still need refs and later ones scarce
            continue
        if i >= 1:
            chosen.append(mcvs[i])
        if len(chosen) >= 3:
            break
    if len(chosen) < 3:
        # fallback: any unflagged including 0
        chosen = [mcvs[i] for i in range(len(mcvs)) if not flags[i] and np.isfinite(mcvs[i])]
        chosen = chosen[:3]
    if not chosen:
        return np.nan
    return float(np.nanmedian(chosen))


def velocity_loss_v2(mcvs, flags):
    ref = reference_mcv(mcvs, flags)
    mcvs = np.asarray(mcvs, dtype=np.float64)
    out = np.full(len(mcvs), np.nan, dtype=np.float64)
    if not np.isfinite(ref) or ref <= 0:
        return out, ref
    ok = np.isfinite(mcvs)
    out[ok] = 1.0 - mcvs[ok] / ref
    return out, ref


def vl_smooth_causal(vl, window=3):
    """Causal rolling median of vl over last `window` reps (incl. t)."""
    vl = np.asarray(vl, dtype=np.float64)
    out = np.full(len(vl), np.nan)
    for t in range(len(vl)):
        lo = max(0, t - window + 1)
        chunk = vl[lo:t + 1]
        chunk = chunk[np.isfinite(chunk)]
        if len(chunk):
            out[t] = float(np.median(chunk))
    return out


def compute_set_kinematics(pose, bounds, exercise, fps=VIDEO_FPS):
    """Compute v2 metrics for every rep in a set.

    Returns list of dicts with mcv, pcv, conc_s, ecc_s, rom_v2, still_s,
    rep_flagged, leg (lunges), vl_v2, vl_v2_smooth, mcv_pair (lunges).
    """
    pose = np.asarray(pose, dtype=np.float64)
    sig = smooth_signal(fixed_signal(pose, exercise), fps=fps)
    vel = velocity(sig, fps=fps)
    up = CONCENTRIC_UP.get(exercise, True)
    metrics = []
    legs = []
    for start, end in bounds:
        m = rep_metrics_from_signal(sig, vel, start, end, concentric_up=up, fps=fps)
        if exercise == "lunges":
            leg = lunge_leading_leg(pose, start, end)
            m["leg"] = leg
            legs.append(leg)
        else:
            m["leg"] = ""
        metrics.append(m)
    flags = flag_reps(metrics)
    mcvs = np.array([m["mcv"] for m in metrics], dtype=np.float64)

    if exercise == "lunges" and legs:
        # per-leg reference and vl
        vl = np.full(len(metrics), np.nan)
        for leg in ("R", "L"):
            idx = [i for i, lg in enumerate(legs) if lg == leg]
            if not idx:
                continue
            sub_mcv = mcvs[idx]
            sub_flags = flags[idx]
            sub_vl, _ = velocity_loss_v2(sub_mcv, sub_flags)
            for j, i in enumerate(idx):
                vl[i] = sub_vl[j]
        # pair mean of consecutive L+R
        mcv_pair = np.full(len(metrics), np.nan)
        for i in range(0, len(metrics) - 1, 1):
            if i + 1 < len(metrics):
                mcv_pair[i] = np.nanmean([mcvs[i], mcvs[i + 1]])
    else:
        vl, _ = velocity_loss_v2(mcvs, flags)
        mcv_pair = np.full(len(metrics), np.nan)

    vl_s = vl_smooth_causal(vl, window=3)
    out = []
    for i, m in enumerate(metrics):
        row = dict(m)
        row["rep_flagged"] = bool(flags[i])
        row["vl_v2"] = float(vl[i]) if np.isfinite(vl[i]) else np.nan
        row["vl_v2_smooth"] = float(vl_s[i]) if np.isfinite(vl_s[i]) else np.nan
        row["mcv_pair"] = float(mcv_pair[i]) if np.isfinite(mcv_pair[i]) else np.nan
        out.append(row)
    return out, sig
