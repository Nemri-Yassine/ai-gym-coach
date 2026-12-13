"""Training-only pose augmentation that makes MM-Fit windows look like a phone camera.

MM-Fit pose is filmed from one fixed front position; our phone and public clips are filmed
from the side, at 45 degrees, mirrored, closer or farther, at other tempos. Every function
works on a batch of normalized windows (B, T, 36) with the interleaved layout x0, y0, x1, y1 ...
(that is `normalize(window).reshape(T, 36)`), and returns the same shape. Nothing here is used
at inference.
"""
from __future__ import annotations

import torch

from awc.features.skeleton import _LR_SWAP

# Probability of applying each transform to one sample.
P_MIRROR = 0.5
P_YAW = 0.7
P_TILT = 0.5
P_SPEED = 0.5
P_JITTER = 0.5
P_CLEAN = 0.2          # share of samples left untouched, so the clean distribution stays seen

YAW_MIN_COS = 0.35     # x squeezed down to 35 %: the camera turns up to ~70 degrees to the side
TILT_DEG = 12.0        # camera roll
SCALE = 0.15           # independent x / y scale (camera height, lens)
NOISE_STD = 0.02       # every joint, in torso units (MediaPipe frame-to-frame jitter)
JITTER_STD = 0.10      # a few joints get a bigger error (missed limb, occlusion)
JITTER_SHARE = 0.10
SPEED = (0.8, 1.25)    # tempo factor


def _mask(b: int, p: float, gen) -> torch.Tensor:
    return torch.rand(b, generator=gen) < p


def mirror(x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Swap left/right joints and negate x for the samples in mask m."""
    if not m.any():
        return x
    j = x.view(x.shape[0], x.shape[1], 18, 2)
    flipped = j[:, :, _LR_SWAP, :].clone()
    flipped[..., 0] = -flipped[..., 0]
    out = j.clone()
    out[m] = flipped[m]
    return out.view_as(x)


def time_warp(x: torch.Tensor, factor: torch.Tensor) -> torch.Tensor:
    """Resample every window around its centre at `factor` (>1 = faster movement)."""
    b, t, c = x.shape
    centre = (t - 1) / 2.0
    pos = centre + (torch.arange(t, dtype=x.dtype)[None, :] - centre) * factor[:, None]
    pos = pos.clamp(0, t - 1)
    lo = pos.floor().long()
    hi = (lo + 1).clamp(max=t - 1)
    w = (pos - lo.to(x.dtype))[..., None]
    idx_lo = lo[..., None].expand(b, t, c)
    idx_hi = hi[..., None].expand(b, t, c)
    return torch.gather(x, 1, idx_lo) * (1 - w) + torch.gather(x, 1, idx_hi) * w


def augment_pose(x: torch.Tensor, gen: torch.Generator | None = None) -> torch.Tensor:
    """Random camera-like transform of a batch (B, T, 36). Seeded through `gen`."""
    b, t, _ = x.shape
    clean = _mask(b, P_CLEAN, gen)
    j = x.reshape(b, t, 18, 2).clone()

    # Camera turned to the side: depth is lost, so the x axis shrinks (cos of the yaw angle).
    sx = torch.ones(b)
    yaw = _mask(b, P_YAW, gen)
    sx[yaw] = YAW_MIN_COS + (1 - YAW_MIN_COS) * torch.rand(int(yaw.sum()), generator=gen)
    sx = sx * (1 + SCALE * (2 * torch.rand(b, generator=gen) - 1))
    sy = 1 + SCALE * (2 * torch.rand(b, generator=gen) - 1)
    j[..., 0] *= sx[:, None, None]
    j[..., 1] *= sy[:, None, None]

    # Camera roll.
    tilt = _mask(b, P_TILT, gen)
    ang = torch.zeros(b)
    ang[tilt] = torch.deg2rad(torch.tensor(TILT_DEG)) * (2 * torch.rand(int(tilt.sum()), generator=gen) - 1)
    c, s = torch.cos(ang)[:, None, None], torch.sin(ang)[:, None, None]
    xr = j[..., 0] * c - j[..., 1] * s
    yr = j[..., 0] * s + j[..., 1] * c
    j = torch.stack([xr, yr], dim=-1)

    # Pose-estimator noise: small on every joint, larger on a few joints.
    j = j + NOISE_STD * torch.randn(j.shape, generator=gen)
    jit = _mask(b, P_JITTER, gen)[:, None, None] & (torch.rand(b, 1, 18, generator=gen) < JITTER_SHARE)
    j = j + (JITTER_STD * torch.randn(j.shape, generator=gen)) * jit[..., None]

    out = mirror(j.reshape(b, t, 36), _mask(b, P_MIRROR, gen))

    speed = _mask(b, P_SPEED, gen)
    factor = torch.ones(b)
    factor[speed] = SPEED[0] + (SPEED[1] - SPEED[0]) * torch.rand(int(speed.sum()), generator=gen)
    out = time_warp(out, factor)

    out[clean] = x[clean]
    return out.to(x.dtype)
