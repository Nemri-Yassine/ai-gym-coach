"""Camera-like pose augmentation (training only) and the test-clip helpers."""
import importlib.util

import numpy as np
import torch

from awc.config import MMFIT_CLASSES, ROOT
from awc.features.augment import augment_pose, mirror, time_warp


def _clips_module():
    spec = importlib.util.spec_from_file_location("eval_test_clips", ROOT / "scripts" / "eval_test_clips.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_augment_shape_finite_and_seeded():
    x = torch.randn(32, 90, 36)
    a = augment_pose(x, torch.Generator().manual_seed(1))
    b = augment_pose(x, torch.Generator().manual_seed(1))
    assert a.shape == x.shape and torch.isfinite(a).all()
    assert torch.equal(a, b)
    assert not torch.equal(a, x)


def test_mirror_is_an_involution_and_negates_x():
    x = torch.randn(4, 90, 36)
    m = torch.ones(4, dtype=torch.bool)
    assert torch.allclose(mirror(mirror(x, m), m), x)
    j, f = x.view(4, 90, 18, 2), mirror(x, m).view(4, 90, 18, 2)
    assert torch.allclose(f[:, :, 0, 0], -j[:, :, 0, 0])      # nose: x negated
    assert torch.allclose(f[:, :, 2, 1], j[:, :, 5, 1])       # r_shoulder <- l_shoulder


def test_time_warp_identity_and_centre_fixed():
    x = torch.randn(3, 90, 36)
    assert torch.allclose(time_warp(x, torch.ones(3)), x)
    y = time_warp(x, torch.full((3,), 1.2))
    assert y.shape == x.shape and torch.isfinite(y).all()


def test_clip_stretch_and_vote():
    mod = _clips_module()
    pose = np.random.default_rng(0).normal(size=(100, 18, 2)).astype(np.float32)
    assert mod.stretch(pose, 2.0).shape == (200, 18, 2)
    assert np.allclose(mod.stretch(pose, 1.0), pose)
    na = MMFIT_CLASSES.index("non_activity")
    probs = np.zeros((3, len(MMFIT_CLASSES)))
    probs[:, na] = 1
    probs[2, :] = 0
    probs[2, 0] = 1
    assert mod.vote(probs) == MMFIT_CLASSES[0]                 # one active window wins over rest
    probs[2, :] = 0
    probs[2, na] = 1
    assert mod.vote(probs) == "non_activity"
