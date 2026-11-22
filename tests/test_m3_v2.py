"""Model 3 v2 architectures and quick train smoke."""
import numpy as np
import torch

from awc.models.m3_fatigue import M3GRUv2, M3TCN, pad_batch


def test_gru_v2_and_tcn_forward():
    for Model in (M3GRUv2, M3TCN):
        model = Model(in_dim=8, hidden=16)
        xs = [np.random.randn(5, 8).astype(np.float32), np.random.randn(7, 8).astype(np.float32)]
        x, lengths, _ = pad_batch(xs)
        risk, vl = model(x, lengths)
        assert risk.shape == (2, 7)
        assert vl.shape == (2, 7)
        assert torch.isfinite(risk).all()
