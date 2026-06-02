from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def fixed_hmm_params():
    """A fixed, well-separated 3-state Gaussian HMM (2 features). Feature 0 is 'return'."""
    means = np.array([[0.60, 0.0],   # high-return state
                      [0.00, 0.0],   # mid
                      [-0.50, 0.0]])  # low-return state
    covars = np.stack([np.eye(2) * s for s in (0.5, 1.0, 1.5)])
    transmat = np.array([[0.90, 0.08, 0.02],
                         [0.05, 0.90, 0.05],
                         [0.02, 0.08, 0.90]])
    startprob = np.array([0.2, 0.5, 0.3])
    return dict(means=means, covars=covars, transmat=transmat, startprob=startprob)


@pytest.fixture
def synthetic_feats():
    """Small causal feature frame from the package's synthetic generator (offline)."""
    from hmm_regime.data import synthetic_prices
    from hmm_regime.features import build_features

    prices, _ = synthetic_prices(n=600, seed=3)
    return build_features(prices, rv_window=21, ma_fast=20, ma_slow=100)
