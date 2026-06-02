"""Tests for the vol-sizing extension: the expected-vol signal is causal, and the
vol-target weight map clips/caps correctly. Existing causal+labeler tests are unchanged."""
from __future__ import annotations

import numpy as np
import pandas as pd

from hmm_regime.config import Config
from hmm_regime.strategy import vol_target_weight
from hmm_regime.walkforward import run_walkforward


def test_hmm_expvol_is_causal(synthetic_feats):
    """Appending future data must not change earlier `hmm_expvol` values (same fold-boundary
    alignment as the posterior lookahead test)."""
    feats = synthetic_feats
    cfg = Config(train_window=150, refit_every=25, n_init=2, n_iter=40, covariance_type="diag")
    n_short = cfg.train_window + 5 * cfg.refit_every
    short = run_walkforward(feats.iloc[:n_short], cfg, seed_offset=0).posteriors
    full = run_walkforward(feats, cfg, seed_offset=0).posteriors.reindex(short.index)

    labeled = short["hard"] >= 0
    np.testing.assert_allclose(
        short.loc[labeled, "hmm_expvol"].to_numpy(),
        full.loc[labeled, "hmm_expvol"].to_numpy(),
        atol=1e-12, rtol=0,
    )


def test_hmm_expvol_positive_and_finite(synthetic_feats):
    feats = synthetic_feats
    cfg = Config(train_window=150, refit_every=40, n_init=2, n_iter=40, covariance_type="diag")
    post = run_walkforward(feats, cfg).posteriors
    ev = post.loc[post["hard"] >= 0, "hmm_expvol"]
    assert np.all(np.isfinite(ev.to_numpy()))
    assert np.all(ev.to_numpy() > 0)


def test_vol_target_weight_caps_and_monotonic():
    ev = pd.Series([0.005, 0.010, 0.020, 0.0, np.nan])
    # target 16% annual -> ~1.008% daily; first two should hit the no-leverage cap.
    w = vol_target_weight(ev, target_annual_vol=0.16, leverage_cap=1.0)
    assert w.iloc[0] == 1.0 and w.iloc[1] == 1.0       # capped
    assert abs(w.iloc[2] - (0.16 / np.sqrt(252)) / 0.020) < 1e-12  # unclipped
    assert w.iloc[3] == 0.0 and w.iloc[4] == 0.0       # zero/NaN expvol -> flat
    # non-increasing in expected vol over the finite, positive region
    finite = w.iloc[:3].to_numpy()
    assert np.all(np.diff(finite) <= 1e-12)


def test_vol_target_weight_allows_leverage_when_capped_higher():
    ev = pd.Series([0.005])
    raw = (0.16 / np.sqrt(252)) / 0.005  # ~2.016
    w_cap2 = vol_target_weight(ev, target_annual_vol=0.16, leverage_cap=2.0)
    assert w_cap2.iloc[0] == 2.0  # clipped to the cap
    w_cap3 = vol_target_weight(ev, target_annual_vol=0.16, leverage_cap=3.0)
    assert abs(w_cap3.iloc[0] - raw) < 1e-12 and w_cap3.iloc[0] > 2.0  # leverage permitted
