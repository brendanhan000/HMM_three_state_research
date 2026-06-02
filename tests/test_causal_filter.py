"""Lookahead tests for the causal filter.

The headline guarantee: a filtered label at time t must NOT change when future data is
appended. We test it at two levels:
  (A) the forward_filter recursion itself (parameters fixed), and
  (B) the whole walk-forward pipeline (per-fold fit + standardization + carry-forward),
      which additionally proves the parameter and standardization channels don't leak.
"""
from __future__ import annotations

import numpy as np

from hmm_regime.config import Config
from hmm_regime.hmm_filter import forward_filter
from hmm_regime.walkforward import run_walkforward


def test_forward_filter_has_no_lookahead(fixed_hmm_params):
    """Appending future observations leaves every earlier filtered posterior unchanged."""
    p = fixed_hmm_params
    rng = np.random.default_rng(0)
    T = 400
    X = rng.normal(size=(T, 2))
    init = np.full(3, 1 / 3)

    full, _ = forward_filter(X, p["transmat"], p["means"], p["covars"], init)

    for t in (5, 37, 150, 399):
        short, _ = forward_filter(X[:t], p["transmat"], p["means"], p["covars"], init)
        # last row of the short run == the t-1 row of the full run, exactly.
        np.testing.assert_allclose(short[-1], full[t - 1], atol=1e-12, rtol=0)
        # and the entire prefix matches.
        np.testing.assert_allclose(short, full[:t], atol=1e-12, rtol=0)


def test_forward_filter_rows_are_probabilities(fixed_hmm_params):
    p = fixed_hmm_params
    rng = np.random.default_rng(1)
    X = rng.normal(size=(120, 2))
    alpha, ll = forward_filter(X, p["transmat"], p["means"], p["covars"], np.full(3, 1 / 3))
    assert np.all(alpha >= -1e-12)
    np.testing.assert_allclose(alpha.sum(axis=1), 1.0, atol=1e-10)
    assert np.isfinite(ll)


def test_walkforward_pipeline_has_no_lookahead(synthetic_feats):
    """Whole-pipeline causality: labels for already-closed folds are identical whether or
    not future data exists. We align the truncation to a fold boundary so every fold in the
    short run is fully closed and must reproduce bit-for-bit in the long run."""
    feats = synthetic_feats
    cfg = Config(train_window=150, refit_every=25, n_init=2, n_iter=40, covariance_type="diag")

    n_short = cfg.train_window + 5 * cfg.refit_every  # exact fold boundary
    short = run_walkforward(feats.iloc[:n_short], cfg, seed_offset=0)
    full = run_walkforward(feats, cfg, seed_offset=0)

    sp = short.posteriors
    fp = full.posteriors.reindex(sp.index)
    labeled = sp["hard"] >= 0
    # filtered posteriors over the closed-fold region must be identical.
    np.testing.assert_allclose(
        sp.loc[labeled, ["Bull", "Neutral", "Bear"]].to_numpy(),
        fp.loc[labeled, ["Bull", "Neutral", "Bear"]].to_numpy(),
        atol=1e-12, rtol=0,
    )
    assert (sp.loc[labeled, "hard"].to_numpy() == fp.loc[labeled, "hard"].to_numpy()).all()
