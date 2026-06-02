"""Determinism + stability tests for the canonical state labeler (label switching solved)."""
from __future__ import annotations

import numpy as np

from hmm_regime.config import Config
from hmm_regime.labeling import (
    canonical_order,
    expected_durations,
    relabel,
    stationary_distribution,
)
from hmm_regime.walkforward import run_walkforward


def test_canonical_orders_by_mean_descending():
    means = np.array([[0.0, 0.0], [0.6, 0.0], [-0.5, 0.0]])  # scrambled raw order
    covars = np.stack([np.eye(2)] * 3)
    order = canonical_order(means, covars, return_idx=0)
    assert list(order) == [1, 0, 2]  # Bull=raw1, Neutral=raw0, Bear=raw2
    _, _, mu, _ = relabel(np.ones(3) / 3, np.eye(3), means, covars, order)
    assert mu[0, 0] > mu[1, 0] > mu[2, 0]  # canonical means strictly descending


def test_vol_tiebreak_when_means_equal():
    means = np.zeros((3, 2))  # identical means -> tie-break on vol ascending
    covars = np.stack([np.eye(2) * s for s in (1.0, 0.3, 2.0)])
    order = canonical_order(means, covars, return_idx=0)
    assert list(order) == [1, 0, 2]  # lowest vol first


def test_relabeling_is_invariant_to_raw_permutation():
    """The core anti-label-switching property: permuting the raw states then canonicalizing
    yields IDENTICAL canonical parameters."""
    means = np.array([[0.6, 0.0], [0.0, 0.0], [-0.5, 0.0]])
    covars = np.stack([np.eye(2) * s for s in (0.5, 1.0, 1.5)])
    A = np.array([[0.90, 0.08, 0.02], [0.05, 0.90, 0.05], [0.02, 0.08, 0.90]])
    sp = np.array([0.2, 0.5, 0.3])

    o0 = canonical_order(means, covars, 0)
    canon0 = relabel(sp, A, means, covars, o0)

    P = np.array([2, 0, 1])  # arbitrary relabel of raw states
    means_p, covars_p, sp_p = means[P], covars[P], sp[P]
    A_p = A[np.ix_(P, P)]
    o1 = canonical_order(means_p, covars_p, 0)
    canon1 = relabel(sp_p, A_p, means_p, covars_p, o1)

    for a, b in zip(canon0, canon1):
        np.testing.assert_allclose(a, b, atol=1e-12)


def test_canonical_transmat_is_row_stochastic_and_durations_track():
    A = np.array([[0.90, 0.08, 0.02], [0.05, 0.90, 0.05], [0.02, 0.08, 0.90]])
    means = np.array([[-0.5, 0.0], [0.6, 0.0], [0.0, 0.0]])  # raw order: Bear, Bull, Neutral
    covars = np.stack([np.eye(2) * s for s in (1.5, 0.5, 1.0)])
    order = canonical_order(means, covars, 0)
    _, tm, _, _ = relabel(np.ones(3) / 3, A, means, covars, order)
    np.testing.assert_allclose(tm.sum(axis=1), 1.0, atol=1e-12)
    # duration of the canonical Bull state equals 1/(1-p_stay) of raw Bull (raw idx 1).
    dur = expected_durations(tm)
    assert np.isclose(dur[0], 1 / (1 - A[1, 1]))
    pi = stationary_distribution(tm)
    np.testing.assert_allclose(pi @ tm, pi, atol=1e-10)


def test_semantic_mapping_stable_across_seeds(synthetic_feats):
    """Across two EM seed streams, the state CALLED 'Bull' has the highest mean return
    feature in both fits — i.e. the label means the same thing regardless of raw index."""
    feats = synthetic_feats
    cfg = Config(train_window=200, refit_every=80, n_init=3, n_iter=40, covariance_type="diag")
    r0 = run_walkforward(feats, cfg, seed_offset=0)
    r1 = run_walkforward(feats, cfg, seed_offset=1)
    for res in (r0, r1):
        m = res.folds[-1].means  # canonical, standardized
        assert m[0, 0] == max(m[:, 0])   # Bull has the highest return-feature mean
        assert m[2, 0] == min(m[:, 0])   # Bear the lowest
