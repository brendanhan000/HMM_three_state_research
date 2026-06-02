"""Deterministic state labeling — solving label switching explicitly.

HMM states are exchangeable: EM can return the same model under any permutation of the
3 state indices, and which permutation it lands on varies by random seed and by refit.
If we trusted the raw index, a "0" would mean different things on different dates and the
whole historical label series — and any strategy keyed on it — would be garbage.

THE RULE (amendment honors the spec's "(mean return, then volatility)"):
  primary key  = per-state mean of the RETURN feature, DESCENDING
  tie-break    = per-state return volatility sqrt(Sigma[ret,ret]), ASCENDING
  -> canonical rank 0 = Bull (highest mean / lower vol)
                  1 = Neutral
                  2 = Bear (lowest mean / higher vol)
"Bull" is therefore DEFINED as the highest-mean state, independent of the raw index EM
assigned, so the mapping is stable across every refit and seed. The same permutation is
applied to startprob, the transition matrix (rows AND columns), means, covariances,
the stationary distribution and the expected durations, so everything is reported in one
consistent canonical frame.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

from .hmm_filter import get_full_covars


def canonical_order(means: np.ndarray, covars: np.ndarray, return_idx: int = 0) -> np.ndarray:
    """Return `order` such that order[rank] = raw state index for that canonical rank.

    rank 0 = Bull, 1 = Neutral, 2 = Bear. lexsort's last key is primary, so passing
    (vol, -mean) sorts by -mean ascending (== mean descending) with vol ascending as the
    tie-break.
    """
    mean_ret = np.asarray(means)[:, return_idx]
    vol = np.sqrt(np.asarray(covars)[:, return_idx, return_idx])
    order = np.lexsort((vol, -mean_ret))
    return order


def relabel(startprob, transmat, means, covars, order):
    """Permute all parameters into canonical order."""
    order = np.asarray(order)
    sp = np.asarray(startprob)[order]
    tm = np.asarray(transmat)[np.ix_(order, order)]
    mu = np.asarray(means)[order]
    cv = np.asarray(covars)[order]
    return sp, tm, mu, cv


def stationary_distribution(transmat: np.ndarray) -> np.ndarray:
    """Stationary distribution pi solving pi = pi @ A (left eigenvector for eigenvalue 1)."""
    A = np.asarray(transmat, dtype=float)
    vals, vecs = np.linalg.eig(A.T)
    i = int(np.argmin(np.abs(vals - 1.0)))
    pi = np.real(vecs[:, i])
    pi = np.clip(pi, 0.0, None)
    s = pi.sum()
    if s <= 0:
        return np.full(A.shape[0], 1.0 / A.shape[0])
    return pi / s


def expected_durations(transmat: np.ndarray) -> np.ndarray:
    """Implied mean dwell time per state = 1 / (1 - p_stay). Sanity-checks persistence."""
    p_stay = np.clip(np.diag(np.asarray(transmat, dtype=float)), None, 1 - 1e-12)
    return 1.0 / (1.0 - p_stay)


def vol_ordering_is_monotonic(means: np.ndarray, covars: np.ndarray, return_idx: int = 0) -> bool:
    """Health check: after sorting by return, is per-state vol non-decreasing Bull->Bear?

    Equities usually satisfy this (leverage effect: low return co-occurs with high vol).
    Persistent violation means the return ordering and vol ordering disagree -> poorly
    separated states -> feeds the LOW-CONFIDENCE warning.
    """
    order = canonical_order(means, covars, return_idx)
    vol = np.sqrt(np.asarray(covars)[:, return_idx, return_idx])[order]
    return bool(np.all(np.diff(vol) >= 0))


def canonicalize_model(model, return_idx: int = 0, min_covar: float = 0.0):
    """Convenience: take a fitted GaussianHMM, return canonical (startprob, A, means,
    covars, order, durations, stationary, vol_monotonic)."""
    covars_full = get_full_covars(model, min_covar=min_covar)
    order = canonical_order(model.means_, covars_full, return_idx)
    sp, tm, mu, cv = relabel(model.startprob_, model.transmat_, model.means_, covars_full, order)
    return {
        "order": order,
        "startprob": sp,
        "transmat": tm,
        "means": mu,
        "covars": cv,
        "durations": expected_durations(tm),
        "stationary": stationary_distribution(tm),
        "vol_monotonic": vol_ordering_is_monotonic(model.means_, covars_full, return_idx),
    }
