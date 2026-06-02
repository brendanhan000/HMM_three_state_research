"""The causal core: an explicit forward (filtering) algorithm and a best-of-N EM fit.

WHY AN EXPLICIT FILTER. hmmlearn's predict() (Viterbi) and predict_proba() (smoothing,
gamma_t ∝ alpha_t * beta_t) both use the WHOLE sequence — beta_t = P(o_{t+1:T} | s_t) is
literally built from future observations. Using either to label history smears the future
backward and invalidates any backtest. We therefore implement the forward recursion
ourselves and use ONLY it for labeling.

THE RECURSION (normalized, numerically stable):
    t = 0:   a_0 = (init_dist @ A) * b_0           # init_dist is the posterior of day -1;
                                                    # stationary @ A = stationary, so a clean
                                                    # stationary seed is consistent with this.
    t > 0:   pred_t = alpha_{t-1} @ A              # one-step prior from the PAST belief
             a_t    = pred_t * b_t                 # multiply in today's emission density
    normalize alpha_t = a_t / sum(a_t)
Then alpha_t[j] = P(state_t = j | o_{0:t}). By induction alpha_t depends only on o_{0:t};
no future observation ever enters. That is the no-lookahead guarantee, and test_causal_filter
asserts it numerically (append future data -> earlier alphas unchanged to ~1e-12).
"""
from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy.stats import multivariate_normal

# hmmlearn logs "Model is not converging" via the logging module (not warnings) whenever an
# individual EM start dips slightly in log-likelihood. Best-of-N already handles that, so the
# message is pure noise; silence it. (Genuine non-convergence is reported per fold instead.)
logging.getLogger("hmmlearn").setLevel(logging.ERROR)


def get_full_covars(model, min_covar: float = 0.0) -> np.ndarray:
    """Return (K, d, d) covariances from a fitted GaussianHMM, with an optional PD floor.

    hmmlearn's `.covars_` already returns full (K,d,d) matrices for both 'full' and 'diag'.
    We add `min_covar` on the diagonal as a jitter so the filter's Gaussian densities are
    guaranteed positive-definite even if a fold produced a near-singular state covariance.
    """
    cv = np.asarray(model.covars_, dtype=float)
    if cv.ndim == 2:  # defensive: (K,d) diagonal form
        cv = np.stack([np.diag(c) for c in cv])
    if min_covar > 0:
        d = cv.shape[-1]
        cv = cv + min_covar * np.eye(d)[None, :, :]
    return cv


def emission_logpdf(X: np.ndarray, means: np.ndarray, covars: np.ndarray) -> np.ndarray:
    """Log Gaussian emission density: returns (T, K) of log N(x_t; mu_k, Sigma_k)."""
    X = np.atleast_2d(X)
    T = X.shape[0]
    K = means.shape[0]
    logB = np.empty((T, K))
    for k in range(K):
        logB[:, k] = multivariate_normal.logpdf(
            X, mean=means[k], cov=covars[k], allow_singular=False
        )
    return logB


def forward_filter(
    X: np.ndarray,
    transmat: np.ndarray,
    means: np.ndarray,
    covars: np.ndarray,
    init_dist: np.ndarray,
    propagate_init: bool = True,
) -> Tuple[np.ndarray, float]:
    """Causal normalized forward algorithm.

    Parameters
    ----------
    X : (T, d) observations (already standardized with in-fold stats).
    transmat : (K, K) row-stochastic transition matrix, A[i,j] = P(s_t=j | s_{t-1}=i).
    means, covars : (K,d), (K,d,d) Gaussian emission parameters.
    init_dist : (K,) belief about the state of the day BEFORE X[0]
                (carried-forward filtered posterior across a refit, or the stationary
                distribution for the very first fold).
    propagate_init : if True, push init_dist one step through `transmat` before the first
                emission (so init_dist is treated as the posterior of day -1). Stationary
                seeds are invariant to this; carried beliefs get the correct one-step prior.

    Returns
    -------
    alpha : (T, K) filtered posteriors, row t = P(state_t | X[0:t+1]).
    loglik : total log-likelihood log P(X) under these params (sum of log scaling factors).
    """
    X = np.atleast_2d(X)
    logB = emission_logpdf(X, means, covars)
    T, K = logB.shape
    # Per-row max-subtraction keeps densities O(1) and avoids underflow; the subtracted
    # maxima are added back into the log-likelihood exactly (see derivation in module note).
    m = logB.max(axis=1)
    B = np.exp(logB - m[:, None])

    alpha = np.empty((T, K))
    loglik = 0.0
    prior0 = init_dist @ transmat if propagate_init else np.asarray(init_dist, dtype=float)
    a = prior0 * B[0]
    c = a.sum()
    if not np.isfinite(c) or c <= 0:
        c = 1e-300
    alpha[0] = a / c
    loglik += np.log(c) + m[0]
    for t in range(1, T):
        pred = alpha[t - 1] @ transmat
        a = pred * B[t]
        c = a.sum()
        if not np.isfinite(c) or c <= 0:
            c = 1e-300
        alpha[t] = a / c
        loglik += np.log(c) + m[t]
    return alpha, float(loglik)


@dataclass
class FitResult:
    model: object          # fitted GaussianHMM (best of N)
    loglik: float          # in-sample log-likelihood on the train window
    converged: bool        # did the WINNING start converge within n_iter?
    n_iter_used: int       # iterations the winning start ran
    n_starts: int          # how many random starts actually fit without error


def fit_best_of_n(
    X: np.ndarray,
    n_states: int,
    covariance_type: str,
    n_init: int,
    n_iter: int,
    tol: float,
    min_covar: float,
    covars_prior: float,
    base_seed: int,
) -> FitResult:
    """Fit `n_init` random EM starts and keep the one with the highest log-likelihood.

    hmmlearn has no n_init, and EM is non-convex, so a single start can land in a poor
    local optimum. Best-of-N is the mitigation; the seed-stability sweep then measures the
    instability that REMAINS after best-of-N, which is the honest number to report.
    """
    from hmmlearn.hmm import GaussianHMM

    best: FitResult | None = None
    n_ok = 0
    for i in range(n_init):
        seed = base_seed + i
        model = GaussianHMM(
            n_components=n_states,
            covariance_type=covariance_type,
            n_iter=n_iter,
            tol=tol,
            min_covar=min_covar,
            covars_prior=covars_prior,
            random_state=seed,
            init_params="stmc",
            params="stmc",
        )
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(X)
                ll = float(model.score(X))
        except Exception:
            continue
        if not np.isfinite(ll):
            continue
        n_ok += 1
        if best is None or ll > best.loglik:
            best = FitResult(
                model=model,
                loglik=ll,
                converged=bool(model.monitor_.converged),
                n_iter_used=int(model.monitor_.iter),
                n_starts=0,
            )
    if best is None:
        raise RuntimeError("All EM starts failed to fit (singular covariances?).")
    best.n_starts = n_ok
    return best
