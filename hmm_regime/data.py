"""Data loading and cleaning.

Real data: SPY daily bars via yfinance using ADJUSTED close (auto_adjust=True), so
splits/dividends are already baked in and returns are total-return-correct. No paid key.

Synthetic data: a known 3-state Gaussian regime process used for offline runs and as a
sanity check that the filter recovers regimes it was built to find. The synthetic path
is NOT a substitute for the real bake-off; it only exercises the plumbing.
"""
from __future__ import annotations

import warnings
from typing import Optional, Tuple

import numpy as np
import pandas as pd


def load_prices(ticker: str, start: str, end: Optional[str] = None) -> pd.DataFrame:
    """Return a clean DataFrame indexed by date with an adjusted 'close' column.

    Cleaning: drop rows with missing close, drop duplicate dates, sort, forward-fill is
    deliberately NOT used (we do not invent prices on missing trading days; we simply use
    the exchange calendar yfinance returns).
    """
    import yfinance as yf

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = yf.download(
            ticker, start=start, end=end, auto_adjust=True, progress=False, actions=False
        )
    if raw is None or len(raw) == 0:
        raise RuntimeError(
            f"yfinance returned no data for {ticker} {start}..{end}. "
            "Check connectivity or try --synthetic."
        )
    # yfinance may return a MultiIndex column frame for single tickers in some versions.
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw = raw.rename(columns=str.lower)
    if "close" not in raw.columns:
        raise RuntimeError(f"Unexpected columns from yfinance: {list(raw.columns)}")
    df = raw[["open", "high", "low", "close", "volume"]].copy()
    df.index = pd.to_datetime(df.index)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.dropna(subset=["close"])
    df = df[df["close"] > 0]
    return df


def synthetic_prices(
    n: int = 4500, seed: int = 7, start: str = "2007-01-03"
) -> Tuple[pd.DataFrame, pd.Series]:
    """Simulate a 3-regime daily return process and integrate it into a price path.

    Returns (price_df, true_state) where true_state is the latent regime (0=Bull-ish,
    1=Neutral, 2=Bear-ish) for sanity-checking recovery. Parameters are economically
    flavored: bull = small positive drift / low vol, bear = negative drift / high vol.
    """
    rng = np.random.default_rng(seed)
    # Persistent transition matrix (rows sum to 1). Diagonal ~0.97 -> ~33-day mean dwell.
    A = np.array([[0.972, 0.022, 0.006],
                  [0.020, 0.960, 0.020],
                  [0.010, 0.030, 0.960]])
    mu = np.array([0.0006, 0.0000, -0.0010])     # daily mean log return per regime
    sd = np.array([0.0065, 0.0110, 0.0220])      # daily vol per regime
    states = np.empty(n, dtype=int)
    states[0] = 0
    for t in range(1, n):
        states[t] = rng.choice(3, p=A[states[t - 1]])
    rets = rng.normal(mu[states], sd[states])
    price = 100.0 * np.exp(np.cumsum(rets))
    idx = pd.bdate_range(start=start, periods=n)
    df = pd.DataFrame(
        {
            "open": price,
            "high": price,
            "low": price,
            "close": price,
            "volume": 1_000_000,
        },
        index=idx,
    )
    return df, pd.Series(states, index=idx, name="true_state")


def split_lockbox(obj: pd.DataFrame, lockbox_years: float):
    """Split a date-indexed object into (pre_lockbox, lockbox) where lockbox is the final
    `lockbox_years` of calendar time. The lockbox boundary is returned too.
    """
    last = obj.index.max()
    boundary = last - pd.Timedelta(days=int(round(lockbox_years * 365.25)))
    pre = obj.loc[obj.index <= boundary]
    lock = obj.loc[obj.index > boundary]
    return pre, lock, boundary


def load_vix(start: str, end: Optional[str] = None) -> Optional[pd.Series]:
    """Daily VIX close (annualized vol in % points) via yfinance, or None if unavailable.

    VIX is a non-tradeable index; we use its CLOSE at date t (known at close t) as a causal
    expected-vol estimate for the VIX-targeting baseline. Returns None on any failure so the
    bake-off can simply skip the VIX row offline.
    """
    try:
        import yfinance as yf

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw = yf.download("^VIX", start=start, end=end, auto_adjust=False, progress=False)
        if raw is None or len(raw) == 0:
            return None
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        raw = raw.rename(columns=str.lower)
        s = raw["close"].astype(float)
        s.index = pd.to_datetime(s.index)
        s = s[~s.index.duplicated(keep="last")].sort_index().dropna()
        s.name = "vix"
        return s
    except Exception:
        return None
