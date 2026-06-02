"""Plot: price colored by filtered regime (top) with the regime-probability panel (bottom)."""
from __future__ import annotations

import numpy as np
import pandas as pd

REGIME_COLORS = {"Bull": "#2ca02c", "Neutral": "#7f7f7f", "Bear": "#d62728", "warmup": "#dddddd"}


def plot_regimes(price: pd.Series, posteriors: pd.DataFrame, out_path: str, title: str = "SPY") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    px = price.reindex(posteriors.index)
    fig, (ax1, ax2) = plt.subplots(
        2, 1, sharex=True, figsize=(14, 8), gridspec_kw={"height_ratios": [3, 1]}
    )

    labels = posteriors["hard_label"]
    for name, color in REGIME_COLORS.items():
        m = labels == name
        if m.any():
            ax1.scatter(px.index[m], px[m], s=5, c=color, label=name, linewidths=0)
    ax1.set_yscale("log")
    ax1.set_ylabel("price (log)")
    ax1.set_title(f"{title}: price colored by FILTERED (causal, out-of-sample) regime")
    ax1.legend(loc="upper left", markerscale=2, framealpha=0.9)
    ax1.grid(True, which="both", alpha=0.15)

    bull = posteriors["Bull"].fillna(0.0)
    neut = posteriors["Neutral"].fillna(0.0)
    bear = posteriors["Bear"].fillna(0.0)
    ax2.stackplot(
        posteriors.index, bull, neut, bear,
        colors=[REGIME_COLORS["Bull"], REGIME_COLORS["Neutral"], REGIME_COLORS["Bear"]],
        labels=["Bull", "Neutral", "Bear"],
    )
    ax2.set_ylim(0, 1)
    ax2.set_ylabel("P(regime)")
    ax2.set_title("Filtered regime posterior (sizing input)")
    ax2.margins(x=0)

    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    import matplotlib.pyplot as _plt

    _plt.close(fig)
