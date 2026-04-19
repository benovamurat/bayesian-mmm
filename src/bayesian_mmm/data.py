"""Synthetic data generator for MMM smoke tests and examples.

Produces a realistic weekly series with four media channels, a price
index, annual seasonality, and a slow trend. Ground-truth parameters
and per-channel contributions are attached to the returned DataFrame
under ``.attrs`` so tests can check recovery.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
import pandas as pd

from bayesian_mmm.transforms import adstock, hill


@dataclass
class _ChannelSpec:
    """Ground-truth parameters for one media channel."""

    name: str
    mean_spend: float
    spend_sd: float
    beta: float        # response coefficient on saturated-adstock
    alpha: float       # adstock decay
    peak: int          # peak lag in weeks
    K: float           # Hill half-saturation, in the adstocked scale
    s: float           # Hill shape
    flight_pattern: str = "steady"  # steady | pulsed | seasonal


DEFAULT_CHANNELS: Dict[str, _ChannelSpec] = {
    "tv_spend":     _ChannelSpec("tv_spend",     45_000,  18_000, beta=70_000.0, alpha=0.70, peak=1, K=70_000, s=1.30, flight_pattern="pulsed"),
    "search_spend": _ChannelSpec("search_spend", 22_000,   5_500, beta=55_000.0, alpha=0.10, peak=0, K=20_000, s=1.05, flight_pattern="steady"),
    "social_spend": _ChannelSpec("social_spend", 18_000,   6_500, beta=40_000.0, alpha=0.35, peak=0, K=25_000, s=1.20, flight_pattern="pulsed"),
    "display_spend":_ChannelSpec("display_spend",11_000,   4_200, beta=22_000.0, alpha=0.50, peak=0, K=20_000, s=1.10, flight_pattern="steady"),
}


def _flight(
    pattern: str,
    n: int,
    mean: float,
    sd: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate one channel's weekly spend according to a flight pattern."""
    if pattern == "steady":
        x = rng.normal(mean, sd, size=n)
    elif pattern == "pulsed":
        base = rng.normal(mean * 0.6, sd * 0.4, size=n)
        # Add random high-spend flights lasting 2-4 weeks
        n_flights = max(1, n // 12)
        for _ in range(n_flights):
            start = rng.integers(0, n - 4)
            length = int(rng.integers(2, 5))
            base[start:start + length] += rng.normal(mean * 1.6, sd * 0.5)
        x = base
    elif pattern == "seasonal":
        weeks = np.arange(n)
        seasonal = 1.0 + 0.4 * np.sin(2 * np.pi * weeks / 52.0 - np.pi / 2)
        x = rng.normal(mean * seasonal, sd)
    else:
        raise ValueError(f"unknown flight pattern: {pattern}")
    return np.clip(x, a_min=mean * 0.05, a_max=None)


def generate_synthetic_mmm(
    n_weeks: int = 104,
    baseline: float = 250_000.0,
    trend_slope: float = 600.0,
    seasonality_amp: float = 28_000.0,
    price_elasticity: float = -1.8,
    noise_sd: float = 12_000.0,
    seed: Optional[int] = None,
    channels: Optional[Dict[str, _ChannelSpec]] = None,
) -> pd.DataFrame:
    """Generate synthetic weekly MMM data.

    The data-generating process is:

        sales_t = baseline
                + trend_slope * t
                + seasonality_amp * sin(2 pi t / 52)
                + price_elasticity * (price_index_t - 100)
                + sum_c beta_c * hill(adstock(spend_c), K_c, s_c)
                + noise_t

    The ground-truth parameters, contribution per week per channel, and
    implied ROAS are attached via ``df.attrs``. Tests use these to check
    that ``MMM`` recovers sensible posteriors.

    Parameters
    ----------
    n_weeks : int
        Length of the series. 104 (two years) is the smallest horizon
        for which a weekly MMM is defensible.
    baseline, trend_slope, seasonality_amp : float
        Structural components of the sales series.
    price_elasticity : float
        Coefficient on ``(price_index - 100)``. Negative by construction.
    noise_sd : float
        Standard deviation of the residual Gaussian noise.
    seed : int or None
        Reproducibility seed for NumPy's default_rng.
    channels : dict or None
        Mapping of channel name to ``_ChannelSpec``. If None, a default
        four-channel set (TV, search, social, display) is used.

    Returns
    -------
    DataFrame
        Weekly frame with columns ``week``, ``sales``, one ``*_spend``
        column per channel, ``price_index``, ``seasonality``, ``trend``.
        Extra metadata lives on ``df.attrs``.
    """
    rng = np.random.default_rng(seed)
    channels = channels if channels is not None else DEFAULT_CHANNELS

    t = np.arange(n_weeks)
    trend = trend_slope * t
    seasonality = seasonality_amp * np.sin(2 * np.pi * t / 52.0)
    # Price index oscillates slowly around 100 with a few step changes.
    price_index = 100.0 + 3.0 * np.sin(2 * np.pi * t / 26.0) + rng.normal(0, 1.2, size=n_weeks)
    # Insert two discrete price events (promo week, hike week).
    promo_week = rng.integers(20, 40)
    hike_week = rng.integers(60, 90)
    price_index[promo_week:promo_week + 3] -= 4.0
    price_index[hike_week:hike_week + 4] += 3.5

    # Simulate per-channel spend and compute ground-truth contributions.
    spend_cols = {}
    contrib_cols = {}
    ground_truth = {}
    for name, spec in channels.items():
        spend = _flight(spec.flight_pattern, n_weeks, spec.mean_spend, spec.spend_sd, rng)
        adstocked = adstock(spend, alpha=spec.alpha, L=8, peak=spec.peak, normalize=True)
        response = hill(adstocked, K=spec.K, s=spec.s)
        contribution = spec.beta * response
        spend_cols[name] = spend
        contrib_cols[name] = contribution
        ground_truth[name] = {
            "beta": spec.beta,
            "alpha": spec.alpha,
            "peak": spec.peak,
            "K": spec.K,
            "s": spec.s,
            "total_spend": float(spend.sum()),
            "total_contribution": float(contribution.sum()),
            "roas": float(contribution.sum() / spend.sum()) if spend.sum() > 0 else np.nan,
        }

    media_total = np.sum(list(contrib_cols.values()), axis=0)
    noise = rng.normal(0.0, noise_sd, size=n_weeks)
    sales = (
        baseline
        + trend
        + seasonality
        + price_elasticity * (price_index - 100.0)
        + media_total
        + noise
    )

    df = pd.DataFrame(
        {
            "week": pd.date_range("2024-01-01", periods=n_weeks, freq="W-MON"),
            "sales": sales,
            **spend_cols,
            "price_index": price_index,
            "seasonality": seasonality,
            "trend": t.astype(float),
        }
    )

    df.attrs["baseline"] = baseline
    df.attrs["trend_slope"] = trend_slope
    df.attrs["seasonality_amp"] = seasonality_amp
    df.attrs["price_elasticity"] = price_elasticity
    df.attrs["noise_sd"] = noise_sd
    df.attrs["channels"] = list(channels.keys())
    df.attrs["ground_truth"] = ground_truth
    df.attrs["ground_truth_contributions"] = pd.DataFrame(contrib_cols)
    return df
