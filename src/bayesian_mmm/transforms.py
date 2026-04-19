"""Media transformations for marketing mix modelling.

Two non-linearities dominate the Bayesian MMM literature:

1. **Adstock** (Broadbent, 1979) encodes the carryover of past media into
   present demand. Here we expose a finite-window geometric adstock with
   an optional peak-lag offset. The latter is useful for channels whose
   impact peaks a few weeks after the flight (think TV branding) rather
   than in the week of exposure.

2. **Hill saturation** (from enzyme kinetics via Jin et al., 2017) captures
   diminishing returns. We also provide a log-saturation alternative that
   is cheaper to fit and has a closed-form derivative, useful for the
   budget allocator when the posterior is dense.

All functions are pure NumPy, vectorised over the time axis, and support
batches of channels stacked along the last dimension. They are used both
when simulating synthetic data and when computing posterior-mean
contributions at inference time.
"""
from __future__ import annotations

from typing import Union

import numpy as np

ArrayLike = Union[np.ndarray, list, tuple]


def _as_2d(x: ArrayLike) -> np.ndarray:
    """Return ``x`` as a 2-D array of shape ``(T, C)``.

    Accepts a 1-D time series (treated as a single channel) or an already
    2-D ``(T, C)`` matrix. Anything else is rejected.
    """
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(
            f"transforms expect 1-D or 2-D input, got shape {arr.shape}"
        )
    return arr


def adstock(
    x: ArrayLike,
    alpha: Union[float, ArrayLike],
    L: int = 8,
    peak: Union[int, ArrayLike] = 0,
    normalize: bool = True,
) -> np.ndarray:
    """Apply finite-window geometric adstock with optional peak lag.

    The transform is

    .. math::
        w(t, L, \\alpha) = \\frac{\\sum_{\\ell=0}^{L} \\alpha^{|\\ell - p|}
        \\, x(t - \\ell)}{Z}

    where ``p`` is the peak lag (week in which effect is strongest, ``0``
    for pure decay) and ``Z = sum_ell alpha^|ell - p|`` normalises the
    kernel so that a constant spend series has a constant adstocked
    series. Setting ``normalize=False`` recovers the classical
    unnormalised form used in some textbooks.

    Parameters
    ----------
    x : array-like
        Weekly spend. Either a 1-D series of length ``T`` or a 2-D
        ``(T, C)`` matrix with one column per channel.
    alpha : float or array-like
        Decay rate in ``[0, 1)``. Scalar applied to every channel, or
        one value per channel.
    L : int, default 8
        Maximum lag in weeks (window length). Values outside ``[0, L]``
        are zero.
    peak : int or array-like, default 0
        Lag at which the effect peaks. Zero means classical geometric
        decay. Higher values produce the delayed-peak shape typical of
        TV branding flights.
    normalize : bool, default True
        If True, divide the kernel by its sum so that a unit constant
        spend maps to a unit constant adstock. Required for scale-free
        posteriors.

    Returns
    -------
    ndarray
        Same shape as the 2-D version of ``x``. A 1-D input returns a
        1-D array.
    """
    if L < 0:
        raise ValueError("L must be non-negative")
    x2 = _as_2d(x)
    T, C = x2.shape

    alpha_arr = np.broadcast_to(np.asarray(alpha, dtype=float), (C,)).astype(float)
    if np.any((alpha_arr < 0) | (alpha_arr >= 1)):
        raise ValueError("alpha must be in [0, 1)")
    peak_arr = np.broadcast_to(np.asarray(peak, dtype=int), (C,)).astype(int)
    if np.any(peak_arr < 0) or np.any(peak_arr > L):
        raise ValueError("peak must lie in [0, L]")

    out = np.zeros_like(x2)
    for c in range(C):
        a = alpha_arr[c]
        p = peak_arr[c]
        lags = np.arange(L + 1)
        weights = a ** np.abs(lags - p)
        if normalize:
            weights = weights / weights.sum()
        # Convolve via straight loop; T is small (<= 200 typically).
        channel = x2[:, c]
        accum = np.zeros(T, dtype=float)
        for ell in range(L + 1):
            if ell == 0:
                accum += weights[ell] * channel
            else:
                accum[ell:] += weights[ell] * channel[:-ell]
        out[:, c] = accum

    if np.asarray(x).ndim == 1:
        return out.ravel()
    return out


def hill(x: ArrayLike, K: Union[float, ArrayLike], s: Union[float, ArrayLike]) -> np.ndarray:
    """Hill saturation, also called the sigmoid dose-response curve.

    .. math:: H(x) = \\frac{x^{s}}{x^{s} + K^{s}}

    Values are bounded in ``[0, 1)``. The half-saturation point is ``K``:
    at ``x = K`` the function equals ``0.5``. Larger ``s`` produces a
    sharper S-shape.

    Parameters
    ----------
    x : array-like
        Non-negative input. Typically an adstocked spend series.
    K : float or array-like
        Half-saturation point. Must be positive.
    s : float or array-like
        Shape parameter. ``s = 1`` gives a concave Michaelis-Menten
        curve; ``s > 1`` gives an S-shape.
    """
    arr = np.asarray(x, dtype=float)
    if np.any(arr < 0):
        raise ValueError("hill() input must be non-negative")
    K_arr = np.asarray(K, dtype=float)
    s_arr = np.asarray(s, dtype=float)
    if np.any(K_arr <= 0) or np.any(s_arr <= 0):
        raise ValueError("K and s must be positive")
    # Guard against 0**negative; arr>=0 and s>0 so this is safe.
    numer = np.power(arr, s_arr)
    denom = numer + np.power(K_arr, s_arr)
    return numer / denom


def log_saturation(x: ArrayLike, kappa: Union[float, ArrayLike] = 1.0) -> np.ndarray:
    """Log-linear saturation: a cheap, strictly concave alternative to Hill.

    .. math:: L(x) = \\frac{\\log(1 + \\kappa x)}{\\log(1 + \\kappa x_{\\max})}

    The normalisation by the input maximum keeps the output in ``[0, 1]``
    and makes ``kappa`` interpretable as curvature rather than scale. Use
    this when you need a quick sanity check without the identifiability
    cost of a second saturation parameter.
    """
    arr = np.asarray(x, dtype=float)
    if np.any(arr < 0):
        raise ValueError("log_saturation() input must be non-negative")
    kappa = np.asarray(kappa, dtype=float)
    if np.any(kappa <= 0):
        raise ValueError("kappa must be positive")
    denom = np.log1p(kappa * arr.max() if arr.max() > 0 else 1.0)
    if denom == 0:
        return np.zeros_like(arr)
    return np.log1p(kappa * arr) / denom


def inverse_hill(y: ArrayLike, K: float, s: float) -> np.ndarray:
    """Invert the Hill curve. Useful for back-solving spend from a target
    response share in the budget allocator.

    Given ``y in (0, 1)``, returns the ``x >= 0`` such that
    ``hill(x, K, s) = y``.
    """
    arr = np.asarray(y, dtype=float)
    if np.any(arr <= 0) or np.any(arr >= 1):
        raise ValueError("inverse_hill() requires y strictly in (0, 1)")
    return K * (arr / (1.0 - arr)) ** (1.0 / s)
