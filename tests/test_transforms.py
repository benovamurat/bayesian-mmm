"""Unit tests for :mod:`bayesian_mmm.transforms`."""
from __future__ import annotations

import numpy as np
import pytest

from bayesian_mmm.transforms import adstock, hill, inverse_hill, log_saturation


# ------------------------------------------------------------- adstock


def test_adstock_identity_when_alpha_is_zero():
    x = np.array([100.0, 50.0, 80.0, 120.0, 0.0, 200.0])
    got = adstock(x, alpha=0.0, L=4)
    # alpha=0 collapses the kernel to a unit spike at lag 0, so the
    # output must equal the input exactly.
    np.testing.assert_allclose(got, x, rtol=0, atol=1e-12)


def test_adstock_normalises_constant_series():
    # A constant spend series should adstock back to itself because
    # the kernel is sum-normalised.
    T = 30
    x = np.full(T, 100.0)
    y = adstock(x, alpha=0.7, L=8, normalize=True)
    # Steady state is reached after L weeks.
    np.testing.assert_allclose(y[8:], 100.0, rtol=0, atol=1e-9)


def test_adstock_rejects_invalid_alpha():
    x = np.ones(10)
    with pytest.raises(ValueError):
        adstock(x, alpha=1.0, L=4)
    with pytest.raises(ValueError):
        adstock(x, alpha=-0.1, L=4)


def test_adstock_respects_peak_lag():
    # A single unit pulse at t=0 with peak=2, L=4 should produce its
    # maximum at t=2.
    x = np.zeros(10)
    x[0] = 1.0
    y = adstock(x, alpha=0.5, L=4, peak=2, normalize=True)
    assert np.argmax(y) == 2


def test_adstock_batch():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 100, size=(20, 3))
    y = adstock(X, alpha=np.array([0.1, 0.5, 0.9]), L=4)
    assert y.shape == X.shape
    # Each column should be computable separately and match.
    for c, a in enumerate([0.1, 0.5, 0.9]):
        ref = adstock(X[:, c], alpha=a, L=4)
        np.testing.assert_allclose(y[:, c], ref, rtol=1e-10, atol=1e-10)


# ---------------------------------------------------------------- hill


def test_hill_monotonic_and_saturating():
    x = np.linspace(0, 100_000, 400)
    y = hill(x, K=1000.0, s=1.2)
    # Strictly increasing.
    assert np.all(np.diff(y) > 0)
    # Saturates towards 1.
    assert 0.0 == pytest.approx(y[0], abs=1e-9)
    assert y[-1] > 0.95


def test_hill_half_saturation_point():
    # By construction, hill(K) = 0.5 for any s > 0.
    K = 500.0
    for s in (0.5, 1.0, 1.5, 2.5):
        assert hill(np.asarray(K), K=K, s=s) == pytest.approx(0.5, abs=1e-12)


def test_hill_rejects_negative_input():
    with pytest.raises(ValueError):
        hill(np.array([-1.0, 1.0]), K=1.0, s=1.0)


def test_inverse_hill_roundtrip():
    K, s = 300.0, 1.4
    y = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
    x = inverse_hill(y, K=K, s=s)
    np.testing.assert_allclose(hill(x, K=K, s=s), y, rtol=1e-10, atol=1e-10)


# ----------------------------------------------------- log_saturation


def test_log_saturation_bounded():
    x = np.linspace(0, 100_000, 100)
    y = log_saturation(x, kappa=1e-4)
    assert y.min() >= 0.0
    assert y.max() <= 1.0 + 1e-12
    assert np.all(np.diff(y) >= -1e-12)
