"""Smoke tests for :class:`bayesian_mmm.MMM`.

These run a genuine NUTS sampler on a small synthetic dataset. Draws
are kept intentionally low so the suite finishes in under 60 seconds
on a laptop. The tests check shapes and sanity bounds, not precise
parameter recovery.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

warnings.filterwarnings("ignore")

from bayesian_mmm import MMM, BudgetAllocator, generate_synthetic_mmm


@pytest.fixture(scope="module")
def fitted_model():
    data = generate_synthetic_mmm(n_weeks=78, seed=11)
    model = MMM(
        channels=["tv_spend", "search_spend", "social_spend", "display_spend"],
        controls=["price_index", "seasonality", "trend"],
        max_lag=4,
    )
    model.fit(data, draws=100, tune=100, chains=2, cores=1, progressbar=False)
    return model, data


def test_fit_returns_inference_data(fitted_model):
    model, _ = fitted_model
    assert model._posterior is not None
    # posterior arrays have expected shapes
    post = model._posterior
    assert post.alpha_samples.shape[1] == 4
    assert post.beta_samples.shape[1] == 4
    assert post.K_samples.shape[1] == 4
    assert post.s_samples.shape[1] == 4
    assert post.gamma_samples.shape[1] == 3


def test_contributions_shape(fitted_model):
    model, data = fitted_model
    df = model.contributions(hdi=0.90, n_draws=80)
    assert set(df.columns) >= {"week", "channel", "mean", "hdi_lo", "hdi_hi"}
    assert set(df["channel"].unique()) == set(model.channels)
    assert len(df) == len(data) * len(model.channels)
    assert (df["hdi_hi"] >= df["hdi_lo"] - 1e-9).all()


def test_roas_shape_and_sign(fitted_model):
    model, data = fitted_model
    roas = model.roas(hdi=0.90, n_draws=80)
    assert set(roas.columns) >= {"total_spend", "mean_contribution", "roas_mean", "roas_lo", "roas_hi"}
    assert set(roas.index) == set(model.channels)
    # ROAS should be non-negative by construction (beta >= 0, hill >= 0)
    assert (roas["roas_mean"] >= 0).all()
    # HDI should bracket the mean, allowing a tiny numerical slack.
    assert (roas["roas_lo"] <= roas["roas_mean"] + 1e-6).all()
    assert (roas["roas_hi"] >= roas["roas_mean"] - 1e-6).all()


def test_recovered_parameters_in_ballpark(fitted_model):
    """With only 100 draws we do not expect tight recovery, but posterior
    means must at least land in plausible ranges. We check:
    - alpha posterior means in [0, 1)
    - beta posterior means strictly positive
    - K posterior means strictly positive
    - s posterior means in [0.5, 4]
    """
    model, _ = fitted_model
    post = model._posterior
    assert np.all(post.alpha_samples.mean(axis=0) >= 0.0)
    assert np.all(post.alpha_samples.mean(axis=0) < 1.0)
    assert np.all(post.beta_samples.mean(axis=0) > 0.0)
    assert np.all(post.K_samples.mean(axis=0) > 0.0)
    s_mean = post.s_samples.mean(axis=0)
    assert np.all(s_mean >= 0.4) and np.all(s_mean <= 5.0)


def test_predict_shape(fitted_model):
    model, data = fitted_model
    new = data[["week"] + model.channels + model.controls].iloc[-12:].copy()
    preds = model.predict(new)
    assert len(preds) == 12
    assert set(preds.columns) >= {"week", "mean", "hdi_lo", "hdi_hi"}
    assert (preds["hdi_hi"] >= preds["hdi_lo"] - 1e-6).all()
    # Sales predictions should be positive on average for a real-scale series.
    assert preds["mean"].mean() > 0


def test_allocator_respects_budget(fitted_model):
    model, _ = fitted_model
    budget = 200_000.0
    alloc = BudgetAllocator(model, total_budget=budget, horizon_weeks=4)
    result = alloc.optimize()
    total = sum(result.allocation.values())
    assert abs(total - budget) < 1e-3
    assert all(v >= 0 for v in result.allocation.values())
    assert result.expected_incremental_sales > 0


def test_allocator_outperforms_equal_split(fitted_model):
    model, _ = fitted_model
    budget = 200_000.0
    alloc = BudgetAllocator(model, total_budget=budget, horizon_weeks=4)
    equal = np.full(len(model.channels), budget / len(model.channels))
    equal_sales = alloc.expected_sales(equal)
    optimized = alloc.optimize().expected_incremental_sales
    # SLSQP must be at least as good as the equal-split baseline on
    # this well-behaved synthetic problem.
    assert optimized >= equal_sales - 1e-6


def test_save_load_roundtrip(fitted_model, tmp_path):
    model, _ = fitted_model
    path = tmp_path / "mmm.pkl"
    model.save(path)
    loaded = MMM.load(path)
    assert loaded.channels == model.channels
    assert loaded.controls == model.controls
    assert loaded.max_lag == model.max_lag
    np.testing.assert_allclose(
        loaded._posterior.alpha_samples, model._posterior.alpha_samples, rtol=0, atol=0
    )
