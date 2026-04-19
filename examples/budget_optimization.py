"""Budget allocation on top of a fitted MMM.

Loads the model saved by ``quickstart.py`` (or refits if no cache is
present), then allocates a $500k four-week budget across channels.
Prints the optimal split, the expected incremental sales with 90%
credible interval, and a comparison against an equal split.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from bayesian_mmm import MMM, BudgetAllocator, generate_synthetic_mmm


def _load_or_fit(cache: Path) -> MMM:
    if cache.exists():
        print(f"Loading fitted model from {cache}")
        return MMM.load(cache)
    print("No cached model found, fitting from scratch (this may take a minute)...")
    data = generate_synthetic_mmm(n_weeks=104, seed=7)
    model = MMM(
        channels=["tv_spend", "search_spend", "social_spend", "display_spend"],
        controls=["price_index", "seasonality", "trend"],
        max_lag=6,
    )
    model.fit(data, draws=200, tune=200, chains=2, cores=1, progressbar=False)
    model.save(cache)
    return model


def main() -> None:
    cache = Path(__file__).resolve().parent / "mmm_fit.pkl"
    model = _load_or_fit(cache)

    total_budget = 500_000.0
    horizon_weeks = 4

    allocator = BudgetAllocator(
        model,
        total_budget=total_budget,
        horizon_weeks=horizon_weeks,
    )

    equal_alloc = np.full(len(model.channels), total_budget / len(model.channels))
    equal_sales = allocator.expected_sales(equal_alloc)

    print(f"Total budget: ${total_budget:,.0f} over {horizon_weeks} weeks")
    print()
    print("Baseline (equal split):")
    for ch, a in zip(model.channels, equal_alloc):
        print(f"  {ch:<14} ${a:>10,.0f}")
    print(f"  Expected incremental sales: ${equal_sales:,.0f}")
    print()

    print("Running SLSQP optimiser...")
    result = allocator.optimize(with_uncertainty=True, n_draws=300)
    print()
    print("Optimal allocation:")
    print(result.to_frame().round(3).to_string())
    print()
    uplift = result.expected_incremental_sales - equal_sales
    uplift_pct = uplift / equal_sales * 100 if equal_sales > 0 else float("nan")
    print(f"Expected incremental sales: ${result.expected_incremental_sales:,.0f}")
    if result.incremental_sales_hdi is not None:
        lo, hi = result.incremental_sales_hdi
        print(f"  90% credible interval    : ${lo:,.0f} .. ${hi:,.0f}")
    print(f"Uplift vs equal split       : ${uplift:,.0f} ({uplift_pct:+.1f}%)")
    print()

    print("Cross-check: brute-force grid search...")
    grid_result = allocator.grid_search(steps_per_axis=6)
    diff = result.expected_incremental_sales - grid_result.expected_incremental_sales
    print(f"  Grid best:    ${grid_result.expected_incremental_sales:,.0f}")
    print(f"  SLSQP - grid: ${diff:,.0f}  (SLSQP should be equal or better)")


if __name__ == "__main__":
    main()
