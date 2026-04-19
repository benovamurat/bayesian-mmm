"""Budget allocation on top of a fitted :class:`MMM`.

Given posterior samples of the adstock and saturation parameters, the
allocator searches for the channel split that maximises expected
incremental sales over a planning horizon, subject to a total-budget
constraint. Two search strategies are available:

- ``optimize()`` uses ``scipy.optimize.minimize`` with SLSQP. Fast and
  accurate when the response surface is well-behaved.
- ``grid_search()`` is a brute-force simplex sweep. Slower but robust
  against local minima, and useful for validating the optimizer.

The response surface is computed from the posterior mean (or, if
``use_samples=True``, the full posterior) so uncertainty in the
parameters can propagate into the allocation. The trade-off is clear:
the mean surface is cheap and stable; the full-posterior surface is
slower and less smooth but produces credible intervals on uplift.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from bayesian_mmm.transforms import adstock as np_adstock
from bayesian_mmm.transforms import hill as np_hill


@dataclass
class AllocationResult:
    """Return value of :meth:`BudgetAllocator.optimize` and friends."""

    total_budget: float
    horizon_weeks: int
    allocation: Dict[str, float]
    expected_incremental_sales: float
    incremental_sales_hdi: Optional[tuple] = None
    method: str = "slsqp"

    def to_frame(self) -> pd.DataFrame:
        """Pretty-print as a DataFrame with channel-level allocation and share."""
        rows = []
        total = self.total_budget
        for ch, spend in self.allocation.items():
            rows.append({
                "channel": ch,
                "allocated_spend": spend,
                "share": spend / total if total > 0 else 0.0,
            })
        return pd.DataFrame(rows).set_index("channel")


class BudgetAllocator:
    """Allocate a fixed budget across a fitted MMM's channels.

    Parameters
    ----------
    model : MMM
        A fitted :class:`bayesian_mmm.MMM` instance.
    total_budget : float
        Budget to spend, denominated in the same units as the channel
        spends the model was fitted on.
    horizon_weeks : int, default 4
        Number of weeks the budget is spread over. Spend is assumed
        uniform within the horizon; the allocator only chooses the
        split across channels. For multi-week non-uniform schedules,
        call :meth:`MMM.predict` directly.
    """

    def __init__(self, model, total_budget: float, horizon_weeks: int = 4) -> None:
        self.model = model
        self.total_budget = float(total_budget)
        self.horizon_weeks = int(horizon_weeks)
        if self.total_budget <= 0:
            raise ValueError("total_budget must be positive")
        if self.horizon_weeks <= 0:
            raise ValueError("horizon_weeks must be positive")
        post = model._require_fit()
        self._post = post
        self._C = len(post.channels)

        # Cache posterior means for the fast surface.
        self._alpha_mean = post.alpha_samples.mean(axis=0)
        self._K_mean = post.K_samples.mean(axis=0)
        self._s_mean = post.s_samples.mean(axis=0)
        self._beta_mean = post.beta_samples.mean(axis=0)
        self._scale_media = post.scale_media
        self._scale_sales = post.scale_sales
        self._max_lag = post.max_lag

    # -------------------------------------------------------- surface
    def _weekly_spend(self, allocation: np.ndarray) -> np.ndarray:
        """Broadcast a per-channel total into a (T, C) weekly spend matrix."""
        return np.tile(allocation / self.horizon_weeks, (self.horizon_weeks, 1))

    def expected_sales(self, allocation: np.ndarray) -> float:
        """Posterior-mean expected incremental sales for an allocation.

        Uses the posterior-mean transform parameters for speed.
        """
        allocation = np.asarray(allocation, dtype=float)
        if allocation.shape != (self._C,):
            raise ValueError(f"allocation must have shape ({self._C},)")
        if np.any(allocation < 0):
            raise ValueError("allocations must be non-negative")
        spend = self._weekly_spend(allocation) / self._scale_media
        adstocked = np_adstock(spend, alpha=self._alpha_mean, L=self._max_lag, normalize=True)
        saturated = np_hill(adstocked, K=self._K_mean, s=self._s_mean)
        media = saturated * self._beta_mean
        return float(media.sum() * self._scale_sales)

    def _expected_sales_samples(self, allocation: np.ndarray, n_draws: int = 300) -> np.ndarray:
        """Posterior samples of expected incremental sales for an allocation."""
        post = self._post
        total = post.beta_samples.shape[0]
        n_draws = min(n_draws, total)
        rng = np.random.default_rng(0)
        idx = rng.choice(total, size=n_draws, replace=False)
        spend = self._weekly_spend(allocation) / self._scale_media
        out = np.empty(n_draws, dtype=float)
        for i, j in enumerate(idx):
            adstocked = np_adstock(
                spend, alpha=post.alpha_samples[j], L=self._max_lag, normalize=True
            )
            saturated = np_hill(adstocked, K=post.K_samples[j], s=post.s_samples[j])
            media = saturated * post.beta_samples[j]
            out[i] = media.sum() * self._scale_sales
        return out

    # --------------------------------------------------------- search
    def optimize(
        self,
        x0: Optional[np.ndarray] = None,
        with_uncertainty: bool = False,
        n_draws: int = 200,
    ) -> AllocationResult:
        """Gradient-free optimisation with SLSQP under a budget constraint."""
        C = self._C
        if x0 is None:
            x0 = np.full(C, self.total_budget / C)
        bounds = [(0.0, self.total_budget) for _ in range(C)]
        constraints = ({"type": "eq", "fun": lambda a: a.sum() - self.total_budget},)

        def neg_sales(a: np.ndarray) -> float:
            return -self.expected_sales(np.clip(a, 0.0, None))

        result = minimize(
            neg_sales,
            x0=x0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 200, "ftol": 1e-7},
        )
        alloc = np.clip(result.x, 0.0, None)
        # SLSQP occasionally drifts off the budget constraint; renormalise.
        if alloc.sum() > 0:
            alloc = alloc * (self.total_budget / alloc.sum())

        allocation = {ch: float(alloc[i]) for i, ch in enumerate(self._post.channels)}
        expected = self.expected_sales(alloc)
        hdi = None
        if with_uncertainty:
            samples = self._expected_sales_samples(alloc, n_draws=n_draws)
            hdi = (float(np.quantile(samples, 0.05)), float(np.quantile(samples, 0.95)))
        return AllocationResult(
            total_budget=self.total_budget,
            horizon_weeks=self.horizon_weeks,
            allocation=allocation,
            expected_incremental_sales=expected,
            incremental_sales_hdi=hdi,
            method="slsqp",
        )

    def grid_search(self, steps_per_axis: int = 11) -> AllocationResult:
        """Brute-force simplex sweep. Robust baseline for the optimiser.

        For ``C`` channels with ``steps_per_axis`` grid points per channel,
        the search evaluates ``O(steps^(C-1))`` candidate allocations.
        Keep ``steps_per_axis`` modest for more than four channels.
        """
        C = self._C
        if steps_per_axis < 2:
            raise ValueError("steps_per_axis must be >= 2")
        axis = np.linspace(0.0, 1.0, steps_per_axis)
        # Recursively enumerate simplex points summing to 1.
        def enumerate_simplex(c_left: int) -> List[List[float]]:
            if c_left == 1:
                return [[1.0]]
            results: List[List[float]] = []
            for v in axis:
                for rest in enumerate_simplex(c_left - 1):
                    total = v + sum(rest) * (1.0 - v)
                    if abs(total - 1.0) < 1e-9:
                        results.append([v] + [r * (1.0 - v) for r in rest])
            return results

        # For large C the recursive simplex is exponential; cap at 5.
        if C > 5:
            # Use random simplex samples instead.
            rng = np.random.default_rng(123)
            n_samples = 20_000
            draws = rng.dirichlet(alpha=np.ones(C), size=n_samples)
        else:
            # Simple tensor-product grid, normalised to the simplex.
            mesh = np.meshgrid(*[axis] * C, indexing="ij")
            flat = np.stack([m.ravel() for m in mesh], axis=1)
            flat = flat[flat.sum(axis=1) > 0]
            draws = flat / flat.sum(axis=1, keepdims=True)
            # Deduplicate roughly.
            draws = np.unique(np.round(draws, 3), axis=0)

        best_val = -np.inf
        best_alloc = np.full(C, self.total_budget / C)
        for share in draws:
            alloc = share * self.total_budget
            val = self.expected_sales(alloc)
            if val > best_val:
                best_val = val
                best_alloc = alloc
        allocation = {ch: float(best_alloc[i]) for i, ch in enumerate(self._post.channels)}
        return AllocationResult(
            total_budget=self.total_budget,
            horizon_weeks=self.horizon_weeks,
            allocation=allocation,
            expected_incremental_sales=float(best_val),
            method="grid",
        )

    def response_curve(self, channel: str, n_points: int = 40, max_multiplier: float = 3.0) -> pd.DataFrame:
        """Marginal response curve for one channel, holding others at their mean."""
        if channel not in self._post.channels:
            raise KeyError(f"unknown channel: {channel}")
        c_idx = self._post.channels.index(channel)
        spends = np.linspace(0.0, self._scale_media[c_idx] * max_multiplier * self.horizon_weeks, n_points)
        base_alloc = self._scale_media * self.horizon_weeks  # approximate each channel at its historical average
        out_mean = []
        out_lo = []
        out_hi = []
        for s in spends:
            alloc = base_alloc.copy()
            alloc[c_idx] = s
            samples = self._expected_sales_samples(alloc, n_draws=100)
            out_mean.append(samples.mean())
            out_lo.append(np.quantile(samples, 0.05))
            out_hi.append(np.quantile(samples, 0.95))
        return pd.DataFrame({
            "channel_spend": spends,
            "expected_sales_mean": out_mean,
            "expected_sales_lo": out_lo,
            "expected_sales_hi": out_hi,
        })
