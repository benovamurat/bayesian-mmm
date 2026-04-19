"""Bayesian Marketing Mix Model.

A compact, dependency-light toolkit for fitting privacy-first marketing
mix models. Implements geometric adstock with peak lag, Hill saturation,
full Bayesian regression via PyMC, posterior contribution decomposition,
ROAS estimation with credible intervals, and a budget allocator.

Quickstart:
    >>> from bayesian_mmm import generate_synthetic_mmm, MMM
    >>> data = generate_synthetic_mmm(n_weeks=104, seed=7)
    >>> model = MMM(
    ...     channels=["tv_spend", "search_spend", "social_spend", "display_spend"],
    ...     controls=["price_index", "seasonality", "trend"],
    ... )
    >>> idata = model.fit(data, draws=500, tune=500)
    >>> print(model.roas())
"""

from bayesian_mmm._version import __version__
from bayesian_mmm.transforms import adstock, hill, log_saturation
from bayesian_mmm.data import generate_synthetic_mmm
from bayesian_mmm.model import MMM
from bayesian_mmm.allocator import BudgetAllocator

__all__ = [
    "__version__",
    "adstock",
    "hill",
    "log_saturation",
    "generate_synthetic_mmm",
    "MMM",
    "BudgetAllocator",
]
