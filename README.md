# Bayesian Marketing Mix Model

Privacy-first marketing measurement in roughly 900 lines of Python: adstock, Hill saturation, a PyMC-backed Bayesian regression, posterior contribution decomposition, ROAS with credible intervals, and a budget allocator on top of the posterior.

![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![PyMC](https://img.shields.io/badge/PyMC-5.10%2B-orange.svg)

## What this is

A small, self-contained reference implementation of a modern Bayesian Marketing Mix Model (MMM). It takes weekly aggregate spend and sales, fits a full posterior over adstock decay, Hill saturation, channel betas and control coefficients, and returns per-week contribution decompositions and ROAS with credible intervals. A grid + SLSQP budget allocator sits on top of the posterior so you can turn the model's curves into decisions.

The codebase is deliberately compact. It prioritises readability, reproducibility and the ability to run from a clean checkout with synthetic data in under a minute. It is not a replacement for production tooling such as Robyn or Meridian; it is the smallest complete thing that runs.

## Why this exists

Apple's ATT, Chrome's third-party cookie deprecation, and the EU's DMA have broken deterministic attribution. Multi-touch attribution was always statistically suspect; it is now also unobservable. The industry is rediscovering the measurement idea it abandoned in the early 2000s: fit a regression on aggregate time-series data, use carryover and saturation transforms to handle the non-linearities, and treat the result as a decision aid rather than a truth oracle.

The [Marketing Mix Modeling in the Privacy-First Era](https://productphilosophy.com/articles/marketing-mix-modeling-privacy-first-era) essay argues that the 1960s measurement instinct — observe aggregates, be honest about what you cannot see, and calibrate against controlled experiments — was ahead of its time. This repository is the minimal working companion: enough code to run the full pipeline end-to-end on synthetic data, and enough structure to swap in real data without rewriting anything.

## Install

```bash
git clone https://github.com/benovamurat/bayesian-mmm.git
cd bayesian-mmm
pip install -e ".[mcmc]"
```

The `[mcmc]` extra pulls `pymc>=5.10` and `arviz>=0.16`. For the lightweight transforms-only install, drop the extra.

## Quickstart

```python
from bayesian_mmm import MMM, generate_synthetic_mmm

data = generate_synthetic_mmm(n_weeks=104, seed=7)

model = MMM(
    channels=["tv_spend", "search_spend", "social_spend", "display_spend"],
    controls=["price_index", "seasonality", "trend"],
    max_lag=6,
)

model.fit(data, draws=200, tune=200, chains=2, cores=1)

print(model.roas(hdi=0.90).round(3))
print(model.contributions(hdi=0.90).head())
```

A runnable version with plotting and a posterior-predictive check lives in `examples/quickstart.py`. From a clean checkout:

```bash
pip install -e ".[mcmc]"
python examples/quickstart.py
```

NUTS sampling typically finishes in under a minute on a laptop for the 104-week default dataset.

## Method

The model treats weekly sales as

$$
y_t = \alpha_0 + \sum_{c=1}^{C} \beta_c \cdot H\!\big(w_{c,t};\, K_c, s_c\big) \;+\; \mathbf{Z}_t\, \boldsymbol{\gamma} \;+\; \varepsilon_t, \qquad \varepsilon_t \sim \mathcal{N}(0, \sigma^2)
$$

with two non-linear transforms applied to each channel before it enters the regression.

**Geometric adstock with optional peak lag.** For a spend series $x_c$,

$$
w(t, L, \alpha) = \frac{\sum_{\ell=0}^{L} \alpha^{\,|\ell - p|}\, x(t - \ell)}{Z}, \qquad Z = \sum_{\ell=0}^{L} \alpha^{\,|\ell - p|}
$$

with $\alpha \in [0, 1)$ the decay rate, $L$ the kernel length in weeks, and $p$ the peak lag (zero for pure decay, non-zero for delayed-peak channels like TV branding). The kernel is sum-normalised so that a constant spend maps to a constant adstock.

**Hill saturation** captures diminishing returns:

$$
H(x) = \frac{x^s}{x^s + K^s}
$$

where $K$ is the half-saturation spend and $s$ the steepness. An alternative `log_saturation(x, kappa)` is provided for channels where the S-shape is not appropriate.

**Priors.** Channel transform parameters are all latent and estimated from the data:

- $\alpha_c \sim \text{Beta}(2, 3)$ — centred near 0.4 with moderate mass in the long-decay tail.
- $K_c \sim \text{HalfNormal}(1.5)$ in scaled units — the spend scale is normalised to unit mean at fit time.
- $s_c \sim \text{Gamma}(3, 2)$ — centred near 1.5, pushing away from degenerate `s=0` behaviour.
- $\beta_c \sim \text{HalfNormal}(1.0)$ in scaled units — the positivity constraint is a deliberate editorial choice; see the Limitations section.
- Control coefficients $\gamma_k \sim \text{Normal}(0, 0.5)$ on standardised inputs.
- Intercept $\alpha_0 \sim \text{Normal}(1, 0.5)$; residual $\sigma \sim \text{HalfNormal}(0.3)$.

Sales are rescaled to unit mean before fitting so these priors are scale-free. The rescaling is inverted whenever posteriors are reported back to the user.

## Budget allocator

```python
from bayesian_mmm import BudgetAllocator

allocator = BudgetAllocator(model, total_budget=500_000, horizon_weeks=4)
result = allocator.optimize(with_uncertainty=True)
print(result.to_frame())
print(f"Expected incremental sales: ${result.expected_incremental_sales:,.0f}")
print(f"90% CI: ${result.incremental_sales_hdi[0]:,.0f} .. ${result.incremental_sales_hdi[1]:,.0f}")
```

`BudgetAllocator.optimize()` runs SLSQP on the posterior-mean response surface. `BudgetAllocator.grid_search(steps_per_axis=6)` runs a brute-force simplex sweep for cross-validation. Pass `with_uncertainty=True` to propagate the full posterior through the chosen allocation; this costs one pass per draw and returns a 90% credible interval on incremental sales.

See `examples/budget_optimization.py` for a full run, including a comparison against an equal-split baseline.

## API reference

| Symbol | Module | What it does |
|---|---|---|
| `adstock(x, alpha, L, peak, normalize)` | `transforms` | Finite-window geometric adstock with optional peak lag. |
| `hill(x, K, s)` | `transforms` | Hill dose-response saturation. |
| `log_saturation(x, kappa)` | `transforms` | Concave log alternative to Hill. |
| `inverse_hill(y, K, s)` | `transforms` | Back-solve spend from a target response share. |
| `generate_synthetic_mmm(n_weeks, seed, ...)` | `data` | Synthetic weekly dataset with ground-truth contributions in `df.attrs`. |
| `MMM(channels, controls, max_lag, target)` | `model` | Bayesian MMM with NUTS sampler. |
| `MMM.fit(data, draws, tune, chains, ...)` | `model` | Fit the model; returns `arviz.InferenceData`. |
| `MMM.contributions(hdi, n_draws)` | `model` | Per-week, per-channel contribution with HDI. |
| `MMM.roas(hdi, n_draws)` | `model` | Posterior ROAS table per channel. |
| `MMM.predict(new_spend, controls, n_draws)` | `model` | Posterior-predictive sales for an alternate plan. |
| `MMM.posterior_predictive(n_draws)` | `model` | Training-set PPC summary. |
| `MMM.save(path)` / `MMM.load(path)` | `model` | Pickle a fitted model. |
| `BudgetAllocator(model, total_budget, horizon_weeks)` | `allocator` | Allocator over a fitted MMM. |
| `BudgetAllocator.optimize(with_uncertainty)` | `allocator` | SLSQP search on the response surface. |
| `BudgetAllocator.grid_search(steps_per_axis)` | `allocator` | Brute-force simplex sweep. |
| `BudgetAllocator.response_curve(channel)` | `allocator` | Marginal response curve with 90% CI. |

## Results

From `python examples/quickstart.py` on the default synthetic data (104 weeks, 200 tune + 200 draws, 2 chains):

```
Generating 104 weeks of synthetic MMM data...
  rows=104, channels=['tv_spend', 'search_spend', 'social_spend', 'display_spend']
  sales range: 290,674 .. 429,515

Fitting NUTS sampler (200 tune + 200 draws, 2 chains)...

ROAS posterior (90% HDI):
              total_spend mean_contribution  roas_mean  roas_lo  roas_hi
channel
tv_spend       $4,420,571        $4,142,596      0.937    0.305    2.326
search_spend   $2,249,097        $2,415,528      1.074    0.082    2.990
social_spend   $1,797,639        $2,597,327      1.445    0.236    4.158
display_spend  $1,006,122        $2,344,802      2.331    0.161    8.471

Posterior-predictive check (training fit):
  observed mean: 352,945
  fitted   mean: 354,641
  residual std:  11,064
  coverage (obs within 90% PPI): 100.0%
```

Two features of this output are worth calling out. First, the posterior intervals are wide — this is honest uncertainty, not a defect. With 104 weeks and 13 estimated parameters, the data do not pin the response surface down tightly, and any MMM that shows you narrow intervals on this much data is overconfident. Second, the budget allocator only finds a 0.3% uplift over an equal split on the fitted model, because the fitted means flatten differences in true ROAS. Running the example with more draws (`draws=1000, tune=1000`) narrows the intervals and sharpens the allocator's recommendation.

## Limitations

**Identifiability of adstock plus saturation.** Three transform parameters per channel ($\alpha$, $K$, $s$) and a fourth for the coefficient is a lot of latent structure. With 104 weekly observations and four channels you are estimating 16 channel parameters plus controls. The posterior has real ridges along which $\alpha$ trades off against $K$ — many combinations produce very similar likelihoods. Priors matter here; the defaults are weakly informative but not free. Check for ridges by looking at the pairwise posterior plots `arviz.plot_pair(idata, var_names=["alpha", "K"])`.

**Informative priors are a feature, not a bug.** The positive-sign constraint on $\beta_c$ reflects a modelling choice: channels with negative incremental ROAS usually indicate broken creative or bad attribution data, not negative causal effects. If you genuinely need to model a channel that might hurt sales, switch $\beta_c$ to a `Normal(0, 1)` prior and be explicit about it.

**Aggregation bias.** Weekly national aggregates smooth over geographic and creative heterogeneity. If your channels have very different regional footprints, a hierarchical geo-level MMM (per-DMA random effects) will recover cleaner estimates, at the cost of much more data and sampling time.

**Calibration against experiments.** No statistical technique substitutes for randomised incrementality tests. Use the posterior here to plan experiments, then recalibrate the priors (or, ideally, run a geo-holdout loss layer) once results come back. The model is an input to decision-making; it is not the decision.

## References

- Jin, Y., Wang, Y., Sun, Y., Chan, D., & Koehler, J. (2017). *Bayesian Methods for Media Mix Modeling with Carryover and Shape Effects.* Google Research Technical Report. The canonical reference for the adstock-and-Hill specification used here.
- Chan, D., & Perry, M. (2017). *Challenges and Opportunities in Media Mix Modeling.* Google Research Technical Report. Practitioner-oriented survey of the identifiability and calibration issues that motivate Bayesian MMM.
- Hanssens, D. M., Parsons, L. J., & Schultz, R. L. (2003). *Market Response Models: Econometric and Time Series Analysis* (2nd ed.). Kluwer. The standard econometric reference for response-function modelling; covers adstock history and specification choices.
- Brodersen, K. H., Gallusser, F., Koehler, J., Remy, N., & Scott, S. L. (2015). Inferring causal impact using Bayesian structural time-series models. *The Annals of Applied Statistics*, 9(1), 247-274. Introduces the BSTS counterfactual framework widely used alongside MMM.
- Meta Open Source. (2022). *Robyn: Continuous and semi-automated MMM built with ridge regression and evolutionary optimization.* GitHub repository. The best-known frequentist open-source MMM; useful contrast to the fully-Bayesian approach here.
- Orduz, J. et al. (2023). *PyMC-Marketing: Bayesian Marketing Analytics in Python.* PyMC Labs. Production-grade extension of the same ideas, with geo-level hierarchies and saturation experimentation baked in.

## Citation

If this code helps you, please cite it:

```bibtex
@software{ova_bayesian_mmm_2026,
  author  = {Murat Ova},
  title   = {Bayesian Marketing Mix Model},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/benovamurat/bayesian-mmm},
  note    = {Companion to \url{https://productphilosophy.com/articles/marketing-mix-modeling-privacy-first-era}}
}
```

## License

MIT. See `LICENSE`.

Copyright 2026 Murat Ova.
