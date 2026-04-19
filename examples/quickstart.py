"""End-to-end quickstart for the Bayesian MMM.

Generates two years of synthetic weekly data with four media channels
and a handful of controls, fits the model, and prints ROAS plus a
contribution summary. Also writes a trace plot and a posterior
predictive plot to ``figures/``.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from bayesian_mmm import MMM, generate_synthetic_mmm


FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    print("Generating 104 weeks of synthetic MMM data...")
    data = generate_synthetic_mmm(n_weeks=104, seed=7)
    print(f"  rows={len(data)}, channels={data.attrs['channels']}")
    print(f"  sales range: {data['sales'].min():,.0f} .. {data['sales'].max():,.0f}")
    print()

    model = MMM(
        channels=["tv_spend", "search_spend", "social_spend", "display_spend"],
        controls=["price_index", "seasonality", "trend"],
        max_lag=6,
    )

    print("Fitting NUTS sampler (200 tune + 200 draws, 2 chains)...")
    idata = model.fit(
        data,
        draws=200,
        tune=200,
        chains=2,
        cores=1,
        target_accept=0.92,
        progressbar=False,
    )
    print()

    print("ROAS posterior (90% HDI):")
    roas = model.roas(hdi=0.90).round(3)
    roas_display = roas.copy()
    roas_display["total_spend"] = roas_display["total_spend"].apply(lambda v: f"${v:,.0f}")
    roas_display["mean_contribution"] = roas_display["mean_contribution"].apply(lambda v: f"${v:,.0f}")
    print(roas_display.to_string())
    print()

    print("Total contribution vs ground truth:")
    gt = data.attrs["ground_truth"]
    rows = []
    for ch in model.channels:
        rows.append({
            "channel": ch,
            "model_contribution": roas.loc[ch, "mean_contribution"],
            "truth_contribution": gt[ch]["total_contribution"],
            "model_roas": roas.loc[ch, "roas_mean"],
            "truth_roas": gt[ch]["roas"],
        })
    comp = pd.DataFrame(rows).set_index("channel")
    print(comp.round(3).to_string())
    print()

    contrib = model.contributions(hdi=0.90, n_draws=300)
    weekly_mean = contrib.groupby("channel")["mean"].sum()
    print("Weekly aggregate contribution per channel:")
    print(weekly_mean.round(0).apply(lambda v: f"${v:,.0f}").to_string())
    print()

    # Posterior predictive check: compare fitted to observed.
    ppc = model.posterior_predictive(n_draws=200)
    resid = ppc["y_observed"] - ppc["y_mean"]
    print("Posterior-predictive check (training fit):")
    print(f"  observed mean: {ppc['y_observed'].mean():,.0f}")
    print(f"  fitted   mean: {ppc['y_mean'].mean():,.0f}")
    print(f"  residual std:  {resid.std():,.0f}")
    print(f"  coverage (obs within 90% PPI): "
          f"{np.mean((ppc['y_observed'] >= ppc['y_lo']) & (ppc['y_observed'] <= ppc['y_hi'])):.1%}")
    print()

    # Try to save a simple traceplot. ArviZ / matplotlib failures here
    # must not break the quickstart, so we guard them.
    try:
        import arviz as az
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        axes = az.plot_trace(idata, var_names=["alpha", "beta"], compact=True)
        fig = axes.ravel()[0].figure if hasattr(axes, "ravel") else axes[0][0].figure
        fig.tight_layout()
        out = FIG_DIR / "traceplot.png"
        fig.savefig(out, dpi=120)
        plt.close(fig)
        print(f"Wrote trace plot -> {out}")

        fig, ax = plt.subplots(figsize=(10, 4))
        weeks = data["week"].values
        ax.plot(weeks, ppc["y_observed"], label="observed", color="black", lw=1.2)
        ax.plot(weeks, ppc["y_mean"], label="posterior mean", color="#1e3a5f", lw=1.2)
        ax.fill_between(weeks, ppc["y_lo"], ppc["y_hi"], color="#1e3a5f", alpha=0.2, label="90% PPI")
        ax.legend()
        ax.set_ylabel("sales")
        ax.set_title("Posterior predictive fit")
        fig.tight_layout()
        ppc_out = FIG_DIR / "posterior_predictive.png"
        fig.savefig(ppc_out, dpi=120)
        plt.close(fig)
        print(f"Wrote PPC plot    -> {ppc_out}")
    except Exception as exc:  # noqa: BLE001
        print(f"Skipped plotting ({exc!r})")

    # Persist the fitted model for the budget_optimization example.
    save_path = Path(__file__).resolve().parent / "mmm_fit.pkl"
    model.save(save_path)
    print(f"Saved fitted model -> {save_path}")


if __name__ == "__main__":
    main()
