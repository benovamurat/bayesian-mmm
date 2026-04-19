"""Bayesian Marketing Mix Model.

The model couples geometric adstock with Hill saturation under a linear
regression likelihood. All transforms are re-implemented symbolically in
PyTensor so that the transform parameters (``alpha``, ``K``, ``s``) are
themselves posteriors rather than fixed hyperparameters. This is the
main departure from hyperparameter-optimisation approaches such as
Robyn, and the reason the joint identification problem is delicate.

The code is deliberately compact. It is intended for mid-market MMM
work with four to eight channels, 104 to 156 weeks of data, and a
short iteration cycle. For production workloads at scale, swap the
NUTS sampler for numpyro/JAX by passing ``nuts_sampler="numpyro"``.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from bayesian_mmm.transforms import adstock as np_adstock
from bayesian_mmm.transforms import hill as np_hill


@dataclass
class MMMPosterior:
    """Posterior summaries used by ``contributions()`` and ``roas()``."""

    channels: List[str]
    controls: List[str]
    beta_samples: np.ndarray            # (draws, C)
    alpha_samples: np.ndarray           # (draws, C)
    K_samples: np.ndarray               # (draws, C)
    s_samples: np.ndarray               # (draws, C)
    gamma_samples: np.ndarray           # (draws, K) control coefficients
    intercept_samples: np.ndarray       # (draws,)
    sigma_samples: np.ndarray           # (draws,)
    scale_media: np.ndarray             # (C,) scalar used to rescale spend
    scale_sales: float                  # scalar used to rescale sales
    max_lag: int


class MMM:
    """Bayesian Marketing Mix Model.

    Parameters
    ----------
    channels : sequence of str
        Column names of the media spend inputs. These will be adstocked
        and saturated.
    controls : sequence of str
        Column names of non-media regressors (price, seasonality, trend,
        holiday dummies, etc.). Entered linearly with a Normal prior.
    max_lag : int, default 8
        Adstock kernel length in weeks. Eight captures the long tail of
        TV and podcast decay without over-parameterising short channels.
    target : str, default "sales"
        Name of the dependent variable column.
    """

    def __init__(
        self,
        channels: Sequence[str],
        controls: Sequence[str] = (),
        max_lag: int = 8,
        target: str = "sales",
    ) -> None:
        if not channels:
            raise ValueError("MMM requires at least one channel")
        self.channels: List[str] = list(channels)
        self.controls: List[str] = list(controls)
        self.max_lag: int = int(max_lag)
        self.target: str = target
        self._posterior: Optional[MMMPosterior] = None
        self._idata = None
        self._data: Optional[pd.DataFrame] = None

    # --------------------------------------------------------------- fit
    def fit(
        self,
        data: pd.DataFrame,
        draws: int = 1000,
        tune: int = 1000,
        chains: int = 2,
        cores: int = 1,
        target_accept: float = 0.9,
        random_seed: Optional[int] = 42,
        progressbar: bool = True,
        nuts_sampler: str = "pymc",
    ):
        """Fit the MMM via NUTS.

        Returns the full ``arviz.InferenceData`` object; a compact
        summary is also cached on the instance for ``contributions()``
        and ``roas()``.
        """
        import pymc as pm
        import pytensor.tensor as pt

        self._data = data.copy()
        missing = [c for c in self.channels + self.controls + [self.target] if c not in data.columns]
        if missing:
            raise KeyError(f"data is missing required columns: {missing}")

        X_media = data[self.channels].to_numpy(dtype=float)
        X_ctrl = data[self.controls].to_numpy(dtype=float) if self.controls else np.zeros((len(data), 0))
        y = data[self.target].to_numpy(dtype=float)
        T, C = X_media.shape
        K = X_ctrl.shape[1]

        # Rescale for numerical stability. Priors below assume data in
        # roughly unit scale.
        scale_media = X_media.mean(axis=0) + 1e-9
        X_media_scaled = X_media / scale_media
        scale_sales = y.mean() + 1e-9
        y_scaled = y / scale_sales

        # Standardise controls so their priors are interpretable.
        ctrl_mean = X_ctrl.mean(axis=0) if K else np.zeros(0)
        ctrl_sd = X_ctrl.std(axis=0) + 1e-9 if K else np.ones(0)
        X_ctrl_scaled = (X_ctrl - ctrl_mean) / ctrl_sd if K else X_ctrl

        L = self.max_lag

        with pm.Model() as model:
            # Channel-level transform parameters
            alpha = pm.Beta("alpha", alpha=2.0, beta=3.0, shape=C)
            K_sat = pm.HalfNormal("K", sigma=1.5, shape=C)
            s_shape = pm.Gamma("s", alpha=3.0, beta=2.0, shape=C)
            beta = pm.HalfNormal("beta", sigma=1.0, shape=C)

            # Symbolic adstock: finite geometric kernel of length L+1.
            # Use a shifted padding so lag=ell picks x_{t-ell}.
            x_tensor = pt.as_tensor_variable(X_media_scaled)   # (T, C)
            lags = pt.arange(L + 1)
            # weights: (L+1, C) with alpha broadcast over lags.
            weights = pt.pow(alpha[None, :], lags[:, None].astype("float64"))
            weights = weights / pt.sum(weights, axis=0, keepdims=True)

            # Roll x by each lag and accumulate. Padding with zeros at
            # the start is the standard convention.
            padded = pt.concatenate(
                [pt.zeros((L, C), dtype="float64"), x_tensor], axis=0
            )  # (T+L, C)
            # For lag ell, the contribution to time t is padded[t + L - ell].
            adstock_stack = pt.stack(
                [padded[L - ell: L - ell + T] for ell in range(L + 1)],
                axis=0,
            )  # (L+1, T, C)
            adstocked = pt.sum(weights[:, None, :] * adstock_stack, axis=0)  # (T, C)

            # Hill saturation
            saturated = pt.pow(adstocked, s_shape) / (
                pt.pow(adstocked + 1e-9, s_shape) + pt.pow(K_sat, s_shape)
            )

            media_contrib = saturated * beta[None, :]  # (T, C) in scaled units
            media_sum = pt.sum(media_contrib, axis=1)

            intercept = pm.Normal("intercept", mu=1.0, sigma=0.5)
            sigma = pm.HalfNormal("sigma", sigma=0.3)

            if K > 0:
                gamma = pm.Normal("gamma", mu=0.0, sigma=0.5, shape=K)
                ctrl_contrib = pt.dot(X_ctrl_scaled, gamma)
            else:
                gamma = pm.Deterministic("gamma", pt.zeros((0,)))
                ctrl_contrib = 0.0

            mu = intercept + media_sum + ctrl_contrib
            pm.Normal("y_obs", mu=mu, sigma=sigma, observed=y_scaled)

            idata = pm.sample(
                draws=draws,
                tune=tune,
                chains=chains,
                cores=cores,
                target_accept=target_accept,
                random_seed=random_seed,
                progressbar=progressbar,
                nuts_sampler=nuts_sampler,
                return_inferencedata=True,
            )

        self._idata = idata
        post = idata.posterior
        # Stack chain x draw into a single axis for convenience.
        def _flat(name: str) -> np.ndarray:
            arr = post[name].values
            return arr.reshape(-1, *arr.shape[2:])

        self._posterior = MMMPosterior(
            channels=self.channels,
            controls=self.controls,
            beta_samples=_flat("beta"),
            alpha_samples=_flat("alpha"),
            K_samples=_flat("K"),
            s_samples=_flat("s"),
            gamma_samples=_flat("gamma") if K > 0 else np.zeros((0, 0)),
            intercept_samples=_flat("intercept"),
            sigma_samples=_flat("sigma"),
            scale_media=scale_media,
            scale_sales=scale_sales,
            max_lag=L,
        )
        return idata

    # ------------------------------------------------------- posterior
    def _require_fit(self) -> MMMPosterior:
        if self._posterior is None:
            raise RuntimeError("call .fit(data) before using posterior methods")
        return self._posterior

    def _channel_contribution_samples(self, n_draws: int = 500) -> np.ndarray:
        """Return posterior samples of channel contributions.

        Returns
        -------
        ndarray
            Shape ``(n_draws, T, C)`` in original sales units.
        """
        post = self._require_fit()
        if self._data is None:
            raise RuntimeError("MMM has no attached data; refit before asking for contributions")
        X_media = self._data[self.channels].to_numpy(dtype=float)
        X_media_scaled = X_media / post.scale_media
        T, C = X_media_scaled.shape
        total = post.beta_samples.shape[0]
        if n_draws >= total:
            idx = np.arange(total)
        else:
            rng = np.random.default_rng(0)
            idx = rng.choice(total, size=n_draws, replace=False)
        contrib = np.empty((len(idx), T, C), dtype=float)
        for i, j in enumerate(idx):
            alpha = post.alpha_samples[j]
            K = post.K_samples[j]
            s = post.s_samples[j]
            beta = post.beta_samples[j]
            adstocked = np_adstock(X_media_scaled, alpha=alpha, L=post.max_lag, normalize=True)
            saturated = np_hill(adstocked, K=K, s=s)
            contrib[i] = saturated * beta
        return contrib * post.scale_sales

    def contributions(self, hdi: float = 0.90, n_draws: int = 500) -> pd.DataFrame:
        """Posterior mean and HDI of the per-week, per-channel contribution.

        Returns a long-format DataFrame with columns
        ``week, channel, mean, hdi_lo, hdi_hi``.
        """
        post = self._require_fit()
        contrib = self._channel_contribution_samples(n_draws=n_draws)  # (D, T, C)
        lo_q = (1 - hdi) / 2
        hi_q = 1 - lo_q
        mean = contrib.mean(axis=0)
        lo = np.quantile(contrib, lo_q, axis=0)
        hi = np.quantile(contrib, hi_q, axis=0)
        weeks = self._data["week"].to_numpy() if "week" in self._data.columns else np.arange(mean.shape[0])
        rows = []
        for c, ch in enumerate(post.channels):
            for t in range(mean.shape[0]):
                rows.append({
                    "week": weeks[t],
                    "channel": ch,
                    "mean": mean[t, c],
                    "hdi_lo": lo[t, c],
                    "hdi_hi": hi[t, c],
                })
        return pd.DataFrame(rows)

    def roas(self, hdi: float = 0.90, n_draws: int = 500) -> pd.DataFrame:
        """Posterior ROAS per channel, computed as total contribution / total spend.

        Returns a DataFrame indexed by channel with columns
        ``total_spend, mean_contribution, roas_mean, roas_lo, roas_hi``.
        """
        post = self._require_fit()
        contrib = self._channel_contribution_samples(n_draws=n_draws)  # (D, T, C)
        total_contrib = contrib.sum(axis=1)                             # (D, C)
        X_media = self._data[self.channels].to_numpy(dtype=float)
        total_spend = X_media.sum(axis=0)                               # (C,)
        # Avoid division-by-zero for zero-spend channels.
        safe_spend = np.where(total_spend > 0, total_spend, np.nan)
        roas_samples = total_contrib / safe_spend[None, :]

        lo_q = (1 - hdi) / 2
        hi_q = 1 - lo_q
        rows = []
        for c, ch in enumerate(post.channels):
            rows.append({
                "channel": ch,
                "total_spend": total_spend[c],
                "mean_contribution": float(np.nanmean(total_contrib[:, c])),
                "roas_mean": float(np.nanmean(roas_samples[:, c])),
                "roas_lo": float(np.nanquantile(roas_samples[:, c], lo_q)),
                "roas_hi": float(np.nanquantile(roas_samples[:, c], hi_q)),
            })
        return pd.DataFrame(rows).set_index("channel")

    # ------------------------------------------------------ prediction
    def predict(
        self,
        new_spend: pd.DataFrame,
        controls: Optional[pd.DataFrame] = None,
        n_draws: int = 500,
    ) -> pd.DataFrame:
        """Posterior-predictive sales for an alternate spend schedule.

        Parameters
        ----------
        new_spend : DataFrame
            Rows are weeks, columns are the channels given at ``fit`` time.
        controls : DataFrame, optional
            Matching control columns. If omitted, the controls from the
            training data are repeated/truncated to the new horizon.
        n_draws : int
            Number of posterior draws to use.

        Returns
        -------
        DataFrame
            ``mean, hdi_lo, hdi_hi`` per week.
        """
        post = self._require_fit()
        X_media = new_spend[self.channels].to_numpy(dtype=float)
        T_new = X_media.shape[0]
        X_media_scaled = X_media / post.scale_media

        if self.controls:
            if controls is None:
                src = self._data[self.controls].to_numpy(dtype=float)
                reps = int(np.ceil(T_new / src.shape[0]))
                X_ctrl = np.tile(src, (reps, 1))[:T_new]
            else:
                X_ctrl = controls[self.controls].to_numpy(dtype=float)
            ctrl_mean = self._data[self.controls].to_numpy().mean(axis=0)
            ctrl_sd = self._data[self.controls].to_numpy().std(axis=0) + 1e-9
            X_ctrl_scaled = (X_ctrl - ctrl_mean) / ctrl_sd
        else:
            X_ctrl_scaled = np.zeros((T_new, 0))

        total = post.beta_samples.shape[0]
        n_draws = min(n_draws, total)
        rng = np.random.default_rng(1)
        idx = rng.choice(total, size=n_draws, replace=False)
        preds = np.empty((n_draws, T_new), dtype=float)
        for i, j in enumerate(idx):
            alpha = post.alpha_samples[j]
            K = post.K_samples[j]
            s = post.s_samples[j]
            beta = post.beta_samples[j]
            adstocked = np_adstock(X_media_scaled, alpha=alpha, L=post.max_lag, normalize=True)
            saturated = np_hill(adstocked, K=K, s=s)
            media = (saturated * beta).sum(axis=1)
            if post.gamma_samples.shape[1] > 0:
                ctrl_term = X_ctrl_scaled @ post.gamma_samples[j]
            else:
                ctrl_term = 0.0
            mu = post.intercept_samples[j] + media + ctrl_term
            preds[i] = mu * post.scale_sales
        mean = preds.mean(axis=0)
        lo = np.quantile(preds, 0.05, axis=0)
        hi = np.quantile(preds, 0.95, axis=0)
        weeks = new_spend["week"].to_numpy() if "week" in new_spend.columns else np.arange(T_new)
        return pd.DataFrame({"week": weeks, "mean": mean, "hdi_lo": lo, "hdi_hi": hi})

    # ------------------------------------------------- posterior-predictive check
    def posterior_predictive(self, n_draws: int = 200) -> Dict[str, np.ndarray]:
        """Return a lightweight PPC summary for the training data.

        Returns a dict with ``y_observed`` and ``y_mean``, ``y_lo``, ``y_hi``
        over the training horizon.
        """
        post = self._require_fit()
        preds = self._channel_contribution_samples(n_draws=n_draws).sum(axis=-1)  # (D, T)
        # Add control term
        if self.controls:
            X_ctrl = self._data[self.controls].to_numpy(dtype=float)
            ctrl_mean = X_ctrl.mean(axis=0)
            ctrl_sd = X_ctrl.std(axis=0) + 1e-9
            X_ctrl_scaled = (X_ctrl - ctrl_mean) / ctrl_sd
            gam = post.gamma_samples[:preds.shape[0]]
            ctrl_term = (X_ctrl_scaled @ gam.T).T * post.scale_sales
        else:
            ctrl_term = 0.0
        intercept_term = post.intercept_samples[:preds.shape[0], None] * post.scale_sales
        mu = preds + ctrl_term + intercept_term
        return {
            "y_observed": self._data[self.target].to_numpy(dtype=float),
            "y_mean": mu.mean(axis=0),
            "y_lo": np.quantile(mu, 0.05, axis=0),
            "y_hi": np.quantile(mu, 0.95, axis=0),
        }

    # -------------------------------------------------------------- io
    def save(self, path: Union[str, Path]) -> None:
        """Serialise the fitted posterior summary to disk."""
        path = Path(path)
        if self._posterior is None:
            raise RuntimeError("cannot save unfitted MMM")
        payload = {
            "channels": self.channels,
            "controls": self.controls,
            "max_lag": self.max_lag,
            "target": self.target,
            "posterior": self._posterior,
            "data": self._data,
        }
        with path.open("wb") as fh:
            pickle.dump(payload, fh)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "MMM":
        """Load a previously-saved MMM."""
        path = Path(path)
        with path.open("rb") as fh:
            payload = pickle.load(fh)
        inst = cls(
            channels=payload["channels"],
            controls=payload["controls"],
            max_lag=payload["max_lag"],
            target=payload["target"],
        )
        inst._posterior = payload["posterior"]
        inst._data = payload["data"]
        return inst
