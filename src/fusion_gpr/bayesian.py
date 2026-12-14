"""MCMC-based Gaussian Process Regression with hyperparameter uncertainty.

Models a 1-D regression problem with a squared-exponential kernel

    K(x, x') = sigma^2 * exp(-0.5 * (x - x')^2 / ell^2)

and a configurable prior mean function ``m0(x)``. Instead of optimizing
``(sigma, ell)`` once (sklearn-style), this samples the joint posterior
over ``theta = [log(sigma^2), log(ell^2)]`` with emcee and propagates that
uncertainty through to predictions.
"""

from __future__ import annotations

from typing import Callable, Optional, Tuple, Union

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular

from .data import Dataset
from .prior_means import PriorMeanSpec, build_prior_mean

ProgressCallback = Callable[[str, int, int], None]


def _run_chain(sampler, initial_state, n_iterations: int, stage: str,
               progress_callback: Optional["ProgressCallback"]):
    """Drive ``sampler`` for ``n_iterations`` steps via the generator API.

    Mirrors ``sampler.run_mcmc`` but lets us emit a per-step
    ``progress_callback(stage, step, total)``. Returns the final State so the
    caller can hand it back in for the next chain.
    """
    if n_iterations <= 0:
        return initial_state
    final_state = initial_state
    for step, state in enumerate(
        sampler.sample(initial_state, iterations=n_iterations), start=1
    ):
        final_state = state
        if progress_callback is not None:
            try:
                progress_callback(stage, step, n_iterations)
            except Exception:
                # A misbehaving callback shouldn't kill the fit.
                pass
    return final_state


class BayesianGPRModel:
    """Bayesian GPR with MCMC over kernel hyperparameters.

    Parameters
    ----------
    prior_mean : str, float, or callable
        Prior mean function. See ``prior_means.build_prior_mean``.
    log_sigma2_prior : (float, float), optional
        ``(mean, std)`` of the Gaussian prior on ``log(sigma^2)``. If None,
        defaults to ``(log(var(y)), 1.5)``.
    log_ell2_prior : (float, float), optional
        ``(mean, std)`` of the Gaussian prior on ``log(ell^2)``. If None,
        defaults to a length-scale of ~1/5 of the input range.
    n_walkers : int
    n_samples : int
        Production samples per walker (after burn-in).
    burn_in : int, optional
        Burn-in iterations per walker. Default: ``n_samples // 2``.
    random_state : int, optional
    """

    def __init__(
        self,
        prior_mean: PriorMeanSpec = "zero",
        log_sigma2_prior: Optional[Tuple[float, float]] = None,
        log_ell2_prior: Optional[Tuple[float, float]] = None,
        n_walkers: int = 16,
        n_samples: int = 5000,
        burn_in: Optional[int] = None,
        random_state: Optional[int] = 0,
    ):
        self.prior_mean_spec = prior_mean
        self.log_sigma2_prior = log_sigma2_prior
        self.log_ell2_prior = log_ell2_prior
        self.n_walkers = n_walkers
        self.n_samples = n_samples
        self.burn_in = burn_in
        self.random_state = random_state

        self._dataset: Optional[Dataset] = None
        self._x: Optional[np.ndarray] = None
        self._y: Optional[np.ndarray] = None
        self._noise_var: Optional[np.ndarray] = None  # diag of data noise covariance
        self._prior_mean_fn = None
        self._delta: Optional[np.ndarray] = None      # y - m0(x)
        self._deltaX2: Optional[np.ndarray] = None    # precomputed (x_i - x_j)^2

        self._mutheta: Optional[np.ndarray] = None
        self._chol_Ktheta: Optional[np.ndarray] = None
        self._logrootdet_Ktheta: float = 0.0

        self._chain: Optional[np.ndarray] = None      # (n_eval, 2)
        self._log_prob: Optional[np.ndarray] = None
        self._map_idx: Optional[int] = None
        self._acceptance_fraction: Optional[float] = None

    # ----- fitting --------------------------------------------------------

    def fit(
        self,
        dataset_or_x,
        y=None,
        y_err=None,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> "BayesianGPRModel":
        """Run MCMC. Accepts a ``Dataset`` or raw arrays.

        Parameters
        ----------
        progress_callback : callable, optional
            Invoked once per MCMC step as ``progress_callback(stage, step, total)``
            where ``stage`` is ``"burn_in"`` or ``"sampling"``. Use this to
            wire up a UI progress bar; ignored if ``None``.
        """
        import emcee  # imported here so `import fusion_gpr` stays fast

        rng = np.random.default_rng(self.random_state)
        ds = (
            dataset_or_x
            if isinstance(dataset_or_x, Dataset)
            else Dataset.from_arrays(dataset_or_x, y, y_err=y_err)
        )
        self._dataset = ds

        x = ds.x[:, 0].astype(float)
        y = ds.y.astype(float)
        if ds.y_err is not None:
            self._noise_var = np.square(ds.y_err.astype(float))
        else:
            self._noise_var = np.full(len(y), 1e-10)

        self._x = x
        self._y = y

        self._resolve_priors_from_data(x, y)

        self._prior_mean_fn = build_prior_mean(self.prior_mean_spec, x, y)
        self._delta = y - self._prior_mean_fn(x)

        # Vectorization trick: compute pairwise squared distances once.
        # logLike then needs only a single ufunc per MCMC step.
        self._deltaX2 = (x[:, None] - x[None, :]) ** 2

        # Cholesky of the prior covariance on theta (constant across MCMC).
        self._mutheta = np.array(
            [self.log_sigma2_prior[0], self.log_ell2_prior[0]], dtype=float
        )
        Ktheta = np.diag(
            [self.log_sigma2_prior[1] ** 2, self.log_ell2_prior[1] ** 2]
        )
        self._chol_Ktheta = np.linalg.cholesky(Ktheta)
        self._logrootdet_Ktheta = float(np.sum(np.log(np.diag(self._chol_Ktheta))))

        # Walker initial positions: prior mean ± 1 prior std.
        params0 = np.tile(self._mutheta, (self.n_walkers, 1))
        params0[:, 0] += np.sqrt(Ktheta[0, 0]) * rng.standard_normal(self.n_walkers)
        params0[:, 1] += np.sqrt(Ktheta[1, 1]) * rng.standard_normal(self.n_walkers)

        sampler = emcee.EnsembleSampler(self.n_walkers, 2, self._log_posterior)
        burn = self.burn_in if self.burn_in is not None else self.n_samples // 2
        burn_state = _run_chain(sampler, params0, burn, "burn_in", progress_callback)
        sampler.reset()
        _run_chain(sampler, burn_state, self.n_samples, "sampling", progress_callback)

        self._chain = sampler.get_chain(flat=True, thin=self.n_walkers)
        self._log_prob = sampler.get_log_prob(flat=True, thin=self.n_walkers)
        self._map_idx = int(np.argmax(self._log_prob))
        self._acceptance_fraction = float(np.mean(sampler.acceptance_fraction))
        return self

    def _resolve_priors_from_data(self, x: np.ndarray, y: np.ndarray) -> None:
        if self.log_sigma2_prior is None:
            y_var = float(np.var(y)) if y.size > 1 else 1.0
            self.log_sigma2_prior = (float(np.log(max(y_var, 1e-10))), 1.5)
        if self.log_ell2_prior is None:
            x_range = float(x.max() - x.min())
            ell_guess2 = max((x_range / 5.0) ** 2, 1e-10)
            self.log_ell2_prior = (float(np.log(ell_guess2)), float(np.sqrt(3.0)))

    def _log_posterior(self, theta: np.ndarray) -> float:
        log_sigma2, log_ell2 = float(theta[0]), float(theta[1])

        # log-likelihood
        sig2 = np.exp(log_sigma2)
        ell2 = np.exp(log_ell2)
        # K + C, where C is the diagonal data noise covariance.
        Khat = sig2 * np.exp(-0.5 * self._deltaX2 / ell2)
        Khat[np.diag_indices_from(Khat)] += self._noise_var

        try:
            c, low = cho_factor(Khat, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return -np.inf

        logrootdet = float(np.sum(np.log(np.abs(np.diag(c)))))
        Linv_delta = solve_triangular(c, self._delta, lower=True, check_finite=False)
        n = len(self._delta)
        log_like = (
            -logrootdet
            - 0.5 * n * np.log(2 * np.pi)
            - 0.5 * float(Linv_delta @ Linv_delta)
        )

        # log-prior on theta
        dtheta = np.asarray(theta, dtype=float) - self._mutheta
        Linv_dtheta = solve_triangular(
            self._chol_Ktheta, dtheta, lower=True, check_finite=False
        )
        log_prior = (
            -0.5 * float(Linv_dtheta @ Linv_dtheta)
            - self._logrootdet_Ktheta
            - np.log(2 * np.pi)
        )

        return log_like + log_prior

    # ----- introspection --------------------------------------------------

    @property
    def map_params(self) -> dict:
        self._ensure_fit()
        log_sigma2, log_ell2 = self._chain[self._map_idx]
        return {
            "sigma": float(np.sqrt(np.exp(log_sigma2))),
            "ell": float(np.sqrt(np.exp(log_ell2))),
            "log_sigma2": float(log_sigma2),
            "log_ell2": float(log_ell2),
        }

    @property
    def chain(self) -> dict:
        self._ensure_fit()
        return {
            "log_sigma2": self._chain[:, 0].copy(),
            "log_ell2": self._chain[:, 1].copy(),
            "log_prob": self._log_prob.copy(),
        }

    @property
    def acceptance_fraction(self) -> float:
        self._ensure_fit()
        return self._acceptance_fraction

    @property
    def dataset(self) -> Optional[Dataset]:
        return self._dataset

    def __repr__(self) -> str:
        if self._chain is None:
            return f"BayesianGPRModel(prior_mean={self.prior_mean_spec!r}, fitted=False)"
        p = self.map_params
        return (
            f"BayesianGPRModel(MAP sigma={p['sigma']:.4g}, ell={p['ell']:.4g}, "
            f"n_eval={len(self._chain)})"
        )

    # ----- prediction -----------------------------------------------------

    def predict(
        self,
        x_new,
        mode: str = "posterior",
        n_draws: Optional[int] = None,
        return_std: bool = True,
    ):
        """Predict at ``x_new``.

        ``mode='map'`` does a single GP solve at the MAP hyperparameters
        (cheap). ``mode='posterior'`` averages predictions over the chain
        and returns the marginal predictive (data noise + hyperparameter
        uncertainty), via the law of total variance. ``n_draws`` lets you
        thin the chain for speed.
        """
        self._ensure_fit()
        x_new_arr = self._coerce_x_new(x_new)

        if mode == "map":
            p = self.map_params
            mean, var = self._gp_predict(p["sigma"], p["ell"], x_new_arr)
            return (mean, np.sqrt(var)) if return_std else mean

        if mode == "posterior":
            samples = self._chain
            if n_draws is not None and n_draws < len(samples):
                rng = np.random.default_rng(self.random_state)
                idx = rng.choice(len(samples), size=n_draws, replace=False)
                samples = samples[idx]

            m = len(x_new_arr)
            mu_sum = np.zeros(m)
            sq_sum = np.zeros(m)  # E[mu^2 + var]
            for log_sigma2, log_ell2 in samples:
                sigma = float(np.sqrt(np.exp(log_sigma2)))
                ell = float(np.sqrt(np.exp(log_ell2)))
                mean_i, var_i = self._gp_predict(sigma, ell, x_new_arr)
                mu_sum += mean_i
                sq_sum += var_i + mean_i ** 2
            n = len(samples)
            mu_post = mu_sum / n
            var_post = np.maximum(sq_sum / n - mu_post ** 2, 0.0)
            return (mu_post, np.sqrt(var_post)) if return_std else mu_post

        raise ValueError(f"mode must be 'map' or 'posterior', got {mode!r}")

    def _gp_predict(
        self, sigma: float, ell: float, x_new: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Posterior mean and marginal variance at ``x_new`` for fixed (sigma, ell)."""
        sig2 = sigma * sigma
        ell2 = ell * ell

        Khat = sig2 * np.exp(-0.5 * self._deltaX2 / ell2)
        Khat[np.diag_indices_from(Khat)] += self._noise_var
        c, low = cho_factor(Khat, lower=True, check_finite=False)

        # K_test_train: shape (m, n)
        d2 = (x_new[:, None] - self._x[None, :]) ** 2
        K_tn = sig2 * np.exp(-0.5 * d2 / ell2)

        alpha = cho_solve((c, low), self._delta, check_finite=False)
        mean = self._prior_mean_fn(x_new) + K_tn @ alpha

        v = cho_solve((c, low), K_tn.T, check_finite=False)
        # K_** is constant sig2 along the diagonal for SE kernel.
        var = sig2 - np.einsum("ij,ji->i", K_tn, v)
        var = np.maximum(var, 0.0)
        return mean, var

    def _coerce_x_new(self, x_new) -> np.ndarray:
        if self._dataset is not None and self._dataset.x_is_time:
            return self._dataset.time_to_numeric(x_new)[:, 0]
        arr = np.asarray(x_new, dtype=float).ravel()
        return arr

    def _ensure_fit(self) -> None:
        if self._chain is None:
            raise RuntimeError("Call fit() before predict().")
