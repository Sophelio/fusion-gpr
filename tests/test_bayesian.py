"""Tests for BayesianGPRModel and the prior-mean builders."""

import numpy as np
import pandas as pd
import pytest

from fusion_gpr import BayesianGPRModel, Dataset, build_prior_mean


# ----- prior-mean builders -------------------------------------------------


def test_prior_mean_zero_and_constant():
    x = np.linspace(0, 1, 5)
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

    f0 = build_prior_mean("zero", x, y)
    assert np.allclose(f0(x), 0.0)

    fc = build_prior_mean("constant", x, y)
    assert np.allclose(fc(x), 3.0)  # mean of y

    fconst = build_prior_mean(7.5, x, y)
    assert np.allclose(fconst(np.array([0.0, 1.0, 2.0])), 7.5)


def test_prior_mean_line_passes_through_endpoints():
    x = np.array([0.0, 0.5, 1.0])
    y = np.array([1.0, 5.0, 3.0])  # endpoints are 1 and 3
    f = build_prior_mean("line", x, y)
    assert np.isclose(f(0.0), 1.0)
    assert np.isclose(f(1.0), 3.0)
    assert np.isclose(f(0.5), 2.0)  # midpoint


def test_prior_mean_interp_matches_data_at_nodes():
    x = np.linspace(0, 1, 6)
    y = x ** 2
    f = build_prior_mean("interp", x, y)
    np.testing.assert_allclose(f(x), y)


def test_prior_mean_callable_passthrough():
    x = np.array([0.0, 1.0])
    y = np.array([0.0, 0.0])
    f = build_prior_mean(lambda z: 2.0 * np.asarray(z) + 1.0, x, y)
    np.testing.assert_allclose(f(np.array([0.0, 1.0, 2.0])), [1.0, 3.0, 5.0])


def test_prior_mean_unknown_spec_raises():
    with pytest.raises(ValueError):
        build_prior_mean("not-a-spec", np.array([0, 1]), np.array([0, 1]))


# ----- BayesianGPRModel ----------------------------------------------------


def _quick_model(n_samples=400, **kw):
    """Small MCMC for fast unit tests."""
    return BayesianGPRModel(n_samples=n_samples, n_walkers=8, burn_in=200, **kw)


def test_bayesian_fit_runs_and_chain_shape():
    rng = np.random.default_rng(0)
    x = np.linspace(0, 5, 20)
    y_err = np.full_like(x, 0.1)
    y = np.sin(x) + rng.normal(0, 0.1, x.size)

    model = _quick_model().fit(x, y, y_err=y_err)
    chain = model.chain
    assert chain["log_sigma2"].shape == chain["log_ell2"].shape
    assert chain["log_sigma2"].shape == chain["log_prob"].shape
    # Acceptance fraction is in (0, 1) for a healthy chain.
    assert 0.0 < model.acceptance_fraction < 1.0


def test_bayesian_predict_map_and_posterior_shapes():
    rng = np.random.default_rng(1)
    x = np.linspace(0, 5, 25)
    y_err = np.full_like(x, 0.1)
    y = np.sin(x) + rng.normal(0, 0.1, x.size)

    model = _quick_model().fit(x, y, y_err=y_err)
    x_test = np.linspace(0, 5, 11)

    map_mean, map_std = model.predict(x_test, mode="map")
    post_mean, post_std = model.predict(x_test, mode="posterior", n_draws=80)

    assert map_mean.shape == map_std.shape == (11,)
    assert post_mean.shape == post_std.shape == (11,)
    assert np.all(map_std >= 0)
    assert np.all(post_std >= 0)
    # Posterior averaging over hyperparams should not shrink uncertainty
    # below the MAP point estimate (on average).
    assert post_std.mean() >= 0.5 * map_std.mean()


def test_bayesian_recovers_smooth_signal():
    """MAP fit should track a low-noise sine curve."""
    rng = np.random.default_rng(2)
    x = np.linspace(0, 4, 30)
    y_err = np.full_like(x, 0.05)
    y = np.sin(x) + rng.normal(0, 0.05, x.size)

    model = _quick_model(n_samples=600).fit(x, y, y_err=y_err)
    mean, _ = model.predict(x, mode="map")
    # RMSE vs ground truth should be small.
    rmse = float(np.sqrt(np.mean((mean - np.sin(x)) ** 2)))
    assert rmse < 0.15


def test_bayesian_with_line_prior_mean():
    rng = np.random.default_rng(3)
    x = np.linspace(0, 1, 12)
    y_err = np.full_like(x, 0.05)
    y_true = 2.0 - 1.5 * x  # linear ground truth
    y = y_true + rng.normal(0, 0.05, x.size)

    model = _quick_model(prior_mean="line").fit(x, y, y_err=y_err)
    mean, std = model.predict(x, mode="map")
    assert np.allclose(mean, y_true, atol=0.15)
    assert np.all(std >= 0)


def test_bayesian_datetime_input():
    dates = pd.date_range("2024-01-01", periods=24, freq="D")
    rng = np.random.default_rng(4)
    t = np.arange(24)
    y = 0.3 * t + rng.normal(0, 0.2, t.size)
    y_err = np.full(t.size, 0.2)

    ds = Dataset.from_arrays(dates, y, y_err=y_err, x_label="date", y_label="signal")
    model = _quick_model(prior_mean="line").fit(ds)
    future = pd.date_range("2024-01-25", periods=5, freq="D")
    mean, std = model.predict(future, mode="map")
    assert mean.shape == (5,)
    assert np.all(std >= 0)


def test_bayesian_unknown_mode_raises():
    rng = np.random.default_rng(0)
    x = np.linspace(0, 1, 10)
    y = rng.standard_normal(10)
    model = _quick_model().fit(x, y, y_err=np.full(10, 0.5))
    with pytest.raises(ValueError):
        model.predict(np.array([0.5]), mode="not-a-mode")


def test_bayesian_log_posterior_finite_at_prior_mean():
    rng = np.random.default_rng(0)
    x = np.linspace(0, 1, 15)
    y_err = np.full_like(x, 0.1)
    y = rng.standard_normal(15)

    model = BayesianGPRModel(n_samples=10, n_walkers=4, burn_in=5)
    # Run a tiny fit just to populate the internal state.
    model.fit(x, y, y_err=y_err)
    val = model._log_posterior(model._mutheta)
    assert np.isfinite(val)
