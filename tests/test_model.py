"""Smoke tests: fit/predict round-trip across input shapes."""

import numpy as np
import pandas as pd
import pytest

from fusion_gpr import Dataset, GPRModel, list_kernels, make_periodic_kernel


def test_basic_fit_predict():
    rng = np.random.default_rng(0)
    x = np.linspace(0, 5, 30)
    y = np.sin(x) + rng.normal(0.0, 0.1, x.shape)

    model = GPRModel(kernel="rbf").fit(x, y)
    x_test = np.linspace(0, 5, 50)
    mean, std = model.predict(x_test)

    assert mean.shape == (50,)
    assert std.shape == (50,)
    assert np.all(std >= 0)
    # On training-range data the mean should track sin(x) reasonably.
    assert np.mean((mean - np.sin(x_test)) ** 2) < 0.05


def test_heteroscedastic_noise_used():
    rng = np.random.default_rng(0)
    x = np.linspace(0, 5, 40)
    y_err = 0.05 + 0.1 * x  # noise grows with x
    y = np.sin(x) + rng.normal(0.0, y_err)

    model = GPRModel(kernel="matern_1.5").fit(x, y, y_err=y_err)
    mean, std = model.predict(x)

    assert mean.shape == (40,)
    # Posterior std at training points should grow toward larger x because
    # the user-supplied noise grows there.
    assert std[-5:].mean() > std[:5].mean()


@pytest.mark.parametrize("scale", [1.0, 1000.0])
def test_y_err_is_in_the_units_of_y(scale):
    """Regression: with normalize_y, y_err must be rescaled with y.

    Points scattered with known errors and no signal: the fit should be flat
    and its band about y_err / sqrt(n) wide, whatever the units of y.
    """
    rng = np.random.default_rng(0)
    x = np.linspace(0, 1, 40)
    y_err = np.full_like(x, 0.5) * scale
    y = rng.normal(0.0, y_err)

    mean, std = GPRModel(kernel="rbf").fit(x, y, y_err=y_err).predict(x)
    # Without the rescaling the fit chases the noise: residual std ~ y_err.
    assert np.std(mean) < 0.25 * y_err[0]
    assert np.all(std < 0.5 * y_err[0])


def test_datetime_input_and_forecast():
    dates = pd.date_range("2024-01-01", periods=60, freq="D")
    rng = np.random.default_rng(0)
    t = np.arange(60)
    y = 5.0 * np.sin(2 * np.pi * t / 30.0) + rng.normal(0.0, 0.3, 60)

    ds = Dataset.from_arrays(dates, y, x_label="date", y_label="signal")
    model = GPRModel(kernel="rbf").fit(ds)

    future = pd.date_range("2024-03-01", periods=10, freq="D")
    mean, std = model.predict(future)

    assert mean.shape == (10,)
    assert ds.x_is_time is True
    assert ds.time_origin == pd.Timestamp("2024-01-01")
    # Reasonable uncertainty growth as we go further out of sample.
    assert std[-1] >= std[0]


def test_dataframe_loader():
    df = pd.DataFrame(
        {
            "t": np.linspace(0, 1, 20),
            "y": np.linspace(0, 1, 20) ** 2,
            "yerr": np.full(20, 0.05),
        }
    )
    ds = Dataset.from_dataframe(df, x_col="t", y_col="y", y_err_col="yerr")
    assert ds.n == 20
    assert ds.y_err is not None
    assert ds.x_label == "t" and ds.y_label == "y"

    model = GPRModel(kernel="rbf").fit(ds)
    mean, std = model.predict(np.array([0.5]))
    assert mean.shape == (1,) and std.shape == (1,)


def test_sample_y_shape():
    rng = np.random.default_rng(0)
    x = np.linspace(0, 1, 25)
    y = np.cos(2 * np.pi * x) + rng.normal(0.0, 0.05, 25)

    model = GPRModel(kernel="rbf").fit(x, y)
    samples = model.sample(np.linspace(0, 1, 8), n_samples=5, random_state=0)
    assert samples.shape == (8, 5)


def test_unknown_kernel_raises():
    with pytest.raises(ValueError):
        GPRModel(kernel="not-a-kernel").fit(np.arange(5), np.arange(5))


def test_list_kernels_non_empty():
    names = list_kernels()
    assert "rbf" in names
    assert "matern_1.5" in names
    assert "periodic" in names


def test_make_periodic_kernel_recovers_period():
    """A clean yearly cycle should pin the periodicity near 365.25 days."""
    rng = np.random.default_rng(0)
    n = 365 * 3
    t = np.arange(n).astype(float)
    y = 5.0 * np.sin(2 * np.pi * t / 365.25) + rng.normal(0, 0.5, n)

    # Subsample so it's not trivially overdetermined.
    keep = rng.choice(n, size=240, replace=False)
    keep.sort()

    kernel = make_periodic_kernel(period=365.25)
    model = GPRModel(kernel=kernel, standardize_x=False).fit(t[keep], y[keep])

    # Walk the fitted kernel and find the ExpSineSquared periodicity.
    from sklearn.gaussian_process.kernels import ExpSineSquared
    fitted = model.fitted_kernel
    period_found = None
    stack = [fitted]
    while stack:
        k = stack.pop()
        if isinstance(k, ExpSineSquared):
            period_found = float(k.periodicity)
            break
        for attr in ("k1", "k2"):
            if hasattr(k, attr):
                stack.append(getattr(k, attr))

    assert period_found is not None
    # Within 5% of the true period.
    assert abs(period_found - 365.25) / 365.25 < 0.05
