# Fusion_GPR

Gaussian Process Regression for signals and profiles in magnetic fusion: fit a
smooth curve through noisy measurements and get an honest uncertainty band
with it.

Two models share one `Dataset`:

- **`GPRModel`** fits the kernel's hyperparameters by maximum likelihood
  (scikit-learn). It is fast, takes any scikit-learn kernel or a named recipe,
  and handles datetime inputs and forecasting.
- **`BayesianGPRModel`** samples the squared-exponential kernel's amplitude and
  length scale with MCMC (emcee) instead of fixing them at one optimum, and
  carries that uncertainty into the prediction. It takes a prior-mean function
  (`"line"`, `"interp"`, `"savgol"` or your own callable), which matters for
  profiles with a steep edge such as an H-mode pedestal.

Both take per-point measurement errors (`y_err`), so diagnostics with
channel-dependent noise, like Thomson scattering, are weighted correctly.

## Install

From GitHub, pinned to a release tag:

```bash
pip install "git+https://github.com/Sophelio/fusion-gpr@v0.1.0"
```

From PyPI, once it is published there:

```bash
pip install Fusion_GPR
```

The import name is `fusion_gpr`. Python 3.10 or later.

## Quick start

```python
import numpy as np
from fusion_gpr import BayesianGPRModel, Dataset, GPRModel

psi = np.linspace(0.85, 1.05, 40)                    # normalised flux
te = 0.5 * (1 + np.tanh((0.97 - psi) / 0.04))         # a pedestal, keV
te_err = np.full_like(psi, 0.05)
te = te + np.random.default_rng(0).normal(0, te_err)

ds = Dataset.from_arrays(psi, te, y_err=te_err, x_label="psi_N", y_label="Te [keV]")
grid = np.linspace(0.85, 1.05, 200)

# Maximum-likelihood fit
mean, std = GPRModel(kernel="matern_1.5").fit(ds).predict(grid)

# Bayesian fit: hyperparameters sampled, uncertainty propagated
model = BayesianGPRModel(prior_mean="line", n_samples=2000).fit(ds)
mean, std = model.predict(grid, mode="posterior", n_draws=300)  # or mode="map"
print(model.map_params, model.acceptance_fraction)
```

`examples/pedestal_profile.py` runs both models on a synthetic pedestal and
plots them, if matplotlib is installed.

## Data

```python
Dataset.from_arrays(x, y, y_err=None)                 # numpy, lists, or datetimes
Dataset.from_dataframe(df, x_col="t", y_col="y", y_err_col="yerr")
Dataset.from_csv("shot.csv", x_col="psi", y_col="te", y_err_col="te_err")
```

Datetime x values are converted to days since the first sample, and `predict`
accepts datetimes on the same axis.

## Kernels (`GPRModel`)

`fusion_gpr.list_kernels()` gives the named recipes: `rbf`, `matern_0.5`,
`matern_1.5`, `matern_2.5`, `rq` and `periodic`, or pass any scikit-learn
`Kernel`. The recipes have no noise term of their own: give `y_err`, or add a
`WhiteKernel` to your kernel when the noise level is unknown.

For a known cycle, `make_periodic_kernel(period)` anchors the period in your
x units. Use it with `GPRModel(kernel=..., standardize_x=False)` so that the
model sees those same units.

## Bayesian model options

| Parameter | Default | Meaning |
|---|---|---|
| `prior_mean` | `"zero"` | `"zero"`, `"constant"`, `"line"`, `"interp"`, `"cubic"`, `"savgol"`, a float, or a callable `f(x)` |
| `log_sigma2_prior` | from the data | `(mean, std)` of the Gaussian prior on log(sigma^2) |
| `log_ell2_prior` | from the data | `(mean, std)` of the Gaussian prior on log(ell^2) |
| `n_walkers`, `n_samples`, `burn_in` | 16, 5000, `n_samples // 2` | emcee settings |

`fit(..., progress_callback=f)` calls `f(stage, step, total)` on every MCMC
step, which is enough to drive a progress bar. After fitting, `chain`,
`map_params` and `acceptance_fraction` let you check the sampler.

## Development

```bash
git clone https://github.com/Sophelio/fusion-gpr && cd fusion-gpr
pip install -e ".[test]"
pytest
```

## License

MIT
