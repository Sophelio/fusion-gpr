"""Fit a synthetic edge-pedestal temperature profile with both models.

The profile is a modified-tanh pedestal in normalised flux psi_N, with
per-point measurement errors like a Thomson-scattering channel's. The MLE
model fits the kernel once; the Bayesian model samples the kernel
hyperparameters and reports the predictive spread that includes their
uncertainty.
"""

import numpy as np

from fusion_gpr import BayesianGPRModel, Dataset, GPRModel


def pedestal(psi, height=1.0, width=0.04, centre=0.97, core_slope=0.4):
    """Modified-tanh pedestal shape (keV)."""
    z = (centre - psi) / width
    return 0.5 * height * (1 + np.tanh(z)) + core_slope * np.clip(centre - psi, 0, None)


rng = np.random.default_rng(0)
psi = np.sort(rng.uniform(0.85, 1.05, 40))
te_err = 0.03 + 0.05 * pedestal(psi)
te = pedestal(psi) + rng.normal(0.0, te_err)

ds = Dataset.from_arrays(psi, te, y_err=te_err, x_label="psi_N", y_label="Te [keV]")
grid = np.linspace(0.85, 1.05, 200)

mle = GPRModel(kernel="matern_1.5").fit(ds)
mle_mean, mle_std = mle.predict(grid)
print(mle)

bayes = BayesianGPRModel(prior_mean="line", n_samples=1500, n_walkers=16).fit(ds)
post_mean, post_std = bayes.predict(grid, mode="posterior", n_draws=300)
print(bayes, f"acceptance={bayes.acceptance_fraction:.2f}")

truth = pedestal(grid)
for name, mean, std in (("MLE", mle_mean, mle_std), ("Bayesian", post_mean, post_std)):
    rmse = np.sqrt(np.mean((mean - truth) ** 2))
    print(f"{name:9s} RMSE against the true profile = {rmse:.4f} keV")

try:
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit
fig, ax = plt.subplots(figsize=(7, 4))
ax.errorbar(psi, te, te_err, fmt="o", ms=3, color="k", label="data")
ax.plot(grid, truth, "k--", lw=1, label="truth")
for name, mean, std, c in (("MLE", mle_mean, mle_std, "C0"), ("Bayesian", post_mean, post_std, "C1")):
    ax.plot(grid, mean, color=c, label=name)
    ax.fill_between(grid, mean - 2 * std, mean + 2 * std, color=c, alpha=0.2)
ax.set_xlabel("psi_N"); ax.set_ylabel("Te [keV]"); ax.legend()
fig.tight_layout(); fig.savefig("pedestal_profile.png", dpi=150)
print("wrote pedestal_profile.png")
