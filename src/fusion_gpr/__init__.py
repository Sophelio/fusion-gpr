"""Fusion_GPR: Gaussian Process Regression for signals and profiles.

Two models over a shared ``Dataset``: ``GPRModel`` fits kernel
hyperparameters by maximum likelihood (scikit-learn); ``BayesianGPRModel``
samples them with MCMC (emcee) and carries their uncertainty into the
prediction.
"""

from .bayesian import BayesianGPRModel
from .data import Dataset
from .kernels import build_kernel, list_kernels, make_periodic_kernel
from .model import GPRModel
from .prior_means import build_prior_mean

__all__ = [
    "GPRModel",
    "BayesianGPRModel",
    "Dataset",
    "build_kernel",
    "list_kernels",
    "make_periodic_kernel",
    "build_prior_mean",
]
__version__ = "0.1.0"
