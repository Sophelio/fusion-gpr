"""Sklearn-backed Gaussian Process Regression with sensible defaults."""

from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Kernel

from .data import Dataset
from .kernels import build_kernel


class GPRModel:
    """Generic GPR.

    Parameters
    ----------
    kernel : str or sklearn Kernel
        Recipe name (see ``kernels.list_kernels()``) or a pre-built kernel.
    normalize_y : bool
        Subtract mean and divide by std of y during fit.
    standardize_x : bool
        Subtract mean and divide by std of x columns. Recommended for
        time-series data where raw values can be very large.
    n_restarts_optimizer : int
        Number of restarts for kernel hyperparameter optimization.
    alpha : float
        Small jitter added to the diagonal when no per-point ``y_err`` is
        provided. Used as nugget for numerical stability.
    random_state : int, optional
        For reproducible optimizer restarts and posterior sampling.
    """

    def __init__(
        self,
        kernel: Union[str, Kernel] = "rbf",
        normalize_y: bool = True,
        standardize_x: bool = True,
        n_restarts_optimizer: int = 5,
        alpha: float = 1e-10,
        random_state: Optional[int] = 0,
    ):
        self.kernel_spec = kernel
        self.normalize_y = normalize_y
        self.standardize_x = standardize_x
        self.n_restarts_optimizer = n_restarts_optimizer
        self.alpha = alpha
        self.random_state = random_state

        self._gp: Optional[GaussianProcessRegressor] = None
        self._dataset: Optional[Dataset] = None
        self._x_mean: Optional[np.ndarray] = None
        self._x_scale: Optional[np.ndarray] = None

    def fit(self, dataset_or_x, y=None, y_err=None) -> "GPRModel":
        """Fit on a ``Dataset`` or raw arrays."""
        if isinstance(dataset_or_x, Dataset):
            ds = dataset_or_x
        else:
            ds = Dataset.from_arrays(dataset_or_x, y, y_err=y_err)

        self._dataset = ds
        self._fit_x_scaler(ds.x)
        x_scaled = self._apply_x_scaler(ds.x)

        if ds.y_err is not None:
            alpha = np.square(ds.y_err.astype(float))
            if self.normalize_y:
                # sklearn adds alpha to the kernel diagonal after dividing y by
                # its std, so the noise variance must be in those units too.
                y_std = float(np.std(ds.y))
                if y_std > 0:
                    alpha = alpha / y_std**2
        else:
            alpha = self.alpha

        self._gp = GaussianProcessRegressor(
            kernel=build_kernel(self.kernel_spec),
            alpha=alpha,
            normalize_y=self.normalize_y,
            n_restarts_optimizer=self.n_restarts_optimizer,
            random_state=self.random_state,
        )
        self._gp.fit(x_scaled, ds.y)
        return self

    def predict(
        self, x_new, return_std: bool = True
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Predict at user-space ``x_new`` (datetime accepted if trained on time)."""
        self._ensure_fit()
        x_numeric = self._dataset.time_to_numeric(x_new) if self._dataset.x_is_time else _to_2d(x_new)
        return self._gp.predict(self._apply_x_scaler(x_numeric), return_std=return_std)

    def predict_numeric(
        self, x_numeric, return_std: bool = True
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Predict at already-numeric ``x_numeric`` (skip datetime conversion)."""
        self._ensure_fit()
        return self._gp.predict(
            self._apply_x_scaler(_to_2d(x_numeric)), return_std=return_std
        )

    def sample(
        self, x_new, n_samples: int = 10, random_state: Optional[int] = None
    ) -> np.ndarray:
        """Draw posterior samples at ``x_new``."""
        self._ensure_fit()
        x_numeric = self._dataset.time_to_numeric(x_new) if self._dataset.x_is_time else _to_2d(x_new)
        return self._gp.sample_y(
            self._apply_x_scaler(x_numeric),
            n_samples=n_samples,
            random_state=random_state,
        )

    @property
    def fitted_kernel(self) -> Kernel:
        self._ensure_fit()
        return self._gp.kernel_

    @property
    def log_marginal_likelihood(self) -> float:
        self._ensure_fit()
        return float(self._gp.log_marginal_likelihood(self._gp.kernel_.theta))

    @property
    def dataset(self) -> Optional[Dataset]:
        return self._dataset

    def __repr__(self) -> str:
        if self._gp is None:
            return f"GPRModel(kernel={self.kernel_spec!r}, fitted=False)"
        return f"GPRModel(kernel={self._gp.kernel_}, n={self._dataset.n})"

    def _ensure_fit(self) -> None:
        if self._gp is None:
            raise RuntimeError("Call fit() before predict / sample.")

    def _fit_x_scaler(self, x: np.ndarray) -> None:
        if self.standardize_x:
            self._x_mean = x.mean(axis=0)
            self._x_scale = x.std(axis=0)
            self._x_scale = np.where(self._x_scale == 0, 1.0, self._x_scale)
        else:
            self._x_mean = np.zeros(x.shape[1])
            self._x_scale = np.ones(x.shape[1])

    def _apply_x_scaler(self, x: np.ndarray) -> np.ndarray:
        return (x - self._x_mean) / self._x_scale


def _to_2d(x) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return arr
