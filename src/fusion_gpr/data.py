"""Generic dataset container for GPR.

A ``Dataset`` holds ``(x, y, optional y_err)`` plus minimal display metadata
(axis labels, datetime origin). It is the only thing the model needs to know
about the source of the data.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd


@dataclass
class Dataset:
    """Inputs for GPR.

    Attributes
    ----------
    x : ndarray of shape (n, d)
        Numeric features. Datetime inputs are converted to days since
        ``time_origin``.
    y : ndarray of shape (n,)
        Targets.
    y_err : ndarray of shape (n,), optional
        Per-point standard deviation of the noise (heteroscedastic).
    x_label, y_label : str
        Plot labels.
    x_is_time : bool
        True if ``x`` was originally a datetime axis.
    time_origin : pandas.Timestamp, optional
        Reference timestamp; ``x[i] = (t[i] - time_origin)`` in days.
    """

    x: np.ndarray
    y: np.ndarray
    y_err: Optional[np.ndarray] = None
    x_label: str = "x"
    y_label: str = "y"
    x_is_time: bool = False
    time_origin: Optional[pd.Timestamp] = None

    def __post_init__(self) -> None:
        self.x = np.asarray(self.x, dtype=float)
        if self.x.ndim == 1:
            self.x = self.x.reshape(-1, 1)
        self.y = np.asarray(self.y, dtype=float).ravel()
        if self.x.shape[0] != self.y.shape[0]:
            raise ValueError(
                f"x has {self.x.shape[0]} rows but y has {self.y.shape[0]}"
            )
        if self.y_err is not None:
            self.y_err = np.asarray(self.y_err, dtype=float).ravel()
            if self.y_err.shape[0] != self.y.shape[0]:
                raise ValueError(
                    f"y_err has {self.y_err.shape[0]} entries but y has {self.y.shape[0]}"
                )

    @property
    def n(self) -> int:
        return int(self.y.shape[0])

    @property
    def d(self) -> int:
        return int(self.x.shape[1])

    @classmethod
    def from_arrays(
        cls,
        x,
        y,
        y_err=None,
        x_label: str = "x",
        y_label: str = "y",
    ) -> "Dataset":
        x_arr, is_time, origin = _coerce_x(x)
        return cls(
            x=x_arr,
            y=np.asarray(y, dtype=float),
            y_err=None if y_err is None else np.asarray(y_err, dtype=float),
            x_label=x_label,
            y_label=y_label,
            x_is_time=is_time,
            time_origin=origin,
        )

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        x_col: str,
        y_col: str,
        y_err_col: Optional[str] = None,
    ) -> "Dataset":
        y = df[y_col].to_numpy(dtype=float)
        y_err = df[y_err_col].to_numpy(dtype=float) if y_err_col else None
        x_arr, is_time, origin = _coerce_x(df[x_col])
        return cls(
            x=x_arr,
            y=y,
            y_err=y_err,
            x_label=x_col,
            y_label=y_col,
            x_is_time=is_time,
            time_origin=origin,
        )

    @classmethod
    def from_csv(
        cls,
        path: Union[str, Path],
        x_col: str,
        y_col: str,
        y_err_col: Optional[str] = None,
        parse_dates: Union[bool, list[str]] = True,
        **read_csv_kwargs,
    ) -> "Dataset":
        if parse_dates is True:
            parse_dates = [x_col]
        df = pd.read_csv(path, parse_dates=parse_dates, **read_csv_kwargs)
        return cls.from_dataframe(df, x_col=x_col, y_col=y_col, y_err_col=y_err_col)

    def time_to_numeric(self, t) -> np.ndarray:
        """Convert datetime-like ``t`` to the same numeric scale as ``self.x``.

        For non-time datasets, just casts to float and reshapes to (n, d).
        """
        if not self.x_is_time:
            arr = np.asarray(t, dtype=float)
            if arr.ndim == 1:
                arr = arr.reshape(-1, 1)
            return arr
        ts = pd.DatetimeIndex(pd.to_datetime(np.atleast_1d(t)))
        days = (ts - self.time_origin).total_seconds().to_numpy() / 86400.0
        return days.reshape(-1, 1)


def _coerce_x(x) -> tuple[np.ndarray, bool, Optional[pd.Timestamp]]:
    """Return ``(numeric_x, is_time, origin)``.

    Datetime-like inputs (numpy datetime64, pandas datetime, list of
    Timestamps) are converted to days since the minimum timestamp.
    """
    if isinstance(x, (pd.Series, pd.Index)):
        if pd.api.types.is_datetime64_any_dtype(x):
            ts = pd.DatetimeIndex(pd.to_datetime(x))
            origin = ts.min()
            days = (ts - origin).total_seconds().to_numpy() / 86400.0
            return days.reshape(-1, 1), True, origin
        arr = np.asarray(x, dtype=float)
        return arr.reshape(-1, 1) if arr.ndim == 1 else arr, False, None

    arr = np.asarray(x)
    if np.issubdtype(arr.dtype, np.datetime64):
        ts = pd.DatetimeIndex(pd.to_datetime(arr))
        origin = ts.min()
        days = (ts - origin).total_seconds().to_numpy() / 86400.0
        return days.reshape(-1, 1), True, origin

    if arr.dtype == object:
        try:
            ts = pd.DatetimeIndex(pd.to_datetime(arr))
        except (TypeError, ValueError):
            ts = None
        if ts is not None and not ts.isna().any():
            origin = ts.min()
            days = (ts - origin).total_seconds().to_numpy() / 86400.0
            return days.reshape(-1, 1), True, origin

    arr = arr.astype(float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return arr, False, None
