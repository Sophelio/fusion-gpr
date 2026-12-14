"""Prior-mean function builders for Bayesian GPR (zero, constant, line,
interp, cubic, savgol)."""

from __future__ import annotations

from typing import Callable, Union

import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter

PriorMeanSpec = Union[str, float, int, Callable[[np.ndarray], np.ndarray]]


def build_prior_mean(
    spec: PriorMeanSpec,
    x_train: np.ndarray,
    y_train: np.ndarray,
) -> Callable[[np.ndarray], np.ndarray]:
    """Resolve ``spec`` to a callable ``f(x) -> ndarray`` of prior-mean values.

    Recognised string specs:

    - ``"zero"`` / ``"constant_0"``: ``m(x) = 0``.
    - ``"constant"`` / ``"mean"``: ``m(x) = mean(y_train)``.
    - ``"line"``: linear segment connecting (x_train[0], y_train[0]) to
      (x_train[-1], y_train[-1]).
    - ``"interp"`` / ``"linear_interp"``: piecewise-linear through training
      data; constant extrapolation outside the range.
    - ``"cubic"``: cubic interpolation through training data.
    - ``"savgol"`` / ``"avgwin"``: Savitzky-Golay-smoothed training data,
      then linear interpolation.

    Pass a float for a constant ``m(x) = c``, or a callable to bypass these.
    """
    if callable(spec):
        return spec

    if isinstance(spec, (int, float, np.floating, np.integer)):
        const = float(spec)
        return lambda x: np.full(np.asarray(x, dtype=float).shape, const)

    if not isinstance(spec, str):
        raise TypeError(
            f"prior_mean must be a string, float, or callable; got {type(spec).__name__}"
        )

    name = spec.lower().replace("-", "_")

    # Sort training data for any spec that depends on order.
    order = np.argsort(x_train)
    xs = np.asarray(x_train, dtype=float)[order]
    ys = np.asarray(y_train, dtype=float)[order]

    if name in ("zero", "constant_0", "constant0"):
        return lambda x: np.zeros(np.asarray(x, dtype=float).shape)

    if name in ("constant", "mean"):
        c = float(np.mean(ys))
        return lambda x: np.full(np.asarray(x, dtype=float).shape, c)

    if name == "line":
        x0, x1 = float(xs[0]), float(xs[-1])
        y0, y1 = float(ys[0]), float(ys[-1])
        slope = (y1 - y0) / (x1 - x0) if x1 != x0 else 0.0
        return lambda x: y0 + slope * (np.asarray(x, dtype=float) - x0)

    if name in ("interp", "linear_interp", "linear"):
        f = interp1d(
            xs, ys, kind="linear", bounds_error=False,
            fill_value=(float(ys[0]), float(ys[-1])),
        )
        return lambda x: np.asarray(f(np.asarray(x, dtype=float)), dtype=float)

    if name == "cubic":
        if len(xs) < 4:
            raise ValueError("cubic prior_mean needs at least 4 training points")
        f = interp1d(
            xs, ys, kind="cubic", bounds_error=False,
            fill_value=(float(ys[0]), float(ys[-1])),
        )
        return lambda x: np.asarray(f(np.asarray(x, dtype=float)), dtype=float)

    if name in ("savgol", "avgwin"):
        n = len(ys)
        if n < 5:
            raise ValueError("savgol prior_mean needs at least 5 training points")
        # Window length: roughly half the data, odd, < n.
        win = int(np.ceil(n / 2.0)) | 1
        win = min(win, n - 1 if (n - 1) % 2 == 1 else n - 2)
        win = max(win, 5)
        smoothed = savgol_filter(ys, win, polyorder=2)
        f = interp1d(
            xs, smoothed, kind="linear", bounds_error=False,
            fill_value=(float(smoothed[0]), float(smoothed[-1])),
        )
        return lambda x: np.asarray(f(np.asarray(x, dtype=float)), dtype=float)

    raise ValueError(
        f"Unknown prior_mean spec {spec!r}. "
        "Options: zero, constant, mean, line, interp, cubic, savgol."
    )
