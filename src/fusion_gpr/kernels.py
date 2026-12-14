"""Kernel recipes and builders for the GPR model.

Two ways to specify a kernel:

1. **String recipes** (see ``list_kernels()``): zero-arg presets like
   ``"rbf"`` or ``"matern_1.5"``. Designed for the model's default
   ``standardize_x=True`` path, so length-scales of order 1 are sensible.

2. **Period-aware builders** like ``make_trend_seasonal_kernel(period=365.25)``
   that take a period in your natural input units. Use these with
   ``GPRModel(..., standardize_x=False)`` so the period stays meaningful.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Tuple

from sklearn.gaussian_process.kernels import (
    RBF,
    ConstantKernel,
    ExpSineSquared,
    Kernel,
    Matern,
    RationalQuadratic,
    WhiteKernel,
)


def _rbf() -> Kernel:
    return ConstantKernel(1.0, (1e-3, 1e3)) * RBF(
        length_scale=1.0, length_scale_bounds=(1e-2, 1e3)
    )


def _matern(nu: float) -> Kernel:
    return ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
        length_scale=1.0, nu=nu, length_scale_bounds=(1e-2, 1e3)
    )


def _rq() -> Kernel:
    return ConstantKernel(1.0, (1e-3, 1e3)) * RationalQuadratic(
        length_scale=1.0, alpha=1.0,
        length_scale_bounds=(1e-2, 1e3), alpha_bounds=(1e-2, 1e3),
    )


def _periodic() -> Kernel:
    return ConstantKernel(1.0, (1e-3, 1e3)) * ExpSineSquared(
        length_scale=1.0, periodicity=1.0,
        length_scale_bounds=(1e-2, 1e3), periodicity_bounds=(1e-2, 1e3),
    )


_RECIPES: dict[str, Callable[[], Kernel]] = {
    "rbf": _rbf,
    "matern_0.5": lambda: _matern(0.5),
    "matern_1.5": lambda: _matern(1.5),
    "matern_2.5": lambda: _matern(2.5),
    "rq": _rq,
    "periodic": _periodic,
}


def list_kernels() -> list[str]:
    return list(_RECIPES.keys())


def build_kernel(spec: Any) -> Kernel:
    """Resolve ``spec`` to a sklearn ``Kernel``.

    ``spec`` may be a recipe name (see ``list_kernels()``) or a pre-built
    sklearn ``Kernel`` (returned unchanged).
    """
    if isinstance(spec, Kernel):
        return spec
    if isinstance(spec, str):
        if spec not in _RECIPES:
            raise ValueError(
                f"Unknown kernel {spec!r}. Available: {list_kernels()}"
            )
        return _RECIPES[spec]()
    raise TypeError(
        f"kernel must be a string or sklearn Kernel, got {type(spec).__name__}"
    )


# ---- Period-aware builders ------------------------------------------------


def make_periodic_kernel(
    period: float,
    length_scale: float = 1.0,
    noise_level: float = 0.1,
    period_bounds: Optional[Tuple[float, float]] = None,
    length_scale_bounds: Tuple[float, float] = (1e-2, 1e2),
) -> Kernel:
    """Build a periodic kernel with the period in your natural x-units.

    Returns ``ConstantKernel * ExpSineSquared + WhiteKernel`` — a clean
    seasonal cycle plus i.i.d. observation noise. The period is anchored
    to the value you pass; ``period_bounds`` defaults to
    ``(0.5*period, 2.0*period)`` — wide enough for refinement, narrow
    enough that the optimizer can't drift to a degenerate long-period
    solution.

    Use with ``GPRModel(..., standardize_x=False)`` so the period stays in
    the same units the model actually sees.

    For locally-periodic data (cycle amplitude that drifts year over year)
    or data with an aperiodic trend, compose your own kernel using the
    sklearn building blocks: ``make_periodic_kernel(p) + 1.0 * RBF(...)``,
    or wrap the periodic factor in an outer ``RBF`` for local periodicity.
    """
    if period_bounds is None:
        period_bounds = (0.5 * period, 2.0 * period)
    seasonal = ConstantKernel(1.0, (1e-3, 1e3)) * ExpSineSquared(
        length_scale=length_scale,
        periodicity=period,
        length_scale_bounds=length_scale_bounds,
        periodicity_bounds=period_bounds,
    )
    noise = WhiteKernel(
        noise_level=noise_level,
        noise_level_bounds=(1e-5, 1.0),
    )
    return seasonal + noise
