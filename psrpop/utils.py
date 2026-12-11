from collections.abc import Callable

import numpy as np
import numpy.typing as npt
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import PchipInterpolator


def invert_monotone(
    xs: npt.NDArray[np.float64], ys: npt.NDArray[np.float64]
) -> tuple[PchipInterpolator, tuple[float, float]]:
    order = np.argsort(ys)
    y_sorted = ys[order]
    x_sorted = xs[order]

    y_unique, idx = np.unique(y_sorted, return_index=True)
    x_unique = x_sorted[idx]

    inv = PchipInterpolator(y_unique, x_unique, extrapolate=False)
    y_min, y_max = y_unique[0], y_unique[-1]
    return inv, (y_min, y_max)


class Distribution:
    def __init__(
        self,
        xmin: float,
        xmax: float,
        pdf: Callable,
        **kwargs,
    ):
        self.xmin = xmin
        self.xmax = xmax
        self.pdf = pdf

        resolution = 1000001
        xs = np.linspace(xmin, xmax, resolution)
        pdf_ys = pdf(xs, **kwargs)
        assert np.all(pdf_ys >= 0), "PDF must be non-negative"
        cdf_ys = cumulative_trapezoid(pdf_ys, xs, initial=0)
        self._invcdf_interpolated, (self._invcdf_min, self._invcdf_max) = (
            invert_monotone(xs, cdf_ys)
        )

    def sample(
        self,
        size: float = 1,
        rng: np.random.Generator | None = None,
    ) -> npt.NDArray[np.float64]:
        if rng is None:
            rng = np.random.default_rng()
        return self._invcdf_interpolated(
            rng.random(size=int(size)) * (self._invcdf_max - self._invcdf_min)
            + self._invcdf_min
        )
