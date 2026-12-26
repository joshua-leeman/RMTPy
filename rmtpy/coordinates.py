from dataclasses import dataclass
from functools import cached_property

import attrs
import numpy as np
from numpy.polynomial import Chebyshev
from scipy.integrate import cumulative_simpson
from scipy.interpolate import PchipInterpolator

from .density import DensityModel
from .polynomials import chebyshev_polynomials_2, legendre_polynomials


@dataclass(frozen=True)
class Coordinates:
    values: np.ndarray | None
    coefficients: np.ndarray
    reason: str | None
    mass_residual: float | None = None
    minimum_polynomial: float | None = None
    minimum_slope: float | None = None
    resolution: float = 0.0


@dataclass(frozen=True)
class CountReference:
    density: DensityModel

    @property
    def integration(self):
        basis = self.density.orthonormal_polynomials
        if basis is legendre_polynomials:
            return "Legendre primitive from E=0"
        if basis is chebyshev_polynomials_2:
            return "Chebyshev U primitive from E=0"
        return "Simpson on arcsine angles, PCHIP from E=0, doubled mesh"

    @cached_property
    def refined(self):
        return CountReference(
            attrs.evolve(self.density, num_lerp_pts=2 * self.density.num_lerp_pts)
        )

    def count(self, levels, coefficients, cdf):
        d = len(levels)
        y = levels / self.density.support_radius
        basis = self.density.orthonormal_polynomials
        resolution = 32 * d * len(coefficients) * np.finfo(float).eps
        if basis is legendre_polynomials:
            density = coefficients * np.sqrt(2 * np.arange(len(coefficients)) + 1)
            if len(coefficients) == 2:
                return (0.5 * d * y) * (density[0] + 0.5 * density[1] * y), resolution
            primitive = np.polynomial.legendre.legint(density)
            values = np.polynomial.legendre.legval(
                y, primitive
            ) - np.polynomial.legendre.legval(0, primitive)
            return 0.5 * d * values, resolution
        if basis is chebyshev_polynomials_2:
            angle = np.arcsin(y)

            def integral(k):
                if not k:
                    return angle
                if k % 2:
                    return (-1) ** (k // 2) * (2 / k) * np.sin(0.5 * k * angle) ** 2
                return (-1) ** (k // 2) * np.sin(k * angle) / k

            values = sum(
                a * (integral(k) - integral(k + 2)) for k, a in enumerate(coefficients)
            )
            return (d / np.pi) * values, resolution
        fine = (
            self.refined.common
            if len(coefficients) == 1
            else self.refined.integrate(coefficients)
        )
        values = d * (fine(levels) - fine(0.0))
        change = np.max(abs(values - d * (cdf(levels) - cdf(0.0))))
        return values, float(resolution + 4 * change)

    @cached_property
    def angle(self):
        return np.linspace(-np.pi / 2, np.pi / 2, self.density.num_lerp_pts + 1)

    @cached_property
    def grid(self):
        left, right = self.density.support
        return (left + right) / 2 + self.density.support_radius * np.sin(self.angle)

    @cached_property
    def basis(self):
        return self.density.evaluate_orthonormal_polynomials(self.grid)

    @cached_property
    def measure(self):
        return (
            self.density.polynomial_weight(self.grid)
            * self.density.support_radius
            * np.cos(self.angle)
        )

    def integrate(self, coefficients):
        expansion = coefficients @ self.basis[: len(coefficients)]
        cumulative = cumulative_simpson(
            self.measure * expansion, x=self.angle, initial=0.0
        )
        return PchipInterpolator(self.grid, cumulative, extrapolate=False)

    @cached_property
    def common(self):
        return self.integrate(np.ones(1))


def _minimum_slope(cdf):
    derivative = cdf.derivative()
    extrema = derivative.derivative().roots(extrapolate=False)
    interior = extrema[np.isfinite(extrema)]
    return float(min(derivative(cdf.x).min(), derivative(interior).min(initial=np.inf)))


def _minimum_polynomial(density, coefficients):
    degree = len(coefficients) - 1

    def evaluate(y):
        return coefficients @ density.orthonormal_polynomials(y, degree=degree)

    roots = Chebyshev.interpolate(evaluate, degree).deriv().roots()
    stationary = roots.real[np.isreal(roots) & (abs(roots) < 1)]
    return float(evaluate(np.r_[-1.0, stationary, 1.0]).min())


def map_levels(
    energies,
    *,
    coordinate: str,
    reference: CountReference | None = None,
    degree: int | None = None,
    multiplicity: int = 1,
) -> Coordinates:
    levels = np.asarray(energies, dtype=float)
    if (
        levels.ndim != 1
        or not levels.size
        or not np.isfinite(levels).all()
        or np.any(np.diff(levels) < 0)
    ):
        raise ValueError("Supply a finite complete spectrum in solver order")
    if multiplicity not in (1, 2) or levels.size % multiplicity:
        raise ValueError("Incomplete blocks")
    if coordinate not in ("raw", "ensemble", "fit") or (coordinate == "fit") != (
        degree is not None
    ):
        raise ValueError("Specify degree only for a fit")
    if coordinate == "raw":
        return Coordinates(levels, np.empty(0), None)
    if reference is None or reference.density.dimension != len(levels):
        raise ValueError("Require a reference for the complete spectrum")
    density = reference.density
    if degree is not None and (
        type(degree) is not int or not 1 <= degree <= density.max_polynomial_degree
    ):
        raise ValueError("Degree outside the specified reference basis")
    left, right = density.support
    if min(0, levels[0]) < left or max(0, levels[-1]) > right:
        return Coordinates(None, np.empty(0), "outside support")
    coefficients = (
        np.ones(1)
        if degree is None
        else density.compute_variate_coeffs(levels)[: degree + 1]
    )
    if not np.isfinite(coefficients).all():
        return Coordinates(None, np.empty(0), "unresolved coefficients")
    if degree is None and density.orthonormal_polynomials is legendre_polynomials:
        scale = 0.5 * len(levels) / density.support_radius
        values = scale * levels
        reason = (
            "collapsed levels"
            if np.any(np.diff(values)[multiplicity - 1 :: multiplicity] == 0)
            else None
        )
        return Coordinates(values, coefficients, reason, 0.0, 1.0, scale / len(levels))
    try:
        minimum = 1.0 if degree is None else _minimum_polynomial(density, coefficients)
        cdf = reference.common if degree is None else reference.integrate(coefficients)
    except np.linalg.LinAlgError, ValueError, FloatingPointError:
        return Coordinates(None, coefficients, "unresolved count interpolation")
    residual = float(cdf(right) - 1.0)
    slope = _minimum_slope(cdf)
    values, resolution = reference.count(levels, coefficients, cdf)
    reason = None
    if minimum < 0:
        reason = "negative fitted density"
    elif np.any(reference.measure < 0) or residual <= -1:
        reason = "invalid reference density"
    elif slope < 0 or np.any(np.diff(values) < 0):
        reason = "reversed count"
    elif np.any(np.diff(values)[multiplicity - 1 :: multiplicity] == 0):
        reason = "collapsed levels"
    return Coordinates(
        values, coefficients, reason, residual, minimum, slope, float(resolution)
    )


def ambiguous_cut(values, window, resolution):
    if not resolution or window["kind"] != "hard":
        return False
    return any(
        np.any((values != 0) & (abs(values - edge) <= resolution))
        for edge in (window["left"], window["right"])
    )


def distinct_gaps(levels, *, multiplicity=None, groups=None):
    if groups is not None:
        centers = np.asarray(levels, dtype=float)
        labels = np.asarray(groups)
        if (
            multiplicity is not None
            or centers.ndim != 1
            or not centers.size
            or labels.shape != centers.shape
            or labels.dtype.kind not in "iu"
            or np.any(labels < 0)
            or not np.isfinite(centers).all()
            or np.any(np.diff(centers) < 0)
        ):
            raise ValueError("Require sorted centers and one group per root")
        start = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1]
        resolved = labels[start] != 0
        known = labels[start][resolved]
        if len(np.unique(known)) != len(known):
            raise ValueError("Center groups must be contiguous")
        counts = np.diff(np.r_[start, len(centers)])
        base = np.repeat(centers[start], counts)
        means = centers[start] + np.add.reduceat(centers - base, start) / counts
        return np.diff(means)[resolved[:-1] & resolved[1:]]

    if multiplicity not in (1, 2) or len(levels) % multiplicity:
        raise ValueError("Incomplete symmetry blocks")
    blocks = np.asarray(levels, dtype=float).reshape(-1, multiplicity)
    return np.diff(blocks.mean(axis=1))
