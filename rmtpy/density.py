from functools import cached_property, partial
from typing import cast

import attrs
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from .polynomials import FloatFunction, OrthonormalPolynomials
from .validators import is_support, to_support_pair, validate_support

type Support = tuple[float, float]


MAX_POLYNOMIAL_DEGREE: int = 4

SUPPORT_SCALE_FACTOR: float = 1.2

GAUSSIAN_KERNEL_STANDARD_DEVIATION: float = 2.0

NUM_INTERPOLATION_POINTS: int = 1000


def array_of_floats(
    *,
    support: Support,
    num_pts: int,
    log_base: float | None = None,
) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    validate_support(support)
    if log_base is None:
        return np.linspace(*support, num_pts)
    else:
        return np.logspace(*support, num_pts, base=log_base)


def compute_bin_centers(
    bins: np.ndarray[tuple[int], np.dtype[np.floating]],
) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    if bins.ndim != 1:
        raise ValueError("`bins` must be one-dimensional.")
    if len(bins) < 2:
        raise ValueError("At least two histogram bin edges are required.")
    if np.any(np.diff(bins) <= 0):
        raise ValueError("`bins` must be strictly increasing.")

    if np.all(bins > 0.0):
        neighbor_ratio = cast(np.floating, bins[1] / bins[0])
        if np.allclose(bins[1:] / bins[:-1], neighbor_ratio):
            return np.sqrt(bins[:-1] * bins[1:])

    return (bins[:-1] + bins[1:]) / 2


def build_pdf_interpolator_from_histogram(
    histogram: np.ndarray[tuple[int], np.dtype[np.floating]],
    *,
    bins: np.ndarray[tuple[int], np.dtype[np.floating]],
    kernel_std_dev: float = GAUSSIAN_KERNEL_STANDARD_DEVIATION,
) -> PchipInterpolator:
    centers = compute_bin_centers(bins)
    pdf_values = gaussian_filter1d(histogram, sigma=kernel_std_dev)

    pdf = PchipInterpolator(x=centers, y=pdf_values, extrapolate=True)

    mass = pdf.integrate(cast(float, bins[0]), cast(float, bins[-1]))
    if not np.isfinite(mass) or mass <= 0.0:
        raise ValueError("Sampled density must have positive finite mass.")

    coefficients = cast(np.ndarray[tuple[int, int], np.dtype[np.floating]], pdf.c)
    coefficients /= mass

    return pdf


def build_cdf_interpolator_from_pdf(
    pdf: FloatFunction,
    *,
    lerp_pts: np.ndarray[tuple[int], np.dtype[np.floating]],
    left_tail_mass: float = 0.0,
) -> PchipInterpolator:
    if lerp_pts.ndim != 1:
        raise ValueError("CDF interpolation `inputs` must be one-dimensional.")
    if len(lerp_pts) < 2:
        raise ValueError("CDF interpolation requires at least two entries in `inputs`.")
    if not np.all(np.isfinite(lerp_pts)):
        raise ValueError("CDF interpolation `inputs` must be finite.")
    if np.any(np.diff(lerp_pts) <= 0):
        raise ValueError("CDF interpolation `inputs` must be strictly increasing.")
    if not np.isfinite(left_tail_mass) or left_tail_mass < 0.0:
        raise ValueError("`left_tail_mass` must be a finite non-negative number.")

    integral = cumulative_trapezoid(y=pdf(lerp_pts), x=lerp_pts, initial=0)
    cdf_values = left_tail_mass + integral

    return PchipInterpolator(x=lerp_pts, y=cdf_values, extrapolate=True)


def build_sampled_cdf_interpolator(
    pdf: FloatFunction,
    *,
    lerp_pts: np.ndarray[tuple[int], np.dtype[np.floating]],
) -> PchipInterpolator:
    pdf_values = pdf(lerp_pts)
    mass = cast(float, cumulative_trapezoid(pdf_values, lerp_pts, initial=0)[-1])
    if not np.isfinite(mass) or mass <= 0.0:
        raise ValueError("Sampled CDF must have positive finite mass.")

    return build_cdf_interpolator_from_pdf(lambda _: pdf_values / mass, lerp_pts=lerp_pts)


def compute_histogram(
    counts: np.ndarray[tuple[int], np.dtype[np.intp]],
    *,
    bins: np.ndarray[tuple[int], np.dtype[np.floating]],
) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    if bins.ndim != 1 or counts.ndim != 1:
        raise ValueError("`bins` and `counts` must be one-dimensional.")
    if len(bins) != len(counts) + 1:
        raise ValueError("`bins` must have exactly one more entry than `counts`.")
    if np.any(np.diff(bins) <= 0):
        raise ValueError("`bins` must be strictly increasing.")
    if np.any(counts < 0):
        raise ValueError("`counts` must be non-negative.")

    total_counts = np.sum(counts)
    if total_counts == 0:
        raise ValueError("Cannot normalize histogram with zero total counts.")

    return counts / (total_counts * np.diff(bins))


def unfold_values_with_cdf(
    values: np.ndarray[tuple[int], np.dtype[np.floating]],
    *,
    cdf: FloatFunction | None = None,
    dimension: int,
) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    if cdf is None:
        return values

    return dimension * (cdf(values) - cdf(np.array([0.0])))


def unfold_widths_with_cdf(
    *,
    widths: np.ndarray[tuple[int], np.dtype[np.floating]],
    centers: np.ndarray[tuple[int], np.dtype[np.floating]],
    cdf: FloatFunction | None = None,
    dimension: int,
) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    if cdf is None:
        return widths

    return dimension * (cdf(centers + widths / 2) - cdf(centers - widths / 2))


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class DensityModel:
    dimension: int = attrs.field(
        converter=int,
        validator=attrs.validators.gt(0),
    )
    support: Support = attrs.field(
        converter=to_support_pair,
        validator=is_support,
    )
    max_polynomial_degree: int = attrs.field(
        default=MAX_POLYNOMIAL_DEGREE,
        converter=int,
        validator=attrs.validators.ge(0),
    )

    orthonormal_polynomials: OrthonormalPolynomials = attrs.field(
        validator=attrs.validators.is_callable(),
    )
    polynomial_weight: FloatFunction = attrs.field(
        validator=attrs.validators.is_callable(),
    )

    support_scale_factor: float = attrs.field(
        default=SUPPORT_SCALE_FACTOR,
        converter=float,
        validator=attrs.validators.ge(1.0),
        repr=False,
    )
    kernel_std_dev: float = attrs.field(
        default=GAUSSIAN_KERNEL_STANDARD_DEVIATION,
        converter=float,
        validator=attrs.validators.gt(0.0),
        repr=False,
    )
    num_lerp_pts: int = attrs.field(
        default=NUM_INTERPOLATION_POINTS,
        converter=int,
        validator=attrs.validators.gt(1),
        repr=False,
    )

    @cached_property
    def _weight_cdf_interpolator(self) -> PchipInterpolator:
        return build_cdf_interpolator_from_pdf(
            self.polynomial_weight,
            lerp_pts=np.linspace(*self.plot_range, self.num_lerp_pts),
        )

    @property
    def support_radius(self) -> float:
        return (self.support[1] - self.support[0]) / 2

    @property
    def plot_range(self) -> Support:
        center = sum(self.support) / 2
        radius = self.support_scale_factor * self.support_radius
        return center - radius, center + radius

    def compute_variate_coeffs(
        self,
        sample: np.ndarray[tuple[int], np.dtype[np.floating]],
        /,
    ) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
        if sample.ndim != 1 or sample.size == 0 or not np.all(np.isfinite(sample)):
            raise ValueError("Coefficient samples must be finite, nonempty spectra.")

        polynomials = self.evaluate_orthonormal_polynomials(sample)
        return cast(
            np.ndarray[tuple[int], np.dtype[np.floating]], np.mean(polynomials, axis=1)
        )

    def evaluate_orthonormal_polynomials(
        self,
        inputs: np.ndarray[tuple[int], np.dtype[np.floating]],
        /,
    ) -> np.ndarray[tuple[int, int], np.dtype[np.floating]]:
        center = sum(self.support) / 2
        x = (inputs - center) / self.support_radius

        return self.orthonormal_polynomials(x, degree=self.max_polynomial_degree)

    def variate_pdf(
        self,
        inputs: np.ndarray[tuple[int], np.dtype[np.floating]],
        /,
        *,
        coeffs: np.ndarray[tuple[int], np.dtype[np.floating]] | None = None,
        sample: np.ndarray[tuple[int], np.dtype[np.floating]] | None = None,
    ) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
        if coeffs is None:
            if sample is None:
                raise ValueError("At least one of `coeffs` or `sample` must be provided.")

            return self.variate_pdf(inputs, coeffs=self.compute_variate_coeffs(sample))

        orthonormal_polynomials = self.evaluate_orthonormal_polynomials(inputs)
        weight_function = self.polynomial_weight(inputs)

        polynomial_expansion = cast(
            np.ndarray[tuple[int], np.dtype[np.floating]],
            np.sum(coeffs[:, None] * orthonormal_polynomials, axis=0),
        )

        return weight_function * polynomial_expansion

    def variate_cdf(
        self,
        inputs: np.ndarray[tuple[int], np.dtype[np.floating]],
        /,
        *,
        coeffs: np.ndarray[tuple[int], np.dtype[np.floating]] | None = None,
        sample: np.ndarray[tuple[int], np.dtype[np.floating]] | None = None,
    ) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
        cdf_interpolator = build_cdf_interpolator_from_pdf(
            partial(self.variate_pdf, coeffs=coeffs, sample=sample),
            lerp_pts=array_of_floats(support=self.plot_range, num_pts=self.num_lerp_pts),
            left_tail_mass=0.0,
        )

        return cdf_interpolator(inputs)

    def weight_pdf(
        self,
        inputs: np.ndarray[tuple[int], np.dtype[np.floating]],
        /,
    ) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
        return self.polynomial_weight(inputs)

    def weight_cdf(
        self,
        inputs: np.ndarray[tuple[int], np.dtype[np.floating]],
        /,
    ) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
        return self._weight_cdf_interpolator(inputs)
