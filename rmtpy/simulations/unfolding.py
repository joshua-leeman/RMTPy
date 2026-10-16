from functools import cached_property
from typing import cast

import attrs
import numpy as np
from scipy.interpolate import PchipInterpolator

from ..density import (
    DensityModel,
    build_cdf_interpolator_from_pdf,
    unfold_values_with_cdf,
    unfold_widths_with_cdf,
)
from ..grids import array_of_floats
from ..polynomials import FloatFunction

POLYNOMIAL_DEGREE_MIN: int = 1


POLYNOMIAL_DEGREE_STEP: int = 1


def truncated_polynomial_degree_range(
    *,
    max_degree: int,
    min_degree: int = POLYNOMIAL_DEGREE_MIN,
    degree_step: int = POLYNOMIAL_DEGREE_STEP,
) -> range:
    return range(min_degree, max_degree + 1, degree_step)


def unfold_values(
    values: np.ndarray[tuple[int], np.dtype[np.floating]],
    /,
    *,
    cdf: FloatFunction,
    dimension: int,
) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    return unfold_values_with_cdf(values, cdf=cdf, dimension=dimension)


def unfold_widths(
    widths: np.ndarray[tuple[int], np.dtype[np.floating]],
    /,
    *,
    centers: np.ndarray[tuple[int], np.dtype[np.floating]],
    cdf: FloatFunction,
    dimension: int,
) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    return unfold_widths_with_cdf(
        widths=widths,
        centers=centers,
        cdf=cdf,
        dimension=dimension,
    )


def unfold_time_delays(
    time_delays: np.ndarray[tuple[int], np.dtype[np.floating]],
    *,
    energy: float,
    cdf: FloatFunction,
    dimension: int,
) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    valid_time_delays = time_delays[np.isfinite(time_delays) & (time_delays > 0.0)]
    if valid_time_delays.size == 0:
        return valid_time_delays

    reciprocal_widths = np.reciprocal(valid_time_delays)
    unfolded_widths = unfold_widths(
        reciprocal_widths,
        centers=np.full_like(reciprocal_widths, energy),
        cdf=cdf,
        dimension=dimension,
    )
    valid_unfolded_widths = unfolded_widths[
        np.isfinite(unfolded_widths) & (unfolded_widths > 0.0)
    ]

    return np.reciprocal(valid_unfolded_widths)


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class TruncatedPolynomialCDFFactory:
    density: DensityModel = attrs.field(
        validator=attrs.validators.instance_of(DensityModel),
    )
    degrees: tuple[int, ...] = attrs.field(
        default=(),
        converter=(sorted, tuple),
        validator=attrs.validators.deep_iterable(
            member_validator=(attrs.validators.instance_of(int), attrs.validators.ge(1)),
            iterable_validator=attrs.validators.instance_of(tuple),
        ),
        repr=False,
    )

    def __attrs_post_init__(self) -> None:
        if self.degrees and max(self.degrees) > self.density.max_polynomial_degree:
            raise ValueError("Truncated CDF degree cannot exceed DensityModel degree.")

    @cached_property
    def input_grid(self) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
        array_of_inputs = array_of_floats(
            support=self.density.plot_range,
            num_pts=self.density.num_lerp_pts,
        )
        array_of_inputs.flags.writeable = False

        return array_of_inputs

    @cached_property
    def polynomials(self) -> np.ndarray[tuple[int, int], np.dtype[np.floating]]:
        polynomial_values = self.density.evaluate_orthonormal_polynomials(self.input_grid)
        polynomial_values.flags.writeable = False

        return polynomial_values

    @cached_property
    def polynomial_weight(self) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
        weights = self.density.polynomial_weight(self.input_grid)
        weights.flags.writeable = False

        return weights

    def build_interpolator_from_pdf(
        self,
        *,
        pdf_values: np.ndarray[tuple[int], np.dtype[np.floating]],
    ) -> PchipInterpolator:
        return build_cdf_interpolator_from_pdf(
            lambda _: pdf_values,
            lerp_pts=self.input_grid,
        )

    def build_interpolators_from_coeffs(
        self,
        coeffs: np.ndarray[tuple[int], np.dtype[np.floating]],
        /,
    ) -> tuple[PchipInterpolator, ...]:
        if not self.degrees:
            return ()
        if len(coeffs) <= max(self.degrees):
            raise ValueError("Coefficient array is shorter than the requested degree.")

        interpolators: dict[int, PchipInterpolator] = {}
        polynomial_sum = np.zeros_like(self.input_grid, dtype=np.float64)
        next_degree = 0
        for degree in sorted(set(self.degrees)):
            polynomial_sum += cast(
                np.ndarray[tuple[int], np.dtype[np.floating]],
                np.sum(
                    coeffs[next_degree : degree + 1, None]
                    * self.polynomials[next_degree : degree + 1],
                    axis=0,
                ),
            )
            interpolators[degree] = self.build_interpolator_from_pdf(
                pdf_values=self.polynomial_weight * polynomial_sum,
            )
            next_degree = degree + 1

        return tuple(interpolators[degree] for degree in self.degrees)
