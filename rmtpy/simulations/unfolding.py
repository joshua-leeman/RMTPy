from functools import cached_property
from typing import cast

import attrs
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import PchipInterpolator

from ..density import (
    DensityModel,
    array_of_floats,
    unfold_values_with_cdf,
    unfold_widths_with_cdf,
)
from ..polynomials import FloatFunction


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


def _is_max_degree_within_limit(
    factory: TruncatedPolynomialCDFFactory,
    _: attrs.Attribute[tuple[int, ...]],
    degrees: tuple[int, ...],
) -> None:
    if max(degrees) > factory.density.max_polynomial_degree:
        raise ValueError("Truncated CDF degree cannot exceed DensityModel degree.")


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class TruncatedPolynomialCDFFactory:
    density: DensityModel = attrs.field(
        validator=attrs.validators.instance_of(DensityModel),
    )
    density_name: str = attrs.field(
        default="",
        converter=str,
        validator=attrs.validators.min_len(1),
    )
    degrees: tuple[int, ...] = attrs.field(
        default=(0,),
        converter=tuple,
        validator=attrs.validators.deep_iterable(
            member_validator=(
                attrs.validators.instance_of(int),
                attrs.validators.ge(0),
            ),
            iterable_validator=_is_max_degree_within_limit,
        ),
        repr=False,
    )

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

    def build_interpolator(
        self,
        *,
        pdf_values: np.ndarray[tuple[int], np.dtype[np.floating]],
    ) -> PchipInterpolator:
        cdf_values = cumulative_trapezoid(y=pdf_values, x=self.input_grid, initial=0)
        return PchipInterpolator(x=self.input_grid, y=cdf_values, extrapolate=True)

    def interpolators_from_coeffs(
        self,
        coeffs: np.ndarray[tuple[int], np.dtype[np.floating]],
        /,
    ) -> tuple[PchipInterpolator, ...]:
        coeffs = np.asarray(coeffs)
        if self.degrees and len(coeffs) <= max(self.degrees):
            raise ValueError("Coefficient array is shorter than the requested degree.")

        interpolators: list[PchipInterpolator] = []
        polynomial_sum = np.zeros_like(self.input_grid, dtype=np.float64)
        next_degree = 0

        for degree in self.degrees:
            polynomial_sum += cast(
                np.ndarray[tuple[int], np.dtype[np.floating]],
                np.sum(
                    coeffs[next_degree : degree + 1, None]
                    * self.polynomials[next_degree : degree + 1],
                    axis=0,
                ),
            )
            next_degree = degree + 1
            interpolators.append(
                self.build_interpolator(
                    pdf_values=self.polynomial_weight * polynomial_sum
                )
            )

        return tuple(interpolators)
