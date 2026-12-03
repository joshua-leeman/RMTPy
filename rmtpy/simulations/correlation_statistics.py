from collections.abc import Iterable
from typing import cast

import numpy as np
from scipy.sparse import diags_array

from ..compounds import CompoundEnsemble, SYKCompoundEnsemble
from ..compounds.fermionic_compound import FermionicCompoundEnsemble
from ..scattering import ChannelIndices, ComplexSeries, RealSeries, to_channel_indices
from .statistics import RealizationFeatureArray, project_realization_cross_products


def to_correlation_indices(
    values: Iterable[ChannelIndices],
) -> tuple[ChannelIndices, ...]:
    normalized = tuple(to_channel_indices(row) for row in values)
    if not normalized or len(set(normalized)) != len(normalized):
        raise ValueError(
            "`correlation_indices` must be nonempty and contain unique quadruples."
        )
    return normalized


def correlation_standard_errors(
    feature_mean: RealizationFeatureArray,
    cross_products: RealizationFeatureArray,
    realizs: int,
    /,
) -> tuple[RealSeries, RealSeries]:
    if realizs < 3:
        return np.full(len(feature_mean), np.nan), np.full(len(feature_mean), np.nan)
    first_real, first_imaginary = feature_mean[:, 0], feature_mean[:, 1]
    second_real, second_imaginary = feature_mean[:, 2], feature_mean[:, 3]
    unit_projection = np.ones_like(first_real)
    zero_projection = np.zeros_like(first_real)
    real_projection = np.column_stack(
        (
            -second_real,
            -second_imaginary,
            -first_real,
            -first_imaginary,
            unit_projection,
            zero_projection,
        )
    )
    imaginary_projection = np.column_stack(
        (
            second_imaginary,
            -second_real,
            -first_imaginary,
            first_real,
            zero_projection,
            unit_projection,
        )
    )
    normalization = realizs / ((realizs - 1) * (realizs - 2) ** 2)
    real_variance = project_realization_cross_products(cross_products, real_projection)
    imaginary_variance = project_realization_cross_products(
        cross_products, imaginary_projection
    )
    return (
        np.sqrt(normalization * real_variance),
        np.sqrt(normalization * imaginary_variance),
    )


def correlation_features(
    first: ComplexSeries, second: ComplexSeries
) -> RealizationFeatureArray:
    product = first * second.conj()
    return np.column_stack(
        (first.real, first.imag, second.real, second.imag, product.real, product.imag)
    )


def connected_covariance(products: np.ndarray, realizs: int) -> np.ndarray:
    if realizs < 2:
        return np.zeros(products.shape[:-1], dtype=np.complex128)
    return (
        products[..., 2] + products[..., 8] + 1j * (products[..., 7] - products[..., 3])
    ) / (realizs - 1)


def validate_correlation_compound(
    _: object, _attribute: object, compound: CompoundEnsemble
) -> None:
    if compound.num_open_channels > compound.ensemble.dimension:
        raise ValueError(
            "The number of channels must not exceed the Hilbert-space dimension."
        )
    if not isinstance(compound, FermionicCompoundEnsemble):
        return
    if isinstance(compound, SYKCompoundEnsemble):
        compound.validate_channels()
        return

    coupling = compound.conjugated_coupling_matrix
    values = cast(ComplexSeries, np.asarray(coupling.data, dtype=np.complex128))
    tolerance = 128 * np.finfo(compound.ensemble.real_dtype).eps
    scale = float(cast(np.floating, np.max(np.abs(values), initial=0.0)))
    if np.any(np.abs(values.imag) > tolerance * scale):
        raise ValueError("VWZ requires real channel couplings in the comparison basis.")

    gram = coupling @ coupling.conj().T
    off_diagonal = gram - diags_array(gram.diagonal())
    diagonal = cast(RealSeries, np.asarray(np.abs(gram.diagonal()), dtype=np.float64))
    off_values = cast(ComplexSeries, np.asarray(off_diagonal.data, dtype=np.complex128))
    scale = float(np.max(diagonal, initial=0.0))
    if np.any(np.abs(off_values) > tolerance * scale):
        raise ValueError(
            "VWZ requires orthogonal channel couplings and a diagonal mean S. "
            + "This compound requires a channel-basis transformation."
        )
