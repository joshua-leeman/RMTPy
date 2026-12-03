import operator
from typing import cast

import numpy as np

type RealizationFeatureArray = np.ndarray[tuple[int, int], np.dtype[np.floating]]
type RealArray = np.ndarray[tuple[int, ...], np.dtype[np.floating]]
type IntegerArray = np.ndarray[tuple[int, ...], np.dtype[np.integer]]
type ComplexArray = np.ndarray[tuple[int, ...], np.dtype[np.complexfloating]]

TRANSMISSION_ESTIMATOR: str = "transmission-u2-v1"
SCATTERING_ESTIMATOR: str = "scattering-u2-u4-v1"
ENHANCEMENT_ESTIMATOR: str = "enhancement-group-jackknife-u2-v1"


CROSS_PRODUCT_CHUNK_SIZE: int = 4096
_PACKED_INDICES = {width: np.triu_indices(width) for width in (2, 4, 6)}


def to_jackknife_blocks(value: int) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("Jackknife block count must be an integer.")
    value = operator.index(value)
    if value < 3:
        raise ValueError("At least three jackknife blocks are required.")
    return value


def jackknife_standard_error(
    full: RealArray, replicates: RealArray, sizes: IntegerArray, count: int
) -> RealArray:
    return jackknife_statistics(full, replicates, sizes, count)[2]


def jackknife_statistics(
    full: RealArray, replicates: RealArray, sizes: IntegerArray, count: int
) -> tuple[RealArray, RealArray, RealArray]:
    """Weighted group-jackknife estimate, signed bias, and approximate SE.

    The mean of the pseudovalues removes the leading 1/n bias of a regular
    statistic. This is not a claim of exact unbiasedness for nonlinear ratios.
    """
    if (
        len(sizes) < 3
        or count < 3
        or np.any(sizes <= 0)
        or np.any(sizes >= count)
        or int(np.sum(sizes)) != count
    ):
        return (
            np.full(full.shape, np.nan),
            np.full(full.shape, np.nan),
            np.full(full.shape, np.nan),
        )
    weights = sizes.reshape((-1,) + (1,) * full.ndim) / count
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        pseudovalues = full + (1 - weights) * (full - replicates) / weights
        center = cast(RealArray, np.sum(weights * pseudovalues, axis=0))
        variance = cast(
            RealArray,
            np.sum(weights * (pseudovalues - center) ** 2, axis=0) / (len(sizes) - 1),
        )
    valid = cast(
        np.ndarray[tuple[int, ...], np.dtype[np.bool_]],
        np.isfinite(full)
        & np.all(np.isfinite(replicates), axis=0)
        & np.isfinite(center)
        & np.isfinite(variance),
    )
    return (
        np.where(valid, center, np.nan),
        np.where(valid, full - center, np.nan),
        np.where(valid, np.sqrt(variance), np.nan),
    )


def transmission_estimates(
    mean: ComplexArray, centered_norm_sum: RealArray, count: int
) -> tuple[RealArray, RealArray]:
    """Exactly unbiased IID transmission and the previous clipped plug-in."""
    raw = 1 - np.abs(mean) ** 2
    plugin = np.clip(raw, 0.0, 1.0) if count else np.zeros(mean.shape)
    corrected = (
        raw + centered_norm_sum / (count * (count - 1))
        if count >= 2
        else np.full(mean.shape, np.nan)
    )
    return corrected, plugin


def update_complex_variance(
    values: ComplexArray, mean: ComplexArray, centered_norm_sum: RealArray, count: int
) -> None:
    """Welford update for the sum of squared complex deviations."""
    if not np.all(np.isfinite(values)):
        raise ValueError("Realization amplitudes must be finite.")
    if count == 0:
        mean[:] = values
        centered_norm_sum.fill(0.0)
        return
    delta = values - mean
    mean[:] += delta / (count + 1)
    centered_norm_sum[:] += np.abs(delta) ** 2 * (count / (count + 1))


def merge_complex_variance(
    mean: ComplexArray,
    centered_norm_sum: RealArray,
    count: int,
    other_mean: ComplexArray,
    other_centered_norm_sum: RealArray,
    other_count: int,
) -> None:
    if not other_count:
        return
    if not count:
        mean[:] = other_mean
        centered_norm_sum[:] = other_centered_norm_sum
        return
    delta = other_mean - mean
    total = count + other_count
    mean[:] += delta * (other_count / total)
    centered_norm_sum[:] += other_centered_norm_sum + np.abs(delta) ** 2 * (
        count * other_count / total
    )


def _cross_product_indices(width: int) -> tuple[np.ndarray, np.ndarray]:
    indices = _PACKED_INDICES.get(width)
    return np.triu_indices(width) if indices is None else indices


def nearest_neighbor_spacings(
    values: np.ndarray[tuple[int], np.dtype[np.floating]],
    /,
    *,
    degeneracy: int = 1,
) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    spacings = np.diff(np.sort(values))

    if degeneracy > 1:
        spacings = np.repeat(spacings[1::degeneracy], degeneracy)
        spacings /= degeneracy

    return spacings


def update_realization_cross_products(
    feature_values: RealizationFeatureArray,
    feature_mean: RealizationFeatureArray,
    cross_products: RealizationFeatureArray,
    realizs: int,
) -> None:
    if not np.all(np.isfinite(feature_values)):
        raise ValueError("Realization features must be finite.")

    if realizs == 0:
        feature_mean[:] = feature_values
        cross_products.fill(0.0)
        return

    mean_difference = feature_values - feature_mean
    feature_mean[:] += mean_difference / (realizs + 1)

    row_indices, column_indices = _cross_product_indices(feature_mean.shape[1])
    for start in range(0, len(row_indices), CROSS_PRODUCT_CHUNK_SIZE):
        stop = start + CROSS_PRODUCT_CHUNK_SIZE
        block = slice(start, stop)
        rows = row_indices[block]
        columns = column_indices[block]

        cross_products[:, block] += (
            mean_difference[:, rows]
            * mean_difference[:, columns]
            * (realizs / (realizs + 1))
        )


def merge_realization_cross_products(
    feature_mean: RealizationFeatureArray,
    cross_products: RealizationFeatureArray,
    realizs: int,
    contribution_mean: RealizationFeatureArray,
    contribution_cross_products: RealizationFeatureArray,
    contribution_realizs: int,
) -> None:
    if contribution_realizs == 0:
        return

    if realizs == 0:
        feature_mean[:] = contribution_mean
        cross_products[:] = contribution_cross_products
        return

    total_realizs = realizs + contribution_realizs
    mean_difference = contribution_mean - feature_mean
    feature_mean[:] += contribution_realizs / total_realizs * mean_difference

    row_indices, column_indices = _cross_product_indices(feature_mean.shape[1])
    for start in range(0, len(row_indices), CROSS_PRODUCT_CHUNK_SIZE):
        stop = start + CROSS_PRODUCT_CHUNK_SIZE
        block = slice(start, stop)
        rows = row_indices[block]
        columns = column_indices[block]

        cross_products[:, block] += contribution_cross_products[
            :, block
        ] + mean_difference[:, rows] * mean_difference[:, columns] * (
            realizs * contribution_realizs / total_realizs
        )


def project_realization_cross_products(
    cross_products: RealizationFeatureArray,
    projection: RealizationFeatureArray,
) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    row_indices, column_indices = _cross_product_indices(projection.shape[1])
    projected_sum = np.zeros(len(projection), dtype=np.float64)
    absolute_term_sum = np.zeros_like(projected_sum)

    for start in range(0, len(row_indices), CROSS_PRODUCT_CHUNK_SIZE):
        stop = start + CROSS_PRODUCT_CHUNK_SIZE
        block = slice(start, stop)
        rows = row_indices[block]
        columns = column_indices[block]
        diagonal_entries = np.asarray(rows == columns, dtype=np.bool_)

        projection_terms = (
            cross_products[:, block]
            * projection[:, rows]
            * projection[:, columns]
            * np.where(diagonal_entries, 1.0, 2.0)
        )
        projected_sum[:] += np.sum(projection_terms, axis=1)
        absolute_term_sum[:] += np.sum(np.abs(projection_terms), axis=1)

    tolerance = 64 * np.finfo(np.float64).eps * absolute_term_sum
    if (
        not np.all(np.isfinite(projected_sum))
        or not np.all(np.isfinite(absolute_term_sum))
        or np.any(projected_sum < -tolerance)
    ):
        raise ValueError("Realization covariance has an invalid projected variance.")

    return np.maximum(projected_sum, 0.0)
