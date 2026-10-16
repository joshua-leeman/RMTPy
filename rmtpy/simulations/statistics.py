import numpy as np

type RealizationFeatureArray = np.ndarray[tuple[int, int], np.dtype[np.floating]]


CROSS_PRODUCT_CHUNK_SIZE: int = 4096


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

    row_indices, col_indices = np.triu_indices(feature_mean.shape[1])
    for start in range(0, len(row_indices), CROSS_PRODUCT_CHUNK_SIZE):
        stop = start + CROSS_PRODUCT_CHUNK_SIZE
        block = slice(start, stop)
        rows = row_indices[block]
        cols = col_indices[block]

        cross_products[:, block] += (
            mean_difference[:, rows]
            * mean_difference[:, cols]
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

    row_indices, col_indices = np.triu_indices(feature_mean.shape[1])
    for start in range(0, len(row_indices), CROSS_PRODUCT_CHUNK_SIZE):
        stop = start + CROSS_PRODUCT_CHUNK_SIZE
        block = slice(start, stop)
        rows = row_indices[block]
        cols = col_indices[block]

        cross_products[:, block] += contribution_cross_products[
            :, block
        ] + mean_difference[:, rows] * mean_difference[:, cols] * (
            realizs * contribution_realizs / total_realizs
        )


def project_realization_cross_products(
    cross_products: RealizationFeatureArray,
    projection: RealizationFeatureArray,
) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    row_indices, col_indices = np.triu_indices(projection.shape[1])
    projected_sum = np.zeros(len(projection), dtype=np.float64)
    absolute_term_sum = np.zeros_like(projected_sum)

    for start in range(0, len(row_indices), CROSS_PRODUCT_CHUNK_SIZE):
        stop = start + CROSS_PRODUCT_CHUNK_SIZE
        block = slice(start, stop)
        rows = row_indices[block]
        cols = col_indices[block]
        diagonal_entries = np.asarray(rows == cols, dtype=np.bool_)

        projection_terms = (
            cross_products[:, block]
            * projection[:, rows]
            * projection[:, cols]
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
