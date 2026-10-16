from typing import cast

import numpy as np

from ..statistics import RealizationFeatureArray, project_realization_cross_products


def transmission_standard_error(
    mean_amplitude: np.ndarray[tuple[int], np.dtype[np.complexfloating]],
    centered_products: RealizationFeatureArray,
    realizs: int,
    /,
) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    if realizs < 2:
        return np.full(len(mean_amplitude), np.nan)

    projection = -2 * np.column_stack((mean_amplitude.real, mean_amplitude.imag))
    projected_variance = project_realization_cross_products(centered_products, projection)

    amplitude_variance = centered_products[:, 0] + centered_products[:, 2]
    noise_squared = amplitude_variance / (realizs * (realizs - 1))
    roundoff = (
        (64 * np.finfo(np.float64).eps * 4)
        * np.abs(mean_amplitude) ** 2
        * amplitude_variance
    )

    raw_transmission = 1 - np.abs(mean_amplitude) ** 2
    clipping_difference = np.abs(raw_transmission - np.clip(raw_transmission, 0.0, 1.0))
    clipping_tolerance = (
        64 * np.finfo(np.float64).eps * np.maximum(1.0, np.abs(raw_transmission))
    )
    clipping_is_small = clipping_difference <= clipping_tolerance

    zero_variance = cast(
        np.ndarray[tuple[int], np.dtype[np.bool_]],
        amplitude_variance == 0,
    )
    above_noise = np.abs(mean_amplitude) ** 2 > noise_squared
    above_roundoff = projected_variance > roundoff
    valid: np.ndarray[tuple[int], np.dtype[np.bool_]] = np.asarray(
        clipping_is_small & (zero_variance | above_noise & above_roundoff),
        dtype=np.bool_,
    )

    errors = np.sqrt(projected_variance / (realizs * (realizs - 1)))
    errors[~valid] = np.nan

    return errors
