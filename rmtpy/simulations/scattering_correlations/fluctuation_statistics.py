import operator
from collections.abc import Iterable
from typing import cast

import numpy as np

from ..statistics import (
    jackknife_standard_error as jackknife_standard_error,
)
from ..statistics import (
    merge_realization_cross_products,
)
from ..statistics import (
    to_jackknife_blocks as to_jackknife_blocks,
)

type RealArray = np.ndarray[tuple[int, ...], np.dtype[np.floating]]
type ComplexArray = np.ndarray[tuple[int, ...], np.dtype[np.complexfloating]]
type IntegerArray = np.ndarray[tuple[int, ...], np.dtype[np.integer]]


def to_inelastic_indices(
    values: Iterable[tuple[int, int]],
) -> tuple[tuple[int, int], ...]:
    rows = []
    for row in values:
        items = tuple(row)
        if len(items) != 2 or any(isinstance(i, (bool, np.bool_)) for i in items):
            raise ValueError("Inelastic indices require two integer channels.")
        a, b = (operator.index(i) for i in items)
        if min(a, b) < 0 or a == b:
            raise ValueError("Inelastic indices must be nonnegative and off-diagonal.")
        rows.append((a, b))
    if len(set(rows)) != len(rows):
        raise ValueError("Inelastic indices must be unique.")
    return tuple(rows)


def pool_groups(
    means: RealArray, products: RealArray, counts: IntegerArray, exclude: int = -1
) -> tuple[RealArray, RealArray, int]:
    mean, cross_products = np.zeros(means.shape[1:]), np.zeros(products.shape[1:])
    count = 0
    for group, size in enumerate(counts):
        if group == exclude or not size:
            continue
        merge_realization_cross_products(
            mean.reshape(-1, mean.shape[-1]),
            cross_products.reshape(-1, cross_products.shape[-1]),
            count,
            means[group].reshape(-1, mean.shape[-1]),
            products[group].reshape(-1, cross_products.shape[-1]),
            int(size),
        )
        count += int(size)
    return mean, cross_products, count


def packed_entry(products: RealArray, size: int, i: int, j: int) -> RealArray:
    i, j = min(i, j), max(i, j)
    return products[..., i * (2 * size - i + 1) // 2 + j - i]


def inelastic_statistics(
    mean: RealArray, products: RealArray, count: int
) -> dict[str, RealArray | ComplexArray]:
    shape = mean.shape[:-1]
    if count < 2:
        return {
            name: np.full(
                shape,
                np.nan,
                complex
                if name in ("inelastic_correlation", "anomalous_correlation")
                else float,
            )
            for name in (
                "inelastic_correlation",
                "anomalous_correlation",
                "cross_section_correlation",
                "gaussian_cross_section",
                "gaussian_cross_section_plugin",
                "non_gaussian_residual",
                "non_gaussian_residual_plugin",
            )
        }
    xu, yv = packed_entry(products, 6, 0, 2), packed_entry(products, 6, 1, 3)
    xv, yu = packed_entry(products, 6, 0, 3), packed_entry(products, 6, 1, 2)
    normal = (xu + yv + 1j * (yu - xv)) / (count - 1)
    anomalous = (xu - yv + 1j * (xv + yu)) / (count - 1)
    first, second = mean[..., 0] + 1j * mean[..., 1], mean[..., 2] + 1j * mean[..., 3]
    circular = np.abs(normal) ** 2
    gaussian_plugin = (
        circular
        + np.abs(anomalous) ** 2
        + 2
        * np.real(
            first.conj() * second * normal + first.conj() * second.conj() * anomalous
        )
    )
    cross_section = packed_entry(products, 6, 4, 5) / (count - 1)
    gaussian = unbiased_gaussian_contraction(mean, products, count)
    return dict(
        inelastic_correlation=normal,
        anomalous_correlation=anomalous,
        cross_section_correlation=cross_section,
        gaussian_cross_section=gaussian,
        gaussian_cross_section_plugin=gaussian_plugin,
        non_gaussian_residual=cross_section - gaussian,
        non_gaussian_residual_plugin=cross_section - gaussian_plugin,
    )


def unbiased_gaussian_contraction(
    mean: RealArray, products: RealArray, count: int
) -> RealArray:
    """Order-2/order-4 U-statistic for the Gaussian intensity contraction.

    Its population target is |E(XY*)|² + |E(XY)|² - 2|EX|²|EY|²,
    including nonzero means and anomalous correlations. The distinct-index
    sums are expanded around the sample means to avoid large raw fourth
    moments. No Gaussian assumption is made about the samples.
    """
    if count < 4:
        return np.full(mean.shape[:-1], np.nan)
    # A = sum (x-mx)(y-my)^T for the two real components of each amplitude.
    a = np.stack(
        [packed_entry(products, 6, i, j) for i in (0, 1) for j in (2, 3)],
        axis=-1,
    ).reshape((*mean.shape[:-1], 2, 2))
    mx, my = mean[..., :2], mean[..., 2:4]
    qx = packed_entry(products, 6, 0, 0) + packed_entry(products, 6, 1, 1)
    qy = packed_entry(products, 6, 2, 2) + packed_entry(products, 6, 3, 3)
    am = cast(RealArray, np.einsum("...ij,...j->...i", a, my))
    atm = cast(RealArray, np.einsum("...ij,...i->...j", a, mx))
    mean_cross = np.sum(mx * am, axis=-1)
    tx = np.stack([packed_entry(products, 6, i, 5) for i in (0, 1)], axis=-1) - 2 * am
    ty = np.stack([packed_entry(products, 6, i, 4) for i in (2, 3)], axis=-1) - 2 * atm
    third = np.sum(mx * tx + my * ty, axis=-1)
    # sum |X-mean(X)|² |Y-mean(Y)|², recovered from intensity covariance.
    fourth = (
        packed_entry(products, 6, 4, 5) + qx * qy / count - 2 * third - 4 * mean_cross
    )
    n = count
    return (
        4 * mean_cross / (n - 1)
        - 4 * third / ((n - 1) * (n - 2))
        + (
            2 * (n - 1) * (n - 4) * np.sum(a**2, axis=(-2, -1))
            - 2 * n * (n - 5) * fourth
            - 2 * qx * qy
        )
        / (n * (n - 1) * (n - 2) * (n - 3))
    )
