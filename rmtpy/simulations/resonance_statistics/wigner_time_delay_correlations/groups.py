import numpy as np

from ...statistics import (
    jackknife_standard_error as jackknife_standard_error,
)
from ...statistics import (
    merge_realization_cross_products,
)
from ...statistics import (
    to_jackknife_blocks as to_jackknife_blocks,
)

type RealArray = np.ndarray[tuple[int, ...], np.dtype[np.floating]]
type ComplexArray = np.ndarray[tuple[int, ...], np.dtype[np.complexfloating]]
type IntegerArray = np.ndarray[tuple[int, ...], np.dtype[np.integer]]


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
