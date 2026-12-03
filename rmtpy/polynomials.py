from collections.abc import Callable
from functools import lru_cache
from typing import Protocol, cast

import numba
import numpy as np

type FloatFunction = Callable[
    [np.ndarray[tuple[int], np.dtype[np.floating]]],
    np.ndarray[tuple[int], np.dtype[np.floating]],
]

NUM_QUADRATURES_CACHED: int = 8

DEFAULT_QUADRATURE_DEGREE: int = 64


class OrthonormalPolynomials(Protocol):
    def __call__(
        self,
        x: np.ndarray[tuple[int], np.dtype[np.floating]],
        /,
        *,
        degree: int,
    ) -> np.ndarray[tuple[int, int], np.dtype[np.floating]]: ...


@lru_cache(maxsize=NUM_QUADRATURES_CACHED)
def gaussian_hermite_quadrature(
    *,
    degree: int = DEFAULT_QUADRATURE_DEGREE,
) -> tuple[
    np.ndarray[tuple[int], np.dtype[np.float64]],
    np.ndarray[tuple[int], np.dtype[np.float64]],
]:
    return np.polynomial.hermite.hermgauss(deg=degree)


def chebyshev_polynomial_2_weight(
    energies: np.ndarray[tuple[int], np.dtype[np.floating]],
    /,
    *,
    support_radius: float,
) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    x = energies / support_radius

    in_support = np.abs(energies) < support_radius
    pdf = np.zeros_like(x, dtype=np.result_type(x, np.float64))
    pdf[in_support] = 2 / np.pi / support_radius * np.sqrt(1.0 - x[in_support] ** 2)

    return pdf


@numba.njit(boundscheck=False, cache=True, fastmath=True)
def chebyshev_polynomials_2(
    x: np.ndarray[tuple[int], np.dtype[np.floating]],
    /,
    *,
    degree: int,
) -> np.ndarray[tuple[int, int], np.dtype[np.floating]]:
    polynomials = np.empty((degree + 1, x.size), dtype=np.float64)

    polynomials[0, :] = 1.0
    if degree >= 1:
        polynomials[1, :] = 2.0 * x

    for n in range(2, degree + 1):
        polynomials[n, :] = 2.0 * x * polynomials[n - 1] - polynomials[n - 2]

    return polynomials


def legendre_polynomial_weight(
    energies: np.ndarray[tuple[int], np.dtype[np.floating]],
    /,
    *,
    support_radius: float,
) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    x = energies / support_radius

    in_support = np.abs(energies) <= support_radius
    pdf = np.zeros_like(x, dtype=np.result_type(x, np.float64))
    pdf[in_support] = 1 / (2 * support_radius)

    return pdf


@numba.njit(boundscheck=False, cache=True, fastmath=True)
def legendre_polynomials(
    x: np.ndarray[tuple[int], np.dtype[np.floating]],
    /,
    *,
    degree: int,
) -> np.ndarray[tuple[int, int], np.dtype[np.floating]]:
    polynomials = np.empty((degree + 1, x.size), dtype=np.float64)

    polynomials[0, :] = 1.0

    if degree >= 1:
        polynomials[1, :] = x

    for n in range(2, degree + 1):
        polynomials[n, :] = (
            (2 * n - 1) * x * polynomials[n - 1] - (n - 1) * polynomials[n - 2]
        ) / n

    norms = np.sqrt(1.0 / (2 * np.arange(degree + 1) + 1))

    polynomials /= norms[:, None]

    return polynomials


def q_hermite_polynomial_weight(
    energies: np.ndarray[tuple[int], np.dtype[np.floating]],
    /,
    *,
    support_radius: float,
    eta: float,
    partial_product_order: int = 100,
) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    x = energies / support_radius

    index_range = np.arange(partial_product_order)
    etak1 = eta ** (index_range + 1)

    in_support = np.abs(energies) < support_radius
    prefactor = np.zeros_like(x, dtype=np.result_type(x, np.float64))
    term1 = 1.0 - (4 * x[in_support][:, None] ** 2) * etak1 / (1.0 + etak1) ** 2
    term2 = (1.0 - eta ** (2 * index_range + 2)) / (1.0 - eta ** (2 * index_range + 1))

    log_terms = np.log(term1) + np.log(term2)[None, :]
    prefactor[in_support] = np.exp(
        cast(np.ndarray[tuple[int], np.dtype[np.floating]], np.sum(log_terms, axis=1))
    )

    weight = chebyshev_polynomial_2_weight(energies, support_radius=support_radius)
    return prefactor * weight


@numba.njit(boundscheck=False, cache=True, fastmath=True)
def q_hermite_polynomials(
    x: np.ndarray[tuple[int], np.dtype[np.floating]],
    /,
    *,
    eta: float,
    degree: int,
) -> np.ndarray[tuple[int, int], np.dtype[np.floating]]:
    polynomials = np.empty((degree + 1, x.size), dtype=np.float64)

    polynomials[0, :] = 1.0

    if degree >= 1:
        polynomials[1, :] = 2 / np.sqrt(1 - eta) * x

    for n in range(2, degree + 1):
        if abs(eta - 1.0) < 1e-12:
            eta_num = float(n)
        else:
            eta_num = (1.0 - eta ** (n - 1)) / (1.0 - eta)

        polynomials[n, :] = (
            2 / np.sqrt(1 - eta) * x * polynomials[n - 1] - eta_num * polynomials[n - 2]
        )

    norms = np.empty(degree + 1, dtype=np.float64)
    norms[0] = 1.0

    norm_squared = 1.0
    for k in range(1, degree + 1):
        if abs(eta - 1.0) < 1e-12:
            norm_squared *= float(k)
        else:
            norm_squared *= (1.0 - eta**k) / (1.0 - eta)

        norms[k] = np.sqrt(norm_squared)

    polynomials /= norms[:, None]

    return polynomials
