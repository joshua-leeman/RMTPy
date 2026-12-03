from functools import lru_cache

import numpy as np
from scipy.special import dawsn, gammainc, gammaincc, gammaln, hyperu, roots_legendre
from scipy.stats import gamma as gamma_distribution

from ...compounds import CompoundEnsemble, SYKCompoundEnsemble
from ...ensembles import PoissonEnsemble


def width_reference_parameters(compound: CompoundEnsemble) -> tuple[int, int, str | None]:
    ensemble = compound.ensemble
    beta = (
        ensemble.eigvec_ensemble.dyson_index
        if isinstance(ensemble, PoissonEnsemble)
        else ensemble.dyson_index
    )
    strengths = compound.couplings
    channels = int(np.count_nonzero(strengths))
    if beta not in (1, 2, 4):
        return beta, channels, "width references unavailable for this symmetry"
    if channels == 0:
        return beta, channels, "width references unavailable: no transmitting channels"
    if beta == 4 or (isinstance(compound, SYKCompoundEnsemble) and beta == 1):
        if not compound.opening_preserves_antiunitary():
            condition = "Kramers-paired" if beta == 4 else "time-reversal invariant"
            return (
                beta,
                channels,
                f"width references unavailable: opening is not {condition}",
            )
        return beta, channels, None
    return beta, channels, None


def porter_thomas_width_pdf(y: np.ndarray, *, beta: int, channels: int) -> np.ndarray:
    _validate_parameters(beta, channels)
    pairs = channels / 2 if beta == 4 else channels
    shape = beta * pairs / 2
    return gamma_distribution.pdf(y, a=shape, scale=1 / shape)


def _validate_parameters(beta: int, channels: int) -> None:
    if beta not in (1, 2, 4) or channels < 1 or (beta == 4 and channels % 2):
        raise ValueError(
            "Width references require beta=1,2,4 and compatible open channels."
        )


def _gue(u: np.ndarray, channels: int) -> np.ndarray:
    result = np.empty_like(u)
    small = u < (channels + 1) / 4
    x = u[small]
    term, series = np.ones_like(x), np.ones_like(x)
    for k in range(1, 256):
        term *= 2 * x / (channels + 1 + k)
        series += term
        if np.all(term <= np.finfo(float).eps * series):
            break
    result[small] = np.exp(
        channels * np.log(2)
        + (channels - 1) * np.log(x)
        - gammaln(channels)
        - np.log(channels + 1)
        - 2 * x
        + np.log(series)
    )
    x = u[~small]
    result[~small] = channels * gammainc(channels + 1, 2 * x) / (2 * x**2)
    return result


def _goe(u: np.ndarray, channels: int) -> np.ndarray:
    a = channels / 2
    small = u < (channels + 1) / 4
    log_b = np.empty_like(u)
    factor = np.empty_like(u)
    x = u[small]
    term, series, derivative = np.ones_like(x), np.ones_like(x), np.zeros_like(x)
    for k in range(1, 256):
        term *= 2 * x / (channels + 1 + k)
        series += term
        derivative += k * term
        if np.all(term <= np.finfo(float).eps * series):
            break
    log_b[small] = (
        channels * np.log(2)
        + (channels - 1) * np.log(x)
        - gammaln(channels)
        - np.log(channels + 1)
        - 2 * x
        + np.log(series)
    )
    factor[small] = -1 + a / x + derivative / (x * series)
    x = u[~small]
    p = gammainc(channels + 1, 2 * x)
    log_b[~small] = np.log(channels / 2) + np.log(p) - 2 * np.log(x)
    boundary = np.exp(channels * np.log(2 * x) - 2 * x - gammaln(channels + 1))
    factor[~small] = 1 - (a + 1) / x + 2 * boundary / p
    log_h = np.empty_like(u)
    use_upper = u < max(50, 2 * a)
    x = u[use_upper]
    log_h[use_upper] = (
        -np.log(2) + x + gammaln(a) + np.log(gammaincc(a, x)) + (1 - a) * np.log(x)
    )
    x = u[~use_upper]
    log_h[~use_upper] = np.log(0.5 * x * hyperu(1, a + 1, x))
    return np.exp(log_b) / 2 + np.exp(log_h + log_b) * factor


@lru_cache(maxsize=5)
def _quadrature(order: int) -> tuple[np.ndarray, np.ndarray]:
    return roots_legendre(order)


def _gse_integral(u: np.ndarray, channels: int, order: int) -> np.ndarray:
    nodes, weights = _quadrature(order)
    result = np.empty_like(u)
    small = u < 0.25
    x = u[small]
    r = (nodes[None, :] + 1) / 2
    root = np.sqrt(x)[:, None]
    bracket = (channels - 0.5 - x[:, None] * (1 + r * r)) * dawsn(
        root * (1 - r)
    ) / root + (1 - r) / 2
    integral = (
        np.sum(
            weights[None, :] * r**channels * np.exp(-2 * x[:, None] * r) * bracket, axis=1
        )
        / 2
    )
    coefficient = np.exp(
        channels * np.log(2) + (channels - 1) * np.log(x) - gammaln(channels)
    )
    result[small] = _gue(x, channels) - coefficient * integral
    u = u[~small]
    upper = np.minimum(2 * u, channels + 1 + 16 * np.sqrt(channels + 1) + 64)
    z = upper[:, None] * (nodes[None, :] + 1) / 2
    root = np.sqrt(u)[:, None]
    argument = root - z / (2 * root)
    bracket = (channels - 0.5 - u[:, None] - z * z / (4 * u[:, None])) * dawsn(
        argument
    ) + argument / 2
    weight = np.exp(channels * np.log(z) - z - gammaln(channels + 1))
    integral = np.sum(weights[None, :] * weight * bracket, axis=1) * upper / 2
    result[~small] = _gue(u, channels) - channels * integral / (2 * u**2.5)
    return result


def _gse(u: np.ndarray, channels: int) -> np.ndarray:
    result = np.empty_like(u)
    for start in range(0, len(u), 128):
        block = slice(start, start + 128)
        values = u[block]
        previous = _gse_integral(values, channels, 64)
        for order in (128, 256, 512, 1024):
            current = _gse_integral(values, channels, order)
            if np.all(np.abs(current - previous) <= 1e-10 * np.abs(current) + 1e-14):
                break
            previous = current
        else:
            raise RuntimeError("Symplectic width reference quadrature did not converge.")
        if np.any(current < -1e-12 * np.maximum(_gue(values, channels), 1e-30)):
            raise ValueError("Symplectic width reference lost numerical accuracy.")
        result[block] = np.maximum(current, 0)
    return result


def perfect_coupling_width_pdf(y: np.ndarray, *, beta: int, channels: int) -> np.ndarray:
    _validate_parameters(beta, channels)
    y = np.asarray(y, dtype=float)
    result = np.zeros_like(y)
    positive = np.isfinite(y) & (y > 0)
    u = channels * y[positive] / 2
    density = {1: _goe, 2: _gue, 4: _gse}[beta](u, channels)
    result[positive] = channels * density / 2
    zero = y == 0
    if beta == 1 and channels == 1:
        result[zero] = np.inf
    elif beta == 1 and channels == 2:
        result[zero] = 2 / 3
    elif beta == 2 and channels == 1:
        result[zero] = 0.5
    result[np.isnan(y)] = np.nan
    return result
