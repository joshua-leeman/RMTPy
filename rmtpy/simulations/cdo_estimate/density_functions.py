import numpy as np
from scipy.special import rel_entr, xlogy

from ...universal import cdo_depolarization_parameter

type RealSeries = np.ndarray[tuple[int], np.dtype[np.floating]]
type RealFeatures = np.ndarray[tuple[int, int], np.dtype[np.floating]]


def depolarizing_populations(
    dimension: int, initial_index: int, dyson_index: int, form_factor: RealSeries
) -> RealFeatures:
    valid = np.isfinite(form_factor)
    if dyson_index == 4:
        valid &= (form_factor >= 0) & (form_factor <= 1)
    alpha = cdo_depolarization_parameter(
        dimension=dimension,
        dyson_index=dyson_index,
        cdo_form_factor=np.where(valid, form_factor, 1),
    )
    q = np.broadcast_to(alpha / dimension, (dimension, len(form_factor))).copy()
    q[initial_index] += 1 - alpha
    valid &= (q >= -64 * np.finfo(float).eps).all(axis=0)
    np.maximum(q, 0, out=q)
    q[:, ~valid] = np.nan
    return q


def state_observables(p: RealFeatures) -> tuple[RealSeries, RealSeries]:
    return np.einsum("ij,ij->j", p, p), -np.sum(xlogy(p, p), axis=0)


def loss_values(p: RealFeatures, q: RealFeatures) -> tuple[RealFeatures, RealFeatures]:
    with np.errstate(divide="ignore", invalid="ignore"):
        absolute = np.stack(
            (
                1 + np.einsum("ij,ij->j", q, q) - 2 * np.einsum("ij,ij->j", p, q),
                -np.sum(xlogy(p, q), axis=0),
            )
        )
        excess = np.stack((np.sum((p - q) ** 2, axis=0), np.sum(rel_entr(p, q), axis=0)))

    for values in (absolute, excess):
        values[(values < 0) & (values > -128 * np.finfo(float).eps)] = 0
    return absolute, excess


def regular_loss_standard_errors(
    dimension: int, dyson_index: int, form_factor: RealSeries, survival_error: RealSeries
) -> RealFeatures:
    alpha = cdo_depolarization_parameter(
        dimension=dimension,
        dyson_index=dyson_index,
        cdo_form_factor=np.where(np.isfinite(form_factor), form_factor, 1),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        derivatives = np.stack(
            (
                -2 * (1 - alpha),
                np.log(alpha / dimension) - np.log1p(-alpha * (1 - 1 / dimension)),
            )
        )
        errors = np.zeros_like(derivatives)
        np.multiply(
            np.abs(derivatives), survival_error, out=errors, where=survival_error != 0
        )
    return errors
