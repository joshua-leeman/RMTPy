from typing import TYPE_CHECKING, Literal

import numpy as np

from .density_functions import depolarizing_populations, loss_values, state_observables

if TYPE_CHECKING:
    from .cdo_estimate.cdo_estimate_data import CDOEstimateData, RealFeatures, RealSeries

type LossMode = Literal["absolute", "scaled_excess", "ratio"]
LOSS_MODES: tuple[LossMode, ...] = ("absolute", "scaled_excess", "ratio")


def estimate_populations(
    data: CDOEstimateData,
    column: int,
    block: slice,
    form_factor: RealSeries | None = None,
) -> RealFeatures:
    beta = data.reference_dyson_indices[column]
    form_factor_values = (
        data.form_factors[block, column] if form_factor is None else form_factor
    )
    return depolarizing_populations(
        data.dimension, data.initial_state_index, beta, form_factor_values
    )


def all_losses(data: CDOEstimateData, p: RealFeatures, block: slice) -> np.ndarray:
    purity, entropy = state_observables(p)
    baseline = np.stack((1 - purity, entropy))
    result = np.full((3, 2, 4, p.shape[1]), np.nan)
    result[0, :, 0] = baseline
    result[1, :, 0] = 0
    result[2, :, 0] = np.where(baseline != 0, 1.0, np.nan)
    for column in range(1, 4):
        absolute, excess = loss_values(p, estimate_populations(data, column, block))
        result[0, :, column] = absolute
        result[1, :, column] = excess
        with np.errstate(divide="ignore", invalid="ignore"):
            result[2, :, column] = np.where(baseline != 0, absolute / baseline, np.nan)
    return result


def plotted_loss(
    data: CDOEstimateData, quantity: str, mode: LossMode, column: int
) -> tuple[RealSeries, RealSeries | None]:
    index = 0 if quantity == "hilbert_schmidt_divergence" else 1
    mode_index = LOSS_MODES.index(mode)
    values = np.empty(data.num_times)
    for start in range(0, data.num_times, data.time_chunk_size):
        block = slice(start, min(start + data.time_chunk_size, data.num_times))
        values[block] = all_losses(data, data.populations[:, block], block)[
            mode_index, index, column
        ]
    scale = (
        1 / (1 - 1 / data.dimension if index == 0 else np.log(data.dimension))
        if mode == "absolute"
        else data.dimension ** (2 if index == 0 else 1)
        if mode == "scaled_excess"
        else 1
    )
    errors = (
        None
        if column == 0
        else scale * data.divergence_standard_errors[mode_index, index, column - 1]
    )
    return scale * values, errors
