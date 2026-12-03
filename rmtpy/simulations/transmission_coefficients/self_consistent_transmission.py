from typing import Literal

import numpy as np

from ...compounds import CompoundEnsemble
from .transmission_closure import ReferenceTransform as ReferenceTransform
from .transmission_closure import _solve_from_energy_seed as _solve_from_energy_seed
from .transmission_prediction import DIAGNOSTIC_COLUMNS as DIAGNOSTIC_COLUMNS
from .transmission_prediction import MODEL_IDENTIFIER as MODEL_IDENTIFIER
from .transmission_prediction import TransmissionPrediction as TransmissionPrediction


def self_consistent_transmission(
    *,
    energies: np.ndarray[tuple[int], np.dtype[np.floating]],
    compound: CompoundEnsemble,
    channel_indices: tuple[int, ...] | None = None,
    reduce_sectors: bool = True,
    reference_model: Literal["ensemble", "semicircle-optical"] = "ensemble",
) -> TransmissionPrediction:
    from .transmission_coefficients_theory import predict_transmission

    return predict_transmission(
        energies=energies,
        compound=compound,
        channel_indices=channel_indices,
        reduce_sectors=reduce_sectors,
        reference_model=reference_model,
    )
