from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, cast, override

import attrs
import numpy as np

from ..compounds import CompoundEnsemble
from ..grids import to_increasing_energy_grid
from .base_data import Data

if TYPE_CHECKING:
    from .transmission_coefficients.transmission_prediction import (
        TransmissionPrediction,
    )

NUM_RAW_THEORY_POINTS: int = 401


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class RawTransmissionTheory(Data):
    _statistics: ClassVar[tuple[str, ...]] = (
        "theory_transmission_coefficients",
        "theory_mean_scattering_amplitudes",
        "theory_weisskopf_estimate",
        "theory_diagnostics",
    )
    theory_energies: np.ndarray = attrs.field(converter=to_increasing_energy_grid)
    num_open_channels: int = attrs.field(validator=attrs.validators.gt(0))
    theory_model_identifier: str = attrs.field(default="ensemble-transmission-v4")
    theory_backend: str = attrs.field(default="pending", init=False)
    theory_computed: bool = attrs.field(
        default=False, init=False, validator=attrs.validators.instance_of(bool)
    )
    theory_transmission_coefficients: np.ndarray = attrs.field(init=False)
    theory_mean_scattering_amplitudes: np.ndarray = attrs.field(init=False)
    theory_weisskopf_estimate: np.ndarray = attrs.field(init=False)
    theory_diagnostics: np.ndarray = attrs.field(init=False)

    def __attrs_post_init__(self) -> None:
        from .transmission_coefficients.transmission_prediction import (
            DIAGNOSTIC_COLUMNS,
            MODEL_IDENTIFIER,
        )

        if self.unfolding != "raw" or self.theory_model_identifier != MODEL_IDENTIFIER:
            raise ValueError("Raw transmission theory has incompatible settings.")
        count = len(self.theory_energies)
        for name, shape, dtype in (
            ("theory_transmission_coefficients", (self.num_open_channels, count), float),
            (
                "theory_mean_scattering_amplitudes",
                (self.num_open_channels, count),
                complex,
            ),
            ("theory_weisskopf_estimate", (count,), float),
            ("theory_diagnostics", (count, len(DIAGNOSTIC_COLUMNS)), float),
        ):
            object.__setattr__(self, name, np.full(shape, np.nan, dtype=dtype))

    @classmethod
    def create(cls, compound: CompoundEnsemble) -> RawTransmissionTheory:
        return cls(
            theory_energies=np.linspace(
                *compound.ensemble.spectral_density.plot_range, NUM_RAW_THEORY_POINTS
            ),
            num_open_channels=compound.num_open_channels,
        )

    @property
    @override
    def to_path(self) -> Path:
        return Path("complex_energy_histogram/raw_transmission_theory.npz")

    def set_prediction(self, prediction: TransmissionPrediction) -> None:
        if (
            prediction.model_identifier != self.theory_model_identifier
            or prediction.transmission_coefficients.shape
            != self.theory_transmission_coefficients.shape
            or prediction.mean_scattering_amplitudes.shape
            != self.theory_mean_scattering_amplitudes.shape
            or prediction.diagnostics.shape != self.theory_diagnostics.shape
        ):
            raise ValueError("Raw transmission prediction has incompatible settings.")
        self.theory_transmission_coefficients[:] = prediction.transmission_coefficients
        self.theory_mean_scattering_amplitudes[:] = prediction.mean_scattering_amplitudes
        self.theory_diagnostics[:] = prediction.diagnostics
        self.theory_weisskopf_estimate[:] = np.sum(
            prediction.transmission_coefficients, axis=0
        ) / (2 * np.pi)
        object.__setattr__(self, "theory_backend", prediction.backend)
        object.__setattr__(self, "theory_computed", True)

    def prediction(self, *, energies: np.ndarray | None = None) -> TransmissionPrediction:
        from .transmission_coefficients.transmission_prediction import (
            TransmissionPrediction,
        )

        if not self.theory_computed:
            raise ValueError("Raw transmission theory has not been computed.")
        indices = np.arange(len(self.theory_energies))
        if energies is not None:
            indices = np.searchsorted(self.theory_energies, energies)
            if np.any(indices >= len(self.theory_energies)) or not np.array_equal(
                self.theory_energies[indices], energies
            ):
                raise ValueError("Requested theory energies have not been evaluated.")
        return TransmissionPrediction(
            transmission_coefficients=self.theory_transmission_coefficients[
                :, indices
            ].copy(),
            mean_scattering_amplitudes=self.theory_mean_scattering_amplitudes[
                :, indices
            ].copy(),
            diagnostics=self.theory_diagnostics[indices].copy(),
            backend=self.theory_backend,
            model_identifier=self.theory_model_identifier,
        )

    @override
    def validate_contribution(self, contribution: Data, /) -> None:
        super().validate_contribution(contribution)
        contribution = cast(RawTransmissionTheory, contribution)
        if (
            contribution.num_open_channels != self.num_open_channels
            or contribution.theory_model_identifier != self.theory_model_identifier
            or not np.array_equal(contribution.theory_energies, self.theory_energies)
        ):
            raise ValueError("Raw transmission theory has incompatible settings.")
