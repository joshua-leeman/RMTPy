from typing import ClassVar, cast, override

import attrs
import numpy as np

from ....grids import to_increasing_energy_grid
from ....scattering import ComplexSeries, RealSeries
from ....validators import is_finite_number, validate_array
from ...base_data import Data
from ...statistics import (
    TRANSMISSION_ESTIMATOR,
    merge_realization_cross_products,
    transmission_estimates,
    update_realization_cross_products,
)
from ..transmission_coefficients_statistics import transmission_standard_error
from ..transmission_prediction import (
    DIAGNOSTIC_COLUMNS,
    MODEL_IDENTIFIER,
    THEORY_BACKENDS,
)

type RealMatrix = np.ndarray[tuple[int, int], np.dtype[np.floating]]


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class TransmissionCoefficientsData(Data):
    theory_computed: bool = attrs.field(
        default=False, init=False, validator=attrs.validators.instance_of(bool)
    )

    _statistics: ClassVar[tuple[str, ...]] = (
        "average_scattering_diagonal",
        "transmission_coefficients",
        "transmission_coefficients_plugin",
        "transmission_coefficients_standard_error",
        "theory_transmission_coefficients",
        "theory_mean_scattering_amplitude",
        "theory_diagnostics",
    )

    coupling_multiplier: float = attrs.field(
        default=1.0,
        converter=float,
        validator=(is_finite_number, attrs.validators.gt(0.0)),
    )
    statistics_method_identifier: str = attrs.field(
        default=TRANSMISSION_ESTIMATOR,
        validator=attrs.validators.in_((TRANSMISSION_ESTIMATOR,)),
    )

    energies: RealSeries = attrs.field(converter=to_increasing_energy_grid, repr=False)
    channel_index: int = attrs.field(converter=int, validator=attrs.validators.ge(0))
    theory_energies: RealSeries = attrs.field(
        default=attrs.Factory(lambda self: self.energies, takes_self=True),
        converter=to_increasing_energy_grid,
        repr=False,
    )

    scattering_diagonal_sum: ComplexSeries = attrs.field(
        default=attrs.Factory(
            lambda self: np.zeros(len(self.energies), dtype=np.complex128),
            takes_self=True,
        ),
        converter=np.copy,
        repr=False,
    )
    realiz_feature_mean: RealMatrix = attrs.field(
        default=attrs.Factory(
            lambda self: np.zeros((len(self.energies), 2)), takes_self=True
        ),
        converter=np.copy,
        repr=False,
    )
    realiz_cross_products: RealMatrix = attrs.field(
        default=attrs.Factory(
            lambda self: np.zeros((len(self.energies), 3)),
            takes_self=True,
        ),
        converter=np.copy,
        repr=False,
    )

    average_scattering_diagonal: ComplexSeries = attrs.field(init=False, repr=False)
    transmission_coefficients: RealSeries = attrs.field(init=False, repr=False)
    transmission_coefficients_plugin: RealSeries = attrs.field(init=False, repr=False)
    transmission_coefficients_standard_error: RealSeries = attrs.field(
        init=False,
        repr=False,
    )

    theory_transmission_coefficients: RealSeries = attrs.field(init=False, repr=False)
    theory_model_identifier: str = attrs.field(
        default=MODEL_IDENTIFIER, validator=attrs.validators.in_((MODEL_IDENTIFIER,))
    )
    theory_backend: str = attrs.field(
        init=False,
        default="pending",
        validator=attrs.validators.in_(THEORY_BACKENDS),
    )
    theory_mean_scattering_amplitude: ComplexSeries = attrs.field(init=False, repr=False)
    theory_diagnostics: RealMatrix = attrs.field(init=False, repr=False)

    def __attrs_post_init__(self) -> None:
        if self.unfolding != "raw" or self.polynomial_degree is not None:
            raise ValueError(
                "Scattering measurements require raw data without a polynomial degree."
            )
        if (
            self.theory_energies[0] > self.energies[0]
            or self.theory_energies[-1] < self.energies[-1]
        ):
            raise ValueError("The theory grid must cover the Monte Carlo energy range.")

        object.__setattr__(
            self,
            "average_scattering_diagonal",
            np.full(len(self.energies), np.nan, dtype=np.complex128),
        )
        object.__setattr__(
            self,
            "transmission_coefficients",
            np.full(len(self.energies), np.nan, dtype=np.float64),
        )
        object.__setattr__(
            self, "transmission_coefficients_plugin", np.zeros(len(self.energies))
        )

        object.__setattr__(
            self,
            "transmission_coefficients_standard_error",
            np.full(len(self.energies), np.nan, dtype=np.float64),
        )
        object.__setattr__(
            self,
            "theory_transmission_coefficients",
            np.full(len(self.theory_energies), np.nan, dtype=np.float64),
        )
        object.__setattr__(
            self,
            "theory_mean_scattering_amplitude",
            np.full(len(self.theory_energies), np.nan, dtype=np.complex128),
        )
        object.__setattr__(
            self,
            "theory_diagnostics",
            np.full((len(self.theory_energies), len(DIAGNOSTIC_COLUMNS)), np.nan),
        )

        self._validate_accumulators()

    @classmethod
    def create(
        cls,
        *,
        energies: RealSeries,
        channel_index: int,
        theory_energies: RealSeries | None = None,
    ) -> TransmissionCoefficientsData:
        return cls(
            file_name=f"transmission_coefficients_channel_{channel_index}",
            energies=energies,
            channel_index=channel_index,
            theory_energies=energies if theory_energies is None else theory_energies,
            theory_model_identifier=MODEL_IDENTIFIER,
        )

    @override
    def compute_statistics(self) -> None:
        if self.realizs:
            self.average_scattering_diagonal[:] = (
                self.realiz_feature_mean[:, 0] + 1j * self.realiz_feature_mean[:, 1]
            )
        else:
            self.average_scattering_diagonal.fill(0.0)
        self.transmission_coefficients[:], self.transmission_coefficients_plugin[:] = (
            transmission_estimates(
                self.average_scattering_diagonal,
                self.realiz_cross_products[:, 0] + self.realiz_cross_products[:, 2],
                self.realizs,
            )
        )

        self.transmission_coefficients_standard_error[:] = transmission_standard_error(
            self.average_scattering_diagonal,
            self.realiz_cross_products,
            self.realizs,
        )
        super().compute_statistics()

    @override
    def reset_statistics(self) -> None:
        self.average_scattering_diagonal.fill(np.nan)
        self.transmission_coefficients.fill(np.nan)
        self.transmission_coefficients_plugin.fill(0)
        self.transmission_coefficients_standard_error.fill(np.nan)
        self.theory_transmission_coefficients.fill(np.nan)
        self.theory_mean_scattering_amplitude.fill(np.nan)
        self.theory_diagnostics.fill(np.nan)
        object.__setattr__(self, "theory_backend", "pending")

        super().reset_statistics()

    def add_scattering_diagonal(
        self,
        scattering_diagonal: ComplexSeries,
        /,
    ) -> None:
        if scattering_diagonal.shape != self.energies.shape or not np.all(
            np.isfinite(scattering_diagonal),
        ):
            raise ValueError(
                f"Scattering diagonal must be a finite array of shape {self.energies.shape}.",
            )

        update_realization_cross_products(
            np.column_stack((scattering_diagonal.real, scattering_diagonal.imag)),
            self.realiz_feature_mean,
            self.realiz_cross_products,
            self.realizs,
        )
        self.scattering_diagonal_sum[:] += scattering_diagonal
        object.__setattr__(self, "realizs", self.realizs + 1)
        self._invalidate_statistics()

    @override
    def add_data_contribution(self, contribution: Data, /) -> None:
        self.validate_contribution(contribution)
        contribution = cast(TransmissionCoefficientsData, contribution)
        merge_realization_cross_products(
            self.realiz_feature_mean,
            self.realiz_cross_products,
            self.realizs,
            contribution.realiz_feature_mean,
            contribution.realiz_cross_products,
            contribution.realizs,
        )
        self.scattering_diagonal_sum[:] += contribution.scattering_diagonal_sum
        super().add_data_contribution(contribution)

    @override
    def validate_contribution(
        self,
        contribution: Data,
        /,
    ) -> None:
        super().validate_contribution(contribution)
        contribution = cast(TransmissionCoefficientsData, contribution)
        if contribution.coupling_multiplier != self.coupling_multiplier:
            raise ValueError("Data contributions have different coupling multipliers.")
        attrs.validate(contribution)
        contribution._validate_accumulators()
        if (
            contribution.channel_index != self.channel_index
            or contribution.statistics_method_identifier
            != self.statistics_method_identifier
            or contribution.theory_model_identifier != self.theory_model_identifier
            or not np.array_equal(contribution.energies, self.energies)
            or not np.array_equal(contribution.theory_energies, self.theory_energies)
        ):
            raise ValueError(
                "Transmission contribution has incompatible energy grids or channel index.",
            )

    def _validate_accumulators(self) -> None:
        validate_array(
            self.scattering_diagonal_sum,
            shape=self.energies.shape,
            dtype=np.complexfloating,
        )
        validate_array(
            self.realiz_feature_mean,
            shape=(len(self.energies), 2),
            dtype=np.floating,
        )
        validate_array(
            self.realiz_cross_products,
            shape=(len(self.energies), 3),
            dtype=np.floating,
        )
        if np.any(self.realiz_cross_products[:, (0, 2)] < 0):
            raise ValueError("Scattering centered variances must be nonnegative.")
