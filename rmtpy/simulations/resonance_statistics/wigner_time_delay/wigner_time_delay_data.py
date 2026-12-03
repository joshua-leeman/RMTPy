from typing import ClassVar, cast, override

import attrs
import numpy as np

from ....ensembles import ManyBodyEnsemble
from ....grids import to_increasing_energy_grid
from ...base_data import Data
from ...measurement_grids import NUM_ENERGY_POINTS
from ..pole_widths import nonnegative_widths

type FloatVector = np.ndarray[tuple[int], np.dtype[np.floating]]

DELAY_CHUNK_ELEMENTS: int = 262144
DELAY_ESTIMATOR: str = "pointwise_wigner_delay_v1"
DELAY_NORMALIZATION: str = "Tr(Q)/Lambda; hbar=1; positive-width poles; no broadening"


def pointwise_wigner_time_delay(
    energies: FloatVector,
    centers: FloatVector,
    widths: FloatVector,
    *,
    num_open_channels: int,
) -> FloatVector:
    energies = np.asarray(energies, dtype=float)
    centers = np.asarray(centers, dtype=float)
    if (
        energies.ndim != 1
        or not energies.size
        or not np.all(np.isfinite(energies))
        or centers.ndim != 1
        or not np.all(np.isfinite(centers))
        or isinstance(num_open_channels, (bool, np.bool_))
        or not isinstance(num_open_channels, (int, np.integer))
        or num_open_channels < 1
    ):
        raise ValueError(
            "Delay energies and centers must be finite vectors; Lambda a positive integer."
        )
    widths = nonnegative_widths(widths, scale=float(np.max(np.abs(centers), initial=0)))
    if centers.shape != widths.shape:
        raise ValueError("Pole centers and widths must have the same shape.")
    positive = widths > 0
    centers, widths = centers[positive], widths[positive]
    result = np.zeros(len(energies))
    energy_chunk = max(1, min(len(energies), DELAY_CHUNK_ELEMENTS))
    pole_chunk = max(1, DELAY_CHUNK_ELEMENTS // energy_chunk)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        for energy_start in range(0, len(energies), energy_chunk):
            rows = slice(energy_start, energy_start + energy_chunk)
            for start in range(0, len(centers), pole_chunk):
                block = slice(start, start + pole_chunk)
                offsets = (
                    energies[rows, None].astype(np.longdouble) - centers[None, block]
                )
                gamma = widths[None, block].astype(np.longdouble)
                scale = np.maximum(np.abs(offsets), gamma)
                denominator = (offsets / scale) ** 2 + (gamma / scale) ** 2 / 4
                terms = (gamma / scale) / denominator / num_open_channels / scale
                result[rows] += np.asarray(np.sum(terms, axis=1), dtype=float)
    if not np.all(np.isfinite(result)):
        raise ValueError("Wigner delay exceeds floating-point range.")
    return result


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class WignerTimeDelayData(Data):
    _statistics: ClassVar[tuple[str, ...]] = ("mean_delay", "standard_error")
    num_open_channels: int = attrs.field(converter=int, validator=attrs.validators.gt(0))
    energies: FloatVector = attrs.field(converter=to_increasing_energy_grid, repr=False)
    reference_energies: FloatVector = attrs.field(
        converter=to_increasing_energy_grid, repr=False
    )
    reference_mean_delay: FloatVector = attrs.field(converter=np.copy, repr=False)
    estimator: str = attrs.field(
        default=DELAY_ESTIMATOR, validator=attrs.validators.in_((DELAY_ESTIMATOR,))
    )
    normalization: str = attrs.field(
        default=DELAY_NORMALIZATION,
        validator=attrs.validators.in_((DELAY_NORMALIZATION,)),
    )
    delay_mean: FloatVector = attrs.field(
        default=attrs.Factory(lambda self: np.zeros(len(self.energies)), takes_self=True),
        converter=np.copy,
        repr=False,
    )
    delay_m2: FloatVector = attrs.field(
        default=attrs.Factory(lambda self: np.zeros(len(self.energies)), takes_self=True),
        converter=np.copy,
        repr=False,
    )
    mean_delay: FloatVector = attrs.field(init=False, repr=False)
    standard_error: FloatVector = attrs.field(init=False, repr=False)

    def __attrs_post_init__(self) -> None:
        if self.unfolding != "raw":
            raise ValueError("Physical Wigner delay supports only raw energies.")
        for name, shape in (
            ("delay_mean", self.energies.shape),
            ("delay_m2", self.energies.shape),
            ("reference_mean_delay", self.reference_energies.shape),
        ):
            values = getattr(self, name)
            if (
                values.shape != shape
                or not np.all(np.isfinite(values))
                or np.any(values < 0)
            ):
                raise ValueError(f"Invalid delay array {name}.")
        for name in self._statistics:
            object.__setattr__(self, name, np.full(len(self.energies), np.nan))

    @classmethod
    def create_raw(
        cls, *, ensemble: ManyBodyEnsemble, num_open_channels: int
    ) -> WignerTimeDelayData:
        support = ensemble.spectral_density.plot_range
        reference_energies = np.linspace(*support, 1001)
        return cls(
            file_name="wigner_time_delay",
            num_open_channels=num_open_channels,
            energies=np.linspace(*support, NUM_ENERGY_POINTS),
            reference_energies=reference_energies,
            reference_mean_delay=2
            * np.pi
            * ensemble.dimension
            * ensemble.spectral_density.weight_pdf(reference_energies)
            / num_open_channels,
        )

    def add_resonance_contribution(
        self, centers: FloatVector, widths: FloatVector
    ) -> None:
        values = pointwise_wigner_time_delay(
            self.energies, centers, widths, num_open_channels=self.num_open_channels
        )
        count = self.realizs + 1
        difference = values - self.delay_mean
        self.delay_mean[:] += difference / count
        self.delay_m2[:] += difference * (values - self.delay_mean)
        object.__setattr__(self, "realizs", count)
        self._invalidate_statistics()

    @override
    def compute_statistics(self) -> None:
        if self.realizs:
            self.mean_delay[:] = self.delay_mean
        if self.realizs > 1:
            self.standard_error[:] = np.sqrt(
                np.maximum(self.delay_m2, 0) / (self.realizs * (self.realizs - 1))
            )
        super().compute_statistics()

    @override
    def reset_statistics(self) -> None:
        super().reset_statistics()
        self.mean_delay.fill(np.nan)
        self.standard_error.fill(np.nan)

    @override
    def validate_contribution(self, contribution: Data, /) -> None:
        super().validate_contribution(contribution)
        contribution = cast(WignerTimeDelayData, contribution)
        if (
            self.num_open_channels != contribution.num_open_channels
            or self.estimator != contribution.estimator
            or self.normalization != contribution.normalization
            or any(
                not np.array_equal(getattr(self, name), getattr(contribution, name))
                for name in ("energies", "reference_energies", "reference_mean_delay")
            )
        ):
            raise ValueError(
                "Wigner delay grids, reference, or normalization are incompatible."
            )

    @override
    def add_data_contribution(self, contribution: Data, /) -> None:
        self.validate_contribution(contribution)
        contribution = cast(WignerTimeDelayData, contribution)
        n, m = self.realizs, contribution.realizs
        if m:
            difference = contribution.delay_mean - self.delay_mean
            self.delay_mean[:] += difference * m / (n + m)
            self.delay_m2[:] += contribution.delay_m2 + difference**2 * n * m / (n + m)
        super().add_data_contribution(contribution)
