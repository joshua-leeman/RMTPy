from typing import override

import attrs
import numpy as np

from ...histograms import Histogram2D

COMPLEX_ENERGY_NUM_BINS: int = 400
COMPLEX_ENERGY_REAL_SUPPORT_UNITS_SPECTRAL_RADIUS: tuple[float, float] = (-1.2, 1.2)
COMPLEX_ENERGY_WIDTH_LOG10_SUPPORT: tuple[float, float] = (-8.0, 8.0)
COMPLEX_ENERGY_WIDTH_LOG_BASE: float = 10.0


def _width_normalization(histogram: ComplexEnergyHistogram) -> str:
    return "local_mean_spacing"


def _validate_width_normalization(
    histogram: ComplexEnergyHistogram, _: object, value: str
) -> None:
    if histogram.unfolding != "raw" or value != _width_normalization(histogram):
        raise ValueError(
            "Complex-energy histogram width normalization is incompatible; "
            "rerun the simulation with the current normalization."
        )


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class ComplexEnergyHistogram(Histogram2D):
    width_normalization: str = attrs.field(
        init=False,
        default=attrs.Factory(_width_normalization, takes_self=True),
        validator=_validate_width_normalization,
    )

    @classmethod
    def create_raw(cls, *, center: float = 0.0) -> ComplexEnergyHistogram:
        return cls(
            file_name="complex_energy_histogram",
            x_support=tuple(
                center + value
                for value in COMPLEX_ENERGY_REAL_SUPPORT_UNITS_SPECTRAL_RADIUS
            ),
            x_num_bins=COMPLEX_ENERGY_NUM_BINS,
            y_log_base=COMPLEX_ENERGY_WIDTH_LOG_BASE,
            y_support=COMPLEX_ENERGY_WIDTH_LOG10_SUPPORT,
            y_num_bins=COMPLEX_ENERGY_NUM_BINS,
        )

    @override
    def _compute_histogram(self) -> np.ndarray[tuple[int, int], np.dtype[np.floating]]:
        total = np.sum(self.counts)

        if total:
            return self.counts / total

        return np.zeros_like(self.counts, dtype=np.float64)
