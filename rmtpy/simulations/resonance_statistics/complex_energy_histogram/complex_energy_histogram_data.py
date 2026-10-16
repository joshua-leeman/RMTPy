from typing import override

import attrs
import numpy as np

from ...histograms import Histogram2D

COMPLEX_ENERGY_NUM_BINS: int = 400
COMPLEX_ENERGY_REAL_SUPPORT_UNITS_SPECTRAL_RADIUS: tuple[float, float] = (-1.2, 1.2)
COMPLEX_ENERGY_WIDTH_LOG10_SUPPORT: tuple[float, float] = (-8.0, 8.0)
COMPLEX_ENERGY_WIDTH_LOG_BASE: float = 10.0


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class ComplexEnergyHistogram(Histogram2D):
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

    @classmethod
    def create_unfolded(
        cls,
        *,
        file_name: str,
        unfolding: str,
        polynomial_degree: int | None = None,
        center: float = 0.0,
    ) -> ComplexEnergyHistogram:
        return cls(
            file_name=file_name,
            x_support=tuple(
                center + value
                for value in COMPLEX_ENERGY_REAL_SUPPORT_UNITS_SPECTRAL_RADIUS
            ),
            x_num_bins=COMPLEX_ENERGY_NUM_BINS,
            y_log_base=COMPLEX_ENERGY_WIDTH_LOG_BASE,
            y_support=COMPLEX_ENERGY_WIDTH_LOG10_SUPPORT,
            y_num_bins=COMPLEX_ENERGY_NUM_BINS,
            unfolding=unfolding,
            polynomial_degree=polynomial_degree,
        )

    @override
    def _compute_histogram(self) -> np.ndarray[tuple[int, int], np.dtype[np.floating]]:
        total = np.sum(self.counts)

        if total:
            return self.counts / total

        return np.zeros_like(self.counts, dtype=np.float64)
