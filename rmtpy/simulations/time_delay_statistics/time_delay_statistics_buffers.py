from collections.abc import Iterator
from typing import TYPE_CHECKING

import attrs
import numpy as np

from ...polynomials import FloatFunction
from ..base_data import Data
from ..unfolding import unfold_time_delays
from .time_delay_histogram import TimeDelayHistogram

if TYPE_CHECKING:
    from . import time_delay_statistics_simulation


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class TimeDelayStatisticsBuffers:
    polynomial_degree: int | None = attrs.field(
        default=None,
        validator=attrs.validators.optional(
            (attrs.validators.instance_of(int), attrs.validators.ge(1)),
        ),
    )
    time_delays: tuple[TimeDelayHistogram, ...] = attrs.field(
        validator=attrs.validators.deep_iterable(
            member_validator=attrs.validators.instance_of(TimeDelayHistogram),
            iterable_validator=attrs.validators.instance_of(tuple),
        ),
        repr=False,
    )

    @classmethod
    def create_raw(
        cls,
        *,
        simulation: time_delay_statistics_simulation.TimeDelayStatisticsSimulation,
    ) -> TimeDelayStatisticsBuffers:
        histograms: list[TimeDelayHistogram] = []
        for energy_index, energy in enumerate(simulation.energies):
            histogram = TimeDelayHistogram.create_raw(
                ensemble=simulation.compound.ensemble,
                energy_index=energy_index,
                energy=float(energy),
            )
            histograms.append(histogram)

        return TimeDelayStatisticsBuffers(time_delays=tuple(histograms))

    @classmethod
    def create_unfolded(
        cls,
        *,
        simulation: time_delay_statistics_simulation.TimeDelayStatisticsSimulation,
        unfolding: str,
        polynomial_degree: int | None = None,
    ) -> TimeDelayStatisticsBuffers:
        histograms: list[TimeDelayHistogram] = []
        for energy_index, energy in enumerate(simulation.energies):
            histogram = TimeDelayHistogram.create_unfolded(
                ensemble=simulation.compound.ensemble,
                energy_index=energy_index,
                energy=float(energy),
                unfolding=unfolding,
                polynomial_degree=polynomial_degree,
            )
            histograms.append(histogram)

        return TimeDelayStatisticsBuffers(
            polynomial_degree=polynomial_degree,
            time_delays=tuple(histograms),
        )

    def accumulate_raw_time_delays(
        self,
        time_delays: np.ndarray[tuple[int, int], np.dtype[np.floating]],
    ) -> None:
        for histogram, delay_values in zip(self.time_delays, time_delays, strict=True):
            histogram.add_histogram_contribution(delay_values)

    def accumulate_unfolded_time_delays(
        self,
        time_delays: np.ndarray[tuple[int, int], np.dtype[np.floating]],
        *,
        energies: np.ndarray[tuple[int], np.dtype[np.floating]],
        cdf: FloatFunction,
        dimension: int,
    ) -> None:
        for energy, histogram, delay_values in zip(
            energies,
            self.time_delays,
            time_delays,
            strict=True,
        ):
            unfolded_delays = unfold_time_delays(
                delay_values,
                energy=float(energy),
                cdf=cdf,
                dimension=dimension,
            )
            histogram.add_histogram_contribution(unfolded_delays)

    def __iter__(self) -> Iterator[Data]:
        yield from self.time_delays
