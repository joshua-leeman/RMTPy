from collections.abc import Iterator
from typing import Protocol

import attrs
import numpy as np

from ...compounds import CompoundEnsemble
from ...polynomials import FloatFunction
from ...scattering import RealSeries
from ..unfolding import unfold_time_delays
from .time_delay_histogram import TimeDelayHistogram


class TimeDelayStatisticsContext(Protocol):
    @property
    def compound(self) -> CompoundEnsemble: ...

    @property
    def energies(self) -> RealSeries: ...

    @property
    def raw_log_delay_range(self) -> tuple[float, float]: ...

    @property
    def unfolded_log_delay_range(self) -> tuple[float, float]: ...

    @property
    def delay_num_bins(self) -> int: ...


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
        simulation: TimeDelayStatisticsContext,
        quantity: str = "proper",
    ) -> TimeDelayStatisticsBuffers:
        histograms: list[TimeDelayHistogram] = []
        for energy_index, energy in enumerate(simulation.energies):
            histogram = TimeDelayHistogram.create_raw(
                ensemble=simulation.compound.ensemble,
                energy_index=energy_index,
                energy=float(energy),
                log_range=simulation.raw_log_delay_range,
                num_bins=simulation.delay_num_bins,
                quantity=quantity,
            )
            histograms.append(histogram)

        return cls(time_delays=tuple(histograms))

    @classmethod
    def create_unfolded(
        cls,
        *,
        simulation: TimeDelayStatisticsContext,
        unfolding: str,
        polynomial_degree: int | None = None,
        quantity: str = "proper",
    ) -> TimeDelayStatisticsBuffers:
        histograms: list[TimeDelayHistogram] = []
        for energy_index, energy in enumerate(simulation.energies):
            histogram = TimeDelayHistogram.create_unfolded(
                ensemble=simulation.compound.ensemble,
                energy_index=energy_index,
                energy=float(energy),
                unfolding=unfolding,
                polynomial_degree=polynomial_degree,
                log_range=simulation.unfolded_log_delay_range,
                num_bins=simulation.delay_num_bins,
                quantity=quantity,
            )
            histograms.append(histogram)

        return TimeDelayStatisticsBuffers(
            polynomial_degree=polynomial_degree,
            time_delays=tuple(histograms),
        )

    def __iter__(self) -> Iterator[TimeDelayHistogram]:
        yield from self.time_delays

    def accumulate_raw_time_delays(
        self,
        time_delays: np.ndarray[tuple[int, int], np.dtype[np.floating]],
        *,
        weisskopf_times: np.ndarray[tuple[int], np.dtype[np.floating]],
        proper_reference_times: np.ndarray | None = None,
    ) -> None:
        for index, (histogram, delay_values, reference) in enumerate(
            zip(self.time_delays, time_delays, weisskopf_times, strict=True)
        ):
            valid = (
                np.isfinite(delay_values)
                if histogram.quantity == "collision"
                else np.ones(delay_values.size, dtype=bool)
            )
            values = delay_values[valid]
            histogram.add_histogram_contribution(
                values,
                rejected_count=int(delay_values.size - values.size),
                weisskopf_time=float(reference),
                proper_reference_time=(
                    None
                    if proper_reference_times is None
                    else float(proper_reference_times[index])
                ),
            )

    def accumulate_unfolded_time_delays(
        self,
        time_delays: np.ndarray[tuple[int, int], np.dtype[np.floating]],
        *,
        energies: np.ndarray[tuple[int], np.dtype[np.floating]],
        cdf: FloatFunction,
        dimension: int,
        weisskopf_times: np.ndarray[tuple[int], np.dtype[np.floating]],
        proper_reference_times: np.ndarray | None = None,
    ) -> None:
        for index, (energy, delay_values, reference) in enumerate(
            zip(
                energies,
                time_delays,
                weisskopf_times,
                strict=True,
            )
        ):
            unfolded_delays = unfold_time_delays(
                delay_values,
                energy=float(energy),
                cdf=cdf,
                dimension=dimension,
            )
            unfolded_reference = unfold_reference(
                float(reference), energy=float(energy), cdf=cdf, dimension=dimension
            )
            proper_reference = (
                None
                if proper_reference_times is None
                else unfold_reference(
                    float(proper_reference_times[index]),
                    energy=float(energy),
                    cdf=cdf,
                    dimension=dimension,
                )
            )
            self.time_delays[index].add_histogram_contribution(
                unfolded_delays,
                rejected_count=delay_values.size - unfolded_delays.size,
                weisskopf_time=unfolded_reference,
                proper_reference_time=proper_reference,
            )


def unfold_reference(
    reference: float, *, energy: float, cdf: FloatFunction, dimension: int
) -> float | None:
    values = unfold_time_delays(
        np.array([reference]), energy=energy, cdf=cdf, dimension=dimension
    )
    return float(values[0]) if values.size else None
