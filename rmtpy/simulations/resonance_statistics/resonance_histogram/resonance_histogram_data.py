import attrs

from ....density import DensityModel
from ....grids import scale_support
from ...histograms import Histogram

UNFOLDED_RESONANCE_SUPPORT_UNITS_DIMENSION: tuple[float, float] = (-1.2, 1.2)


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class ResonanceHistogram(Histogram):
    @classmethod
    def create_raw(cls, *, resonance_density: DensityModel) -> ResonanceHistogram:
        return cls(
            file_name="resonance_histogram",
            support=resonance_density.plot_range,
        )

    @classmethod
    def create_unfolded(
        cls,
        *,
        file_name: str,
        dimension: int,
        unfolding: str,
        polynomial_degree: int | None = None,
    ) -> ResonanceHistogram:
        unfolded_resonance_support = scale_support(
            UNFOLDED_RESONANCE_SUPPORT_UNITS_DIMENSION,
            scale=dimension,
        )
        return cls(
            file_name=file_name,
            support=unfolded_resonance_support,
            unfolding=unfolding,
            polynomial_degree=polynomial_degree,
        )
