import attrs

from ....density import DensityModel
from ....grids import scale_support
from ...histograms import Histogram

UNFOLDED_LEVEL_SUPPORT_UNITS_DIMENSION: tuple[float, float] = (-1.2, 1.2)


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class SpectralHistogram(Histogram):
    @classmethod
    def create_raw(cls, *, spectral_density: DensityModel) -> SpectralHistogram:
        return cls(
            file_name="spectral_histogram",
            support=spectral_density.plot_range,
        )

    @classmethod
    def create_unfolded(
        cls,
        *,
        file_name: str,
        dimension: int,
        unfolding: str,
        polynomial_degree: int | None = None,
    ) -> SpectralHistogram:
        unfolded_level_support = scale_support(
            UNFOLDED_LEVEL_SUPPORT_UNITS_DIMENSION,
            scale=dimension,
        )
        return cls(
            file_name=file_name,
            support=unfolded_level_support,
            unfolding=unfolding,
            polynomial_degree=polynomial_degree,
        )
