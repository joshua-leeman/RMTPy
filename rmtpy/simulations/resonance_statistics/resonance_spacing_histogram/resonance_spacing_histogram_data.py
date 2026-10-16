from typing import cast, override

import attrs

from ....ensembles import ManyBodyEnsemble
from ....grids import scale_support
from ...base_data import Data
from ...histograms import Histogram

RESONANCE_SPACING_SUPPORT_UNITS_MEAN: tuple[float, float] = (0.0, 4.0)


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class ResonanceSpacingHistogram(Histogram):
    global_mean_spacing: float = attrs.field(
        default=1.0,
        converter=float,
        validator=attrs.validators.gt(0.0),
    )

    @classmethod
    def create_raw(cls, *, ensemble: ManyBodyEnsemble) -> ResonanceSpacingHistogram:
        global_mean_spacing = 2 * ensemble.spectral_radius / ensemble.dimension
        return cls(
            file_name="resonance_spacing_histogram",
            support=scale_support(
                RESONANCE_SPACING_SUPPORT_UNITS_MEAN,
                scale=global_mean_spacing,
            ),
            global_mean_spacing=global_mean_spacing,
        )

    @classmethod
    def create_unfolded(
        cls,
        *,
        file_name: str,
        unfolding: str,
        polynomial_degree: int | None = None,
    ) -> ResonanceSpacingHistogram:
        return cls(
            file_name=file_name,
            support=RESONANCE_SPACING_SUPPORT_UNITS_MEAN,
            unfolding=unfolding,
            polynomial_degree=polynomial_degree,
        )

    @override
    def validate_contribution(self, contribution: Data, /) -> None:
        super().validate_contribution(contribution)
        contribution = cast(ResonanceSpacingHistogram, contribution)
        if contribution.global_mean_spacing != self.global_mean_spacing:
            raise ValueError("Spacing contribution has an incompatible mean spacing.")
