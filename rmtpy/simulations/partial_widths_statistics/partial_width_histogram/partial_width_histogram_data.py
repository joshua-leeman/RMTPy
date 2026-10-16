from typing import cast, override

import attrs

from ...base_data import Data
from ..mean_scaled_histogram import MeanScaledHistogram

PARTIAL_WIDTH_LOG10_SUPPORT: tuple[float, float] = (-5.0, 2.0)
PARTIAL_WIDTH_NUM_BINS: int = 60
WIDTH_LOG_BASE: float = 10.0


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class PartialWidthHistogram(MeanScaledHistogram):
    channel_index: int = attrs.field(converter=int, validator=attrs.validators.ge(0))

    @classmethod
    def create(cls, *, state_index: int, channel_index: int) -> PartialWidthHistogram:
        return cls(
            file_name=f"partial_width_state_{state_index}_channel_{channel_index}_histogram",
            log_base=WIDTH_LOG_BASE,
            support=PARTIAL_WIDTH_LOG10_SUPPORT,
            num_bins=PARTIAL_WIDTH_NUM_BINS,
            state_index=state_index,
            channel_index=channel_index,
        )

    @property
    @override
    def index(self) -> tuple[int, ...]:
        return (self.state_index, self.channel_index)

    @override
    def validate_contribution(self, contribution: Data, /) -> None:
        super().validate_contribution(contribution)
        contribution = cast(PartialWidthHistogram, contribution)
        if contribution.channel_index != self.channel_index:
            raise ValueError(
                "Partial-width contribution has an incompatible channel index.",
            )
