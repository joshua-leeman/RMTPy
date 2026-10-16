import math
from typing import cast, override

import attrs
import numpy as np
from scipy.special import jn_zeros

from ....ensembles import ManyBodyEnsemble
from ....validators import is_finite_number
from ...base_data import Data
from ...histograms import Histogram
from ...time_scales import LOG_D_TIME_SUPPORT, LOG_D_UNFOLDED_TIME_SUPPORT

TIME_DELAY_NUM_BINS: int = 100


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class TimeDelayHistogram(Histogram):
    scale: float = attrs.field(
        converter=float,
        validator=(is_finite_number, attrs.validators.gt(0.0)),
    )
    energy: float = attrs.field(converter=float, validator=is_finite_number)
    energy_index: int = attrs.field(converter=int, validator=attrs.validators.ge(0))

    @classmethod
    def create_raw(
        cls,
        *,
        ensemble: ManyBodyEnsemble,
        energy_index: int,
        energy: float,
    ) -> TimeDelayHistogram:
        first_bessel_zero = cast(float, jn_zeros(1, 1)[0])
        scale = first_bessel_zero / ensemble.spectral_radius
        support = (
            LOG_D_TIME_SUPPORT[0] + math.log(scale, ensemble.dimension),
            LOG_D_TIME_SUPPORT[1] + math.log(scale, ensemble.dimension),
        )
        return cls(
            file_name=f"time_delay_energy_{energy_index}_histogram",
            support=support,
            log_base=ensemble.dimension,
            num_bins=TIME_DELAY_NUM_BINS,
            energy_index=energy_index,
            energy=energy,
            scale=scale,
        )

    @classmethod
    def create_unfolded(
        cls,
        *,
        ensemble: ManyBodyEnsemble,
        energy_index: int,
        energy: float,
        unfolding: str,
        polynomial_degree: int | None = None,
    ) -> TimeDelayHistogram:
        scale = 2 * np.pi
        support = (
            LOG_D_UNFOLDED_TIME_SUPPORT[0] + math.log(scale, ensemble.dimension),
            LOG_D_UNFOLDED_TIME_SUPPORT[1] + math.log(scale, ensemble.dimension),
        )
        suffix = f"_degree_{polynomial_degree}" if polynomial_degree is not None else ""
        return cls(
            file_name=f"time_delay_energy_{energy_index}_histogram_"
            + f"{unfolding}_unfolded{suffix}",
            support=support,
            log_base=ensemble.dimension,
            num_bins=TIME_DELAY_NUM_BINS,
            unfolding=unfolding,
            polynomial_degree=polynomial_degree,
            energy_index=energy_index,
            energy=energy,
            scale=scale,
        )

    @override
    def validate_contribution(self, contribution: Data, /) -> None:
        super().validate_contribution(contribution)
        contribution = cast(TimeDelayHistogram, contribution)
        if (contribution.energy_index, contribution.energy, contribution.scale) != (
            self.energy_index,
            self.energy,
            self.scale,
        ):
            raise ValueError("Time-delay contribution has incompatible energy or scale.")
