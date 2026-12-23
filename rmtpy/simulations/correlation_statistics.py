from collections.abc import Iterable
from typing import cast

import numpy as np
from scipy.sparse import diags_array

from ..compounds import CompoundEnsemble, SYKCompoundEnsemble
from ..compounds.fermionic_compound import FermionicCompoundEnsemble
from ..scattering import ChannelIndices, ComplexSeries, RealSeries, to_channel_indices


def to_correlation_indices(
    values: Iterable[ChannelIndices],
) -> tuple[ChannelIndices, ...]:
    normalized = tuple(to_channel_indices(row) for row in values)
    if not normalized or len(set(normalized)) != len(normalized):
        raise ValueError(
            "`correlation_indices` must be nonempty and contain unique quadruples."
        )
    return normalized


def validate_correlation_compound(
    _: object, _attribute: object, compound: CompoundEnsemble
) -> None:
    if compound.num_open_channels > compound.ensemble.dimension:
        raise ValueError(
            "The number of channels must not exceed the Hilbert-space dimension."
        )
    if not isinstance(compound, FermionicCompoundEnsemble):
        return
    if isinstance(compound, SYKCompoundEnsemble):
        compound.validate_channels()
        return

    coupling = compound.conjugated_coupling_matrix
    values = cast(ComplexSeries, np.asarray(coupling.data, dtype=np.complex128))
    tolerance = 128 * np.finfo(compound.ensemble.real_dtype).eps
    scale = float(cast(np.floating, np.max(np.abs(values), initial=0.0)))
    if np.any(np.abs(values.imag) > tolerance * scale):
        raise ValueError("VWZ requires real channel couplings in the comparison basis.")

    gram = coupling @ coupling.conj().T
    off_diagonal = gram - diags_array(gram.diagonal())
    diagonal = cast(RealSeries, np.asarray(np.abs(gram.diagonal()), dtype=np.float64))
    off_values = cast(ComplexSeries, np.asarray(off_diagonal.data, dtype=np.complex128))
    scale = float(np.max(diagonal, initial=0.0))
    if np.any(np.abs(off_values) > tolerance * scale):
        raise ValueError(
            "VWZ requires orthogonal channel couplings and a diagonal mean S. "
            + "This compound requires a channel-basis transformation."
        )
