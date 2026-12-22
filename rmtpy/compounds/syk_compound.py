from __future__ import annotations

from functools import cached_property
from itertools import chain, combinations, islice
from typing import override

import attrs
import numpy as np
from scipy.sparse import csc_array, csr_array, diags_array, vstack

from ..ensembles.syk_model import SachdevYeKitaevEnsemble
from .base_compound import order_compound_fields
from .fermionic_compound import FermionicCompoundEnsemble

SYK_CHANNEL_MODEL: str = "canonical-fock"
SYK_SYMMETRY_PRESERVING_CHANNEL_MODEL: str = "symmetry-preserving"


def _default_channel_model(compound: SYKCompoundEnsemble) -> str:
    return (
        SYK_SYMMETRY_PRESERVING_CHANNEL_MODEL
        if compound.symmetry_preserving_contacts
        else SYK_CHANNEL_MODEL
    )


@attrs.frozen(
    kw_only=True,
    eq=False,
    weakref_slot=False,
    field_transformer=order_compound_fields,
)
class SYKCompoundEnsemble(FermionicCompoundEnsemble):
    ensemble: SachdevYeKitaevEnsemble = attrs.field(
        converter=SachdevYeKitaevEnsemble.create,
        validator=attrs.validators.instance_of(SachdevYeKitaevEnsemble),
    )
    symmetry_preserving_contacts: bool = attrs.field(
        default=True,
        validator=attrs.validators.instance_of(bool),
    )
    channel_model: str = attrs.field(
        default=attrs.Factory(_default_channel_model, takes_self=True),
        validator=attrs.validators.in_(
            (SYK_CHANNEL_MODEL, SYK_SYMMETRY_PRESERVING_CHANNEL_MODEL)
        ),
        metadata={"dir_name": "contacts"},
    )

    @property
    @override
    def physical_contacts(self) -> dict:
        return {
            **super().physical_contacts,
            "candidate_occupations": self.channel_occupation_masks.tolist(),
        }

    @override
    def format_latex(self, *, coupling_sweep: bool = False) -> str:
        expression = super().format_latex(coupling_sweep=coupling_sweep)
        if not self.symmetry_preserving_contacts:
            expression = expression.removesuffix("$") + r"\ (\mathrm{SPC\ off})$"
        return expression

    def __attrs_post_init__(self) -> None:
        expected = (
            SYK_SYMMETRY_PRESERVING_CHANNEL_MODEL
            if self.symmetry_preserving_contacts
            else SYK_CHANNEL_MODEL
        )
        if self.channel_model != expected:
            raise ValueError(
                "`channel_model` contradicts `symmetry_preserving_contacts`."
            )
        if (
            self.symmetry_preserving_contacts
            and self.ensemble.dyson_index == 4
            and (
                self.num_open_channels % 2
                or not np.allclose(
                    self.couplings[::2], self.couplings[1::2], rtol=1e-12, atol=0
                )
            )
        ):
            raise ValueError(
                "Symmetry-preserving GSE contacts require an even channel count "
                "and equal strengths within adjacent Kramers pairs; set "
                "`symmetry_preserving_contacts=False` for canonical Fock contacts."
            )

    @property
    def contact_label(self) -> str:
        return (
            "symmetry-preserving contacts"
            if self.symmetry_preserving_contacts
            else "canonical Fock contacts"
        )

    @cached_property
    @override
    def conjugated_coupling_matrix(self) -> csc_array:
        fermions = self.num_free_complex_fermions
        if fermions is not None and self.ensemble.is_even_parity != (fermions % 2 == 0):
            syk_parity = "even" if self.ensemble.is_even_parity else "odd"
            fermion_parity = "even" if fermions % 2 == 0 else "odd"
            raise ValueError(
                "SYK model and `num_free_complex_fermions` must share parity; "
                + f"SYK parity is {syk_parity}, while "
                + "`num_free_complex_fermions`="
                + f"{self.num_free_complex_fermions} is {fermion_parity}."
            )

        basis = self.ensemble.majorana_fermion_basis
        adapt = self.symmetry_preserving_contacts and self.ensemble.dyson_index in (1, 4)
        strengths = np.ones(self.num_open_channels) if adapt else self.couplings
        if fermions is None:
            coupling_matrix = (
                basis.build_conjugated_compound_coupling_matrix_for_channels(
                    num_open_channels=self.num_open_channels,
                    coupling_strengths=strengths,
                )
            )
        else:
            coupling_matrix = basis.build_conjugated_compound_coupling_matrix(
                num_free_complex_fermions=fermions,
                coupling_strengths=strengths,
            )
        if adapt:
            coupling_matrix = self._adapt_contacts(coupling_matrix.tocsr())
        dtype = (
            self.ensemble.complex_dtype
            if np.iscomplexobj(coupling_matrix.data)
            else self.ensemble.real_dtype
        )
        return coupling_matrix.astype(dtype, copy=False)

    def _adapt_contacts(self, canonical: csr_array) -> csc_array:
        """Adapt unit canonical seeds without mixing distinct partner orbits."""
        full_mask = (1 << (self.ensemble.num_majoranas // 2)) - 1
        seen: dict[int, int] = {}
        rows: list[csr_array] = []
        if self.ensemble.dyson_index == 1:
            # In the real Hamiltonian basis the antiunitary is complex conjugation.
            # Each Fock state and its conjugate are orthogonal. Their real and
            # imaginary parts give two orthonormal contacts when both are selected.
            for index, mask in enumerate(self.channel_occupation_masks):
                orbit = min(int(mask), int(mask) ^ full_mask)
                first = seen.get(orbit)
                if first is None:
                    seen[orbit] = index
                    row = canonical[index : index + 1].real
                else:
                    row = canonical[first : first + 1].imag
                rows.append(row * np.sqrt(2))
        else:
            basis = self.ensemble.majorana_fermion_basis
            charge = basis.charge_conjugation_unitary[basis.parity_block_slice]
            for index, mask in enumerate(self.channel_occupation_masks):
                orbit = min(int(mask), int(mask) ^ full_mask)
                if orbit in seen:
                    continue
                seen[orbit] = index
                state = canonical[index : index + 1].conj().T
                partner = charge @ state.conj()
                rows.extend((state.conj().T.tocsr(), partner.conj().T.tocsr()))
                if len(rows) == self.num_open_channels:
                    break
        coupling = vstack(rows, format="csc").multiply(self.couplings[:, None]).tocsc()
        coupling.eliminate_zeros()
        return coupling

    @cached_property
    def channel_occupation_masks(self) -> np.ndarray:
        """Ordered canonical candidates before symmetry adaptation."""
        n = self.ensemble.num_majoranas // 2
        occupations = (
            combinations(range(n), self.num_free_complex_fermions)
            if self.num_free_complex_fermions is not None
            else chain.from_iterable(
                combinations(range(n), j)
                for j in range(0 if self.ensemble.is_even_parity else 1, n + 1, 2)
            )
        )
        masks = np.fromiter(
            (
                sum(1 << bit for bit in occupation)
                for occupation in islice(occupations, self.num_open_channels)
            ),
            dtype=np.uint64,
            count=self.num_open_channels,
        )
        masks.flags.writeable = False
        return masks

    def validate_channels(self) -> None:
        coupling = self.conjugated_coupling_matrix
        gram = coupling @ coupling.conj().T
        error_gram = gram - diags_array(self.couplings**2)
        tolerance = float(128 * np.finfo(self.ensemble.real_dtype).eps)
        scale = float(np.max(self.couplings, initial=0.0))
        if np.any(np.abs(error_gram.data) > tolerance * scale**2):
            raise ValueError(
                "SYK contacts require orthogonal channels with the specified strengths."
            )
        if self.symmetry_preserving_contacts and self.ensemble.dyson_index in (1, 4):
            if not self.opening_preserves_antiunitary():
                raise ValueError(
                    "SYK opening does not preserve its antiunitary symmetry."
                )
            return
        self._validate_canonical_occupations(tolerance, scale)

    def validate_canonical_channels(self) -> None:
        if self.symmetry_preserving_contacts and self.ensemble.dyson_index in (1, 4):
            raise ValueError(
                "Canonical validation requires `symmetry_preserving_contacts=False`."
            )
        self.validate_channels()

    def _validate_canonical_occupations(self, tolerance: float, scale: float) -> None:
        coupling = self.conjugated_coupling_matrix
        basis = self.ensemble.majorana_fermion_basis
        for bit in range(self.ensemble.num_majoranas // 2):
            z = (
                1j
                * basis.majorana_fermions[2 * bit]
                @ basis.majorana_fermions[2 * bit + 1]
            )[basis.parity_block_slice]
            signs = 1 - 2 * ((self.channel_occupation_masks >> bit) & 1).astype(np.int8)
            error = coupling @ z - coupling.multiply(signs[:, None])
            if np.any(np.abs(error.data) > tolerance * scale):
                raise ValueError(
                    "SYK contacts must be the selected canonical Fock states."
                )

    def opening_preserves_antiunitary(
        self, channel_indices: tuple[int, ...] | None = None
    ) -> bool:
        if self.ensemble.dyson_index not in (1, 4):
            return True
        coupling = self.conjugated_coupling_matrix
        if channel_indices is not None:
            coupling = coupling[list(channel_indices), :]
        opening = coupling.conj().T @ coupling
        transformed = opening.conj()
        if self.ensemble.dyson_index == 4:
            basis = self.ensemble.majorana_fermion_basis
            charge = basis.charge_conjugation_unitary[basis.parity_block_slice]
            transformed = charge @ transformed @ charge.conj().T
        error = opening - transformed
        scale = float(np.max(np.abs(opening.data), initial=0.0))
        tolerance = 128 * np.finfo(self.ensemble.real_dtype).eps
        return bool(np.all(np.abs(error.data) <= tolerance * scale))
