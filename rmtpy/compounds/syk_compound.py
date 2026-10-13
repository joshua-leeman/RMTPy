from functools import cached_property
from typing import override

import attrs
from scipy.sparse import csc_array

from ..ensembles.syk_model import SachdevYeKitaevEnsemble
from .base_compound import order_compound_fields
from .fermionic_compound import FermionicCompoundEnsemble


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

    @cached_property
    @override
    def conjugated_coupling_matrix(self) -> csc_array:
        free_fermions_are_even = self.num_free_complex_fermions % 2 == 0
        if self.ensemble.is_even_parity != free_fermions_are_even:
            syk_parity = "even" if self.ensemble.is_even_parity else "odd"
            fermion_parity = "even" if free_fermions_are_even else "odd"
            raise ValueError(
                "SYK model and `num_free_complex_fermions` must share parity; "
                + f"SYK parity is {syk_parity}, while "
                + "`num_free_complex_fermions`="
                + f"{self.num_free_complex_fermions} is {fermion_parity}."
            )

        return self.ensemble.majorana_fermion_basis.build_conjugated_compound_coupling_matrix(
            num_free_complex_fermions=self.num_free_complex_fermions,
            coupling_strengths=self.couplings,
            dyson_index=self.ensemble.dyson_index,
        )
