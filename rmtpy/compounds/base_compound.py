from __future__ import annotations

import hashlib
import inspect
import math
from collections.abc import Callable, Iterator, Sequence
from functools import cached_property
from pathlib import Path
from typing import cast

import attrs
import numpy as np
import scipy.linalg
from scipy.special import jn_zeros

from ..conversion import (
    RMT_CONVERTER,
    SourceDict,
    canonicalize_source_dict,
    to_key_of_registry,
)
from ..density import DensityModel
from ..ensembles import SachdevYeKitaevEnsemble
from ..ensembles.many_body_ensemble import (
    ComplexHermitianMatrix,
    ManyBodyEnsemble,
    OrthogonalMatrix,
    RealEigenvalues,
    UnitaryMatrix,
)
from ..ensembles.poisson_ensemble import PoissonEnsemble
from ..naming import to_latex, to_path
from ..universal import time_delay_pdf


def build_hashed_id(
    array: np.ndarray[tuple[int, ...], np.dtype[np.generic]],
    /,
    *,
    num_hex: int = 16,
) -> str:
    hash_object = hashlib.sha256()
    hash_object.update(str(array.dtype).encode())
    hash_object.update(str(array.shape).encode())
    hash_object.update(array.tobytes())
    return hash_object.hexdigest()[:num_hex]


type ComplexEigenvalues = np.ndarray[tuple[int], np.dtype[np.complexfloating]]
type ComplexHamiltonian = np.ndarray[tuple[int, int], np.dtype[np.complexfloating]]
type CouplingMatrix = np.ndarray[
    tuple[int, int], np.dtype[np.floating | np.complexfloating]
]
type TimeDelays = np.ndarray[tuple[int, int], np.dtype[np.floating]]
type MatrixFloatFunction = np.ndarray[tuple[int, int, int], np.dtype[np.complexfloating]]
type CompoundFields = list[attrs.Attribute[object]]

NUMBER_OF_FREE_COMPLEX_FERMIONS: int = 1
NUMBER_OF_FREE_COMPLEX_FERMIONS_METADATA: dict[str, str] = {
    "dir_name": "Nf",
    "latex_name": r"N_\text{f}",
}

COMPOUND_REGISTRY: dict[str, type[attrs.AttrsInstance]] = {}

FIELDS_ORGANIZED_BY_ORDER = [
    "ensemble",
    "num_free_complex_fermions",
    "num_open_channels",
    "couplings",
]


def order_compound_fields(
    _: type[attrs.AttrsInstance],
    fields: CompoundFields,
) -> CompoundFields:
    return sorted(
        fields,
        key=lambda field: (
            FIELDS_ORGANIZED_BY_ORDER.index(field.name)
            if field.name in FIELDS_ORGANIZED_BY_ORDER
            else len(FIELDS_ORGANIZED_BY_ORDER)
        ),
    )


def _compute_default_couplings(
    compound: CompoundEnsemble,
) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    uniform_strength = cast(float, np.sqrt(compound.ensemble.spectral_radius))
    couplings = np.full(compound.num_open_channels, uniform_strength, order="C")
    couplings.flags.writeable = False
    return couplings


def _convert_couplings_array(
    input: int | float | Sequence[int | float],
    compound: attrs.AttrsInstance,
) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    if not isinstance(compound, CompoundEnsemble):
        raise TypeError(f"Expected CompoundEnsemble instance, got {type(compound)}.")

    if isinstance(input, (int, float)):
        if input <= 0 or not np.isfinite(input):
            raise ValueError("Coupling strength must be a positive, finite scalar.")

        couplings = np.full(compound.num_open_channels, float(input))
    else:
        couplings = np.asarray(input, copy=True, order="C", dtype=np.float64)

    return couplings


def _validate_num_free_complex_fermions(
    compound: CompoundEnsemble,
    _: object,
    num_free_complex_fermions: int,
) -> None:
    if num_free_complex_fermions > compound.ensemble.num_majoranas // 2:
        raise ValueError(
            "Number of free complex fermions must be less than the implied number "
            + "of complex fermions in the quasi-stable space "
            + f"{compound.ensemble.num_majoranas // 2}, got "
            + f"{num_free_complex_fermions} instead."
        )


def _validate_couplings_array(
    compound: CompoundEnsemble,
    _: attrs.Attribute[np.ndarray[tuple[int], np.dtype[np.floating]]],
    couplings: np.ndarray[tuple[int], np.dtype[np.floating]],
) -> None:
    if couplings.shape != (compound.num_open_channels,):
        raise ValueError(
            f"Coupling strengths array must have shape ({compound.num_open_channels},), "
            + f"got {couplings.shape}."
        )
    if not np.isrealobj(couplings):
        raise ValueError("Coupling strengths array must have real, nonnegative values.")
    if not np.all(np.isfinite(couplings)) or not np.all(couplings >= 0):
        raise ValueError(
            "Coupling strengths array must have finite, real, nonnegative values."
        )


def _structure_hook_for_compound(
    source: SourceDict | CompoundEnsemble,
    target_compound: type[CompoundEnsemble],
) -> CompoundEnsemble:
    if isinstance(source, CompoundEnsemble):
        return source

    if isinstance(source, dict):
        compound_dict = canonicalize_source_dict(source, registry=COMPOUND_REGISTRY)

        compound_type = compound_dict["type"]
        if not isinstance(compound_type, str):
            raise TypeError("Configuration `type` must be a string.")

        parameters = compound_dict["parameters"]
        if not isinstance(parameters, dict):
            raise TypeError("Configuration `parameters` must be a dictionary.")

        compound_cls = COMPOUND_REGISTRY[to_key_of_registry(compound_type)]
        compound_factory = cast(Callable[..., CompoundEnsemble], compound_cls)
        compound = compound_factory(**parameters)
    else:
        raise TypeError("`source` is not a CompoundEnsemble.")

    if not isinstance(compound, target_compound):
        raise TypeError(
            f"Expected {target_compound.__name__}, got {type(compound).__name__}."
        )

    return compound


def _unstructure_hook_for_compound(compound: CompoundEnsemble) -> SourceDict:
    fields = attrs.fields_dict(type(compound))
    parameters = {
        name: RMT_CONVERTER.unstructure(getattr(compound, name))
        for name, attr in fields.items()
        if attr.init
    }

    return {
        "type": type(compound).__name__,
        "parameters": parameters,
    }


def _register_compound_hooks(
    compound_cls: type[CompoundEnsemble],
) -> type[CompoundEnsemble]:
    RMT_CONVERTER.register_structure_hook(compound_cls, _structure_hook_for_compound)
    RMT_CONVERTER.register_unstructure_hook(compound_cls, _unstructure_hook_for_compound)
    COMPOUND_REGISTRY[to_key_of_registry(compound_cls.__name__)] = compound_cls

    return compound_cls


@_register_compound_hooks
@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class CompoundEnsemble:
    ensemble: ManyBodyEnsemble = attrs.field(
        converter=ManyBodyEnsemble.create,
        validator=(
            attrs.validators.instance_of(ManyBodyEnsemble),
            attrs.validators.not_(attrs.validators.instance_of(PoissonEnsemble)),
            attrs.validators.not_(attrs.validators.instance_of(SachdevYeKitaevEnsemble)),
        ),
    )
    num_free_complex_fermions: int = attrs.field(
        default=NUMBER_OF_FREE_COMPLEX_FERMIONS,
        converter=int,
        validator=(
            attrs.validators.ge(0),
            _validate_num_free_complex_fermions,
        ),
        metadata=NUMBER_OF_FREE_COMPLEX_FERMIONS_METADATA,
    )
    couplings: np.ndarray[tuple[int], np.dtype[np.floating]] = attrs.field(
        default=attrs.Factory(_compute_default_couplings, takes_self=True),
        converter=attrs.Converter(_convert_couplings_array, takes_self=True),
        validator=_validate_couplings_array,
        repr=False,
    )

    @classmethod
    def __attrs_init_subclass__(cls) -> None:
        if inspect.isabstract(cls):
            return

        key = to_key_of_registry(cls.__name__)
        COMPOUND_REGISTRY[key] = cls

    @classmethod
    def create[CompoundType: CompoundEnsemble](
        cls: type[CompoundType],
        src: SourceDict | CompoundEnsemble,
    ) -> CompoundType:
        return RMT_CONVERTER.structure(src, cls)

    @cached_property
    def num_open_channels(self) -> int:
        return math.comb(self.ensemble.num_majoranas // 2, self.num_free_complex_fermions)

    @cached_property
    def resonance_density(self) -> DensityModel:
        return DensityModel(
            dimension=self.ensemble.dimension,
            support=self.ensemble.spectral_support,
            max_polynomial_degree=self.ensemble.max_spectral_polynomial_degree,
            orthonormal_polynomials=self.ensemble.orthonormal_polynomials,
            polynomial_weight=self.ensemble.polynomial_weight,
        )

    @property
    def rng_state(self) -> dict[str, object]:
        return dict(self.ensemble.rng.bit_generator.state)

    @property
    def latex_name(self) -> str:
        return self.ensemble.latex_name

    @property
    def token_name(self) -> str:
        return self.ensemble.token_name

    @property
    def to_latex(self) -> str:
        ensemble_as_latex = self.ensemble.to_latex.replace(
            self.ensemble.latex_name, self.latex_name
        ).strip("$")
        return to_latex(self, latex_name=ensemble_as_latex)

    @property
    def to_path(self) -> Path:
        ensemble_path = self.ensemble.to_path
        root = Path(self.token_name) / Path(*ensemble_path.parts[1:])
        path = to_path(self, root=root)

        couplings_equal_first = cast(
            np.ndarray[tuple[int], np.dtype[np.bool_]],
            self.couplings == self.couplings[0],
        )
        if not np.all(couplings_equal_first):
            coupling_strengths_id = build_hashed_id(self.couplings)
            return path / f"couplingsID_{coupling_strengths_id}"

        mean_coupling_squared = float(np.mean(self.couplings**2))
        coupling_exponent = cast(
            float, np.log10(mean_coupling_squared / self.ensemble.spectral_radius)
        )

        return path / f"alpha_{coupling_exponent:.5g}".replace(".", "p")

    def generate_effective_hamiltonian(self) -> ComplexHamiltonian:
        hamiltonian = self.ensemble.generate_matrix(use_complex_dtype=True)
        self._add_width_matrix_to_hamiltonian(cast(ComplexHermitianMatrix, hamiltonian))
        return cast(ComplexHamiltonian, hamiltonian)

    def effective_hamiltonian_stream(self, realizs: int) -> Iterator[ComplexHamiltonian]:
        for hamiltonian in self.ensemble.matrix_stream(realizs, use_complex_dtype=True):
            self._add_width_matrix_to_hamiltonian(
                cast(ComplexHermitianMatrix, hamiltonian)
            )
            yield cast(ComplexHamiltonian, hamiltonian)

    def resonances_stream(self, realizs: int) -> Iterator[ComplexEigenvalues]:
        lapack_geev = self._pick_lapack_geev(use_complex_dtype=True)

        for effective_hamiltonian in self.effective_hamiltonian_stream(realizs):
            resonances, _, _, _ = cast(
                tuple[ComplexEigenvalues, object, object, object],
                lapack_geev(
                    effective_hamiltonian, compute_vl=0, compute_vr=0, overwrite_a=True
                ),
            )
            yield resonances

    def resonance_real_parts_stream(self, realizs: int) -> Iterator[RealEigenvalues]:
        for resonances in self.resonances_stream(realizs=realizs):
            yield np.real(resonances)

    def partial_widths_stream(
        self,
        realizs: int,
    ) -> Iterator[np.ndarray[tuple[int, int], np.dtype[np.floating]]]:
        for _, eigvecs in self.ensemble.eigsys_stream(realizs=realizs):
            rotated_coupling_matrix, rotated_conjugated_coupling_matrix = (
                self._rotate_coupling_matrix_by_eigvecs(eigvecs)
            )
            rotated_coupling_matrix *= rotated_conjugated_coupling_matrix

            yield np.real(rotated_coupling_matrix)

    def reaction_matrix_stream(
        self,
        realizs: int,
        *,
        energies: np.ndarray[tuple[int], np.dtype[np.floating]],
    ) -> Iterator[tuple[MatrixFloatFunction, RealEigenvalues]]:
        resolvent = np.empty(
            (energies.size, self.ensemble.dimension),
            self.ensemble.real_dtype.type,
            order="C",
        )
        reaction_matrix = np.empty(
            (energies.size, self.num_open_channels, self.num_open_channels),
            self.ensemble.complex_dtype.type,
            order="C",
        )

        for eigvals, eigvecs in self.ensemble.eigsys_stream(realizs=realizs):
            rotated_coupling_matrix, rotated_conjugated_coupling_matrix = (
                self._rotate_coupling_matrix_by_eigvecs(eigvecs)
            )

            _ = np.subtract(energies[:, None], eigvals[None, :], out=resolvent)
            _ = np.reciprocal(resolvent, out=resolvent)

            _ = np.einsum(
                "da, nd, db -> nab",
                rotated_conjugated_coupling_matrix,
                resolvent,
                rotated_coupling_matrix,
                out=reaction_matrix,
                optimize=True,
            )
            reaction_matrix /= 2

            yield reaction_matrix, eigvals

    def reaction_matrix_pair_stream(
        self,
        realizs: int,
        *,
        energies: np.ndarray[tuple[int], np.dtype[np.floating]],
    ) -> Iterator[tuple[MatrixFloatFunction, MatrixFloatFunction, RealEigenvalues]]:
        resolvent = np.empty(
            (energies.size, self.ensemble.dimension),
            self.ensemble.real_dtype.type,
            order="C",
        )
        reaction_matrix = np.empty(
            (energies.size, self.num_open_channels, self.num_open_channels),
            self.ensemble.complex_dtype.type,
            order="C",
        )
        reaction_matrix_2 = np.empty(
            (energies.size, self.num_open_channels, self.num_open_channels),
            self.ensemble.complex_dtype.type,
            order="C",
        )

        for eigvals, eigvecs in self.ensemble.eigsys_stream(realizs=realizs):
            rotated_coupling_matrix, rotated_conjugated_coupling_matrix = (
                self._rotate_coupling_matrix_by_eigvecs(eigvecs)
            )

            _ = np.subtract(energies[:, None], eigvals[None, :], out=resolvent)
            _ = np.reciprocal(resolvent, out=resolvent)

            _ = np.einsum(
                "da, nd, db -> nab",
                rotated_conjugated_coupling_matrix,
                resolvent,
                rotated_coupling_matrix,
                out=reaction_matrix,
                optimize=True,
            )
            reaction_matrix /= 2

            _ = np.square(resolvent, out=resolvent)

            _ = np.einsum(
                "da, nd, db -> nab",
                rotated_conjugated_coupling_matrix,
                resolvent,
                rotated_coupling_matrix,
                out=reaction_matrix_2,
                optimize=True,
            )
            reaction_matrix_2 /= 2

            yield reaction_matrix, reaction_matrix_2, eigvals

    def scattering_matrix_stream(
        self,
        realizs: int,
        *,
        energies: np.ndarray[tuple[int], np.dtype[np.floating]],
    ) -> Iterator[tuple[MatrixFloatFunction, RealEigenvalues]]:
        numerator = np.empty(
            (energies.size, self.num_open_channels, self.num_open_channels),
            self.ensemble.complex_dtype.type,
            order="C",
        )

        for reaction_matrix, eigvals in self.reaction_matrix_stream(
            realizs, energies=energies
        ):
            diag_indices = np.arange(self.num_open_channels)
            reaction_matrix *= 1j
            reaction_matrix[:, diag_indices, diag_indices] += 1

            _ = np.conjugate(reaction_matrix.swapaxes(-1, -2), out=numerator)

            denominator = reaction_matrix
            s_matrix = scipy.linalg.solve(
                denominator,
                numerator,
                overwrite_a=True,
                overwrite_b=True,
                check_finite=False,
            )

            yield s_matrix, eigvals

    def wigner_smith_matrix_stream(
        self,
        realizs: int,
        *,
        energies: np.ndarray[tuple[int], np.dtype[np.floating]],
    ) -> Iterator[tuple[MatrixFloatFunction, RealEigenvalues]]:
        reaction_matrix_adjoint = np.empty(
            (energies.size, self.num_open_channels, self.num_open_channels),
            self.ensemble.complex_dtype.type,
            order="C",
        )

        for (
            reaction_matrix,
            reaction_matrix_2,
            eigvals,
        ) in self.reaction_matrix_pair_stream(realizs, energies=energies):
            diag_indices = np.arange(self.num_open_channels)
            reaction_matrix *= -1j
            reaction_matrix[:, diag_indices, diag_indices] += 1

            _ = np.conjugate(
                reaction_matrix.swapaxes(-1, -2), out=reaction_matrix_adjoint
            )

            left_factor = scipy.linalg.solve(
                reaction_matrix,
                reaction_matrix_2,
                overwrite_a=True,
                overwrite_b=True,
                check_finite=False,
            )

            wigner_smith_matrix = scipy.linalg.solve(
                reaction_matrix_adjoint.swapaxes(-1, -2),
                left_factor.swapaxes(-1, -2),
                overwrite_a=True,
                overwrite_b=True,
                check_finite=False,
            )
            wigner_smith_matrix = (
                wigner_smith_matrix.swapaxes(-1, -2) + wigner_smith_matrix.conj()
            )

            yield wigner_smith_matrix, eigvals

    def time_delays_stream(
        self,
        realizs: int,
        *,
        energies: np.ndarray[tuple[int], np.dtype[np.floating]],
    ) -> Iterator[tuple[TimeDelays, RealEigenvalues]]:
        for delay_matrix, eigvals in self.wigner_smith_matrix_stream(
            realizs, energies=energies
        ):
            yield np.linalg.eigvalsh(delay_matrix), eigvals

    def time_delay_pdf(
        self,
        times: np.ndarray[tuple[int], np.dtype[np.floating]],
        /,
    ) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
        global_mean_spacing = 2 * self.ensemble.spectral_radius / self.ensemble.dimension
        j_1_1 = cast(float, jn_zeros(1, 1)[0])
        heisenberg_time = 2 * j_1_1 / global_mean_spacing

        return time_delay_pdf(
            times,
            num_open_channels=self.num_open_channels,
            heisenberg_time=heisenberg_time,
        )

    def _add_width_matrix_to_hamiltonian(
        self, hamiltonian: ComplexHermitianMatrix
    ) -> None:
        diag_indices = np.diag_indices(self.num_open_channels)
        hamiltonian[diag_indices] -= 0.5j * (self.couplings**2)

    def _rotate_coupling_matrix_by_eigvecs(
        self,
        eigvecs: OrthogonalMatrix | UnitaryMatrix,
    ) -> tuple[CouplingMatrix, CouplingMatrix]:
        rotated_coupling_matrix = eigvecs[: self.num_open_channels, :].T.conj()
        rotated_coupling_matrix *= self.couplings[None, :]

        if np.isrealobj(rotated_coupling_matrix):
            rotated_conjugated_coupling_matrix = rotated_coupling_matrix
        else:
            rotated_conjugated_coupling_matrix = np.conjugate(rotated_coupling_matrix)

        return rotated_coupling_matrix, rotated_conjugated_coupling_matrix

    def _pick_linalg_dtype(self, use_complex_dtype: bool = False) -> np.dtype:
        if use_complex_dtype or self.ensemble.dyson_index != 1:
            return self.ensemble.complex_dtype
        else:
            return self.ensemble.real_dtype

    def _pick_lapack_geev(self, *, use_complex_dtype: bool = False):
        matrix_dtype = self._pick_linalg_dtype(use_complex_dtype=use_complex_dtype)
        return scipy.linalg.get_lapack_funcs("geev", dtype=matrix_dtype)
