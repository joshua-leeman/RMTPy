from __future__ import annotations

import inspect
import math
import operator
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
    source_parameters,
    to_key_of_registry,
)
from ..density import DensityModel
from ..draws import Draw, draw_index
from ..ensembles import SachdevYeKitaevEnsemble
from ..ensembles.many_body_ensemble import (
    ComplexHermitianMatrix,
    ManyBodyEnsemble,
    OrthogonalMatrix,
    RealEigenvalues,
    UnitaryMatrix,
)
from ..ensembles.poisson_ensemble import PoissonEnsemble
from ..naming import build_hashed_id, format_fixed_decimal, number_token, to_path
from ..solves import SolveError
from ..universal import time_delay_pdf
from ._scattering import ReactionMatrixWorkspace, ScatteringWorkspace

type ComplexEigenvalues = np.ndarray[tuple[int], np.dtype[np.complexfloating]]
type ComplexHamiltonian = np.ndarray[tuple[int, int], np.dtype[np.complexfloating]]
type CouplingMatrix = np.ndarray[
    tuple[int, int], np.dtype[np.floating | np.complexfloating]
]
type TimeDelays = np.ndarray[tuple[int, int], np.dtype[np.floating]]
type MatrixFloatFunction = np.ndarray[tuple[int, int, int], np.dtype[np.complexfloating]]
type CompoundFields = list[attrs.Attribute[object]]
type CouplingInput = int | float | Sequence[int | float] | np.ndarray

BASIS_CHANNEL_MODEL = "basis-state"
KRAMERS_CHANNEL_MODEL = "kramers-paired"


def _default_basis_channel_model(compound: CompoundEnsemble) -> str:
    return (
        KRAMERS_CHANNEL_MODEL
        if compound._contact_dyson_index == 4 and compound.symmetry_preserving_contacts
        else BASIS_CHANNEL_MODEL
    )


NUMBER_OF_FREE_COMPLEX_FERMIONS_METADATA: dict[str, str | bool] = {
    "dir_name": "Nf",
    "latex_name": r"N_\text{f}",
    "omit_if_none": True,
}

COMPOUND_REGISTRY: dict[str, type[attrs.AttrsInstance]] = {}

FIELDS_ORGANIZED_BY_ORDER: list[str] = [
    "ensemble",
    "num_free_complex_fermions",
    "_num_open_channels",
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
    uniform_strength = math.sqrt(compound.ensemble.spectral_radius)
    couplings = np.full(compound.num_open_channels, uniform_strength, order="C")
    couplings.flags.writeable = False
    return couplings


def _convert_couplings_array(
    input: CouplingInput,
    compound: attrs.AttrsInstance,
) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    if not isinstance(compound, CompoundEnsemble):
        raise TypeError(f"Expected CompoundEnsemble instance, got {type(compound)}.")

    num_open_channels = compound.num_open_channels
    if isinstance(input, (int, float)):
        if input <= 0 or not np.isfinite(input):
            raise ValueError("Coupling strength must be a positive, finite scalar.")

        couplings = np.full(num_open_channels, float(input))
    else:
        couplings = np.asarray(input, copy=True, order="C", dtype=np.float64)

    return couplings


def _convert_num_open_channels(value: int | np.integer | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("`num_open_channels` must be an integer, not a boolean.")
    return operator.index(value)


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

    if not isinstance(source, dict):
        raise TypeError("`source` is not a CompoundEnsemble.")

    compound_dict = canonicalize_source_dict(source, registry=COMPOUND_REGISTRY)
    compound_type = cast(str, compound_dict["type"])
    parameters = cast(dict[str, object], compound_dict["parameters"])
    compound_factory = cast(
        Callable[..., CompoundEnsemble],
        COMPOUND_REGISTRY[to_key_of_registry(compound_type)],
    )
    compound = compound_factory(**parameters)

    if not isinstance(compound, target_compound):
        raise TypeError(
            f"Expected {target_compound.__name__}, got {type(compound).__name__}."
        )

    return compound


def _unstructure_hook_for_compound(compound: CompoundEnsemble) -> SourceDict:
    parameters = {
        name: RMT_CONVERTER.unstructure(value)
        for name, value in source_parameters(compound).items()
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
    num_free_complex_fermions: int | None = attrs.field(
        default=None,
        converter=attrs.converters.optional(int),
        validator=attrs.validators.optional(
            (
                attrs.validators.ge(0),
                _validate_num_free_complex_fermions,
            )
        ),
        metadata=NUMBER_OF_FREE_COMPLEX_FERMIONS_METADATA,
    )
    _num_open_channels: int | None = attrs.field(
        default=None,
        alias="num_open_channels",
        converter=_convert_num_open_channels,
        metadata={
            "dir_name": "Lambda",
            "latex_name": r"\Lambda",
            "omit_if_none": True,
        },
        repr=False,
    )
    couplings: np.ndarray[tuple[int], np.dtype[np.floating]] = attrs.field(
        default=attrs.Factory(_compute_default_couplings, takes_self=True),
        converter=attrs.Converter(_convert_couplings_array, takes_self=True),
        validator=_validate_couplings_array,
        repr=False,
    )
    symmetry_preserving_contacts: bool = attrs.field(
        default=True, validator=attrs.validators.instance_of(bool)
    )
    channel_model: str = attrs.field(
        default=attrs.Factory(_default_basis_channel_model, takes_self=True),
        validator=attrs.validators.in_((BASIS_CHANNEL_MODEL, KRAMERS_CHANNEL_MODEL)),
        metadata={"dir_name": "contacts"},
    )

    def __attrs_post_init__(self) -> None:
        if self.channel_model != _default_basis_channel_model(self):
            raise ValueError(
                "`channel_model` contradicts `symmetry_preserving_contacts`."
            )
        if self.channel_model == KRAMERS_CHANNEL_MODEL and (
            self.num_open_channels % 2
            or not np.array_equal(self.couplings[::2], self.couplings[1::2])
        ):
            raise ValueError(
                "Symmetry-preserving GSE contacts require an even channel count "
                "and equal strengths within adjacent Kramers pairs; set "
                "`symmetry_preserving_contacts=False` for basis-state contacts."
            )

    @property
    def physical_contacts(self) -> dict:
        return {
            "representation": "ordered-coordinate-columns",
            "unit": "sqrt(E)",
            "dimension": self.ensemble.dimension,
            "basis_rows": self._basis_contact_indices.tolist(),
            "amplitudes": self.couplings.tolist(),
            "dtype": self.couplings.dtype.str,
            "model": self.channel_model,
        }

    @property
    def _contact_dyson_index(self) -> int:
        if isinstance(self.ensemble, PoissonEnsemble):
            return self.ensemble.eigvec_ensemble.dyson_index
        return self.ensemble.dyson_index

    @cached_property
    def _basis_contact_indices(self) -> np.ndarray:
        indices = np.arange(self.num_open_channels)
        if self.channel_model == KRAMERS_CHANNEL_MODEL:
            indices = indices // 2 + (indices % 2) * (self.ensemble.dimension // 2)
        indices.flags.writeable = False
        return indices

    def opening_preserves_antiunitary(self) -> bool:
        """Test the actual fixed-basis opening, independently of its model label."""
        if self._contact_dyson_index != 4:
            return True  # The fixed-basis contacts are real in the GOE basis.
        opening = np.zeros(self.ensemble.dimension)
        opening[self._basis_contact_indices] = self.couplings**2
        scale = float(np.max(opening, initial=0.0))
        error = opening - np.roll(opening, self.ensemble.dimension // 2)
        tolerance = 128 * np.finfo(self.ensemble.real_dtype).eps
        return bool(np.all(np.abs(error) <= tolerance * scale))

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
        fermions = self.num_free_complex_fermions
        channels = self._num_open_channels
        if (fermions is None) == (channels is None):
            raise ValueError(
                "Provide exactly one of `num_free_complex_fermions` or "
                + "`num_open_channels`."
            )
        if fermions is not None:
            if not 0 <= fermions <= self.ensemble.num_majoranas // 2:
                raise ValueError(
                    "`num_free_complex_fermions` must be between zero and "
                    + f"{self.ensemble.num_majoranas // 2}, got {fermions}."
                )
            channels = math.comb(self.ensemble.num_majoranas // 2, fermions)
        assert channels is not None
        if not 1 <= channels <= self.ensemble.dimension:
            raise ValueError(
                "`num_open_channels` must be between 1 and the ensemble "
                + f"dimension {self.ensemble.dimension}, got {channels}."
            )
        return channels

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
    def channel_label(self) -> str:
        if self.num_free_complex_fermions is not None:
            return rf"$N_\mathrm{{f}}={self.num_free_complex_fermions}$"

        return rf"$\Lambda={self.num_open_channels}$"

    @property
    def latex_name(self) -> str:
        return self.ensemble.latex_name

    @property
    def token_name(self) -> str:
        return self.ensemble.token_name

    @property
    def to_latex(self) -> str:
        return self.format_latex()

    def format_latex(self, *, coupling_sweep: bool = False) -> str:
        """Describe the scattering ensemble, using its actual open-channel count."""
        alpha = self.coupling_alpha
        coupling = (
            r"\lambda"
            if coupling_sweep
            else r"-\infty"
            if alpha == -math.inf
            else format_fixed_decimal(alpha)
        )
        expression = (
            rf"$\Phi[{self.ensemble.to_latex.strip('$')}; "
            rf"{self.num_open_channels}, {coupling}]$"
        )
        if (
            not isinstance(self.ensemble, SachdevYeKitaevEnsemble)
            and self._contact_dyson_index == 4
            and not self.symmetry_preserving_contacts
        ):
            expression = expression.removesuffix("$") + r"\ (\mathrm{SPC\ off})$"
        return expression

    @property
    def source_path(self) -> Path:
        ensemble_path = self.ensemble.to_path
        root = Path(self.token_name) / Path(*ensemble_path.parts[1:])
        return to_path(self, root=root)

    @property
    def coupling_alpha(self) -> float:
        maximum = float(np.max(self.couplings))
        if maximum == 0:
            return -math.inf

        coupling_exponent = (
            2 * math.log10(maximum)
            + math.log10(float(np.mean((self.couplings / maximum) ** 2)))
            - math.log10(self.ensemble.spectral_radius)
        )
        return 0.0 if abs(coupling_exponent) <= 1e-12 else coupling_exponent

    @property
    def to_path(self) -> Path:
        couplings_equal_first = cast(
            np.ndarray[tuple[int], np.dtype[np.bool_]],
            self.couplings == self.couplings[0],
        )
        if not np.all(couplings_equal_first):
            return self.source_path / f"couplingsID_{build_hashed_id(self.couplings)}"

        return self.source_path / f"alpha_{number_token(self.coupling_alpha)}"

    def generate_effective_hamiltonian(self, *, index: int) -> ComplexHamiltonian:
        return next(self.effective_hamiltonian_stream((index,)))

    def effective_hamiltonian_stream(
        self, indices: Sequence[int], *, observe: Callable[[Draw], None] | None = None
    ) -> Iterator[ComplexHamiltonian]:
        for hamiltonian in self.ensemble.matrix_stream(
            indices, observe=observe, use_complex_dtype=True
        ):
            self._add_width_matrix(cast(ComplexHermitianMatrix, hamiltonian))
            yield cast(ComplexHamiltonian, hamiltonian)

    def resonances_stream(
        self, indices: Sequence[int], *, observe: Callable[[Draw], None] | None = None
    ) -> Iterator[ComplexEigenvalues]:
        lapack_geev = self._pick_lapack_geev(use_complex_dtype=True)

        indices = tuple(draw_index(index) for index in indices)
        matrices = self.effective_hamiltonian_stream(indices, observe=observe)
        for index, effective_hamiltonian in zip(indices, matrices, strict=True):
            resonances, _, _, status = cast(
                tuple[ComplexEigenvalues, object, object, int],
                lapack_geev(
                    effective_hamiltonian, compute_vl=0, compute_vr=0, overwrite_a=True
                ),
            )
            if type(status) is not int:
                raise SolveError(index, "missing geev status", None)
            if status != 0:
                raise SolveError(index, "geev", status)
            if resonances.shape != (self.ensemble.dimension,):
                raise SolveError(index, "geev shape", status)
            if resonances.dtype != self.ensemble.complex_dtype:
                raise SolveError(index, "geev precision", status)
            if not np.isfinite(resonances).all():
                raise SolveError(index, "nonfinite resonances", status)
            yield resonances

    def resonance_real_parts_stream(
        self, indices: Sequence[int], *, observe: Callable[[Draw], None] | None = None
    ) -> Iterator[RealEigenvalues]:
        for resonances in self.resonances_stream(indices=indices, observe=observe):
            yield np.real(resonances)

    def partial_widths_stream(
        self,
        indices: Sequence[int],
        *,
        observe: Callable[[Draw], None] | None = None,
    ) -> Iterator[np.ndarray[tuple[int, int], np.dtype[np.floating]]]:
        for _, eigenvectors in self.ensemble.eigsys_stream(
            indices=indices, observe=observe
        ):
            rotated_coupling_matrix, rotated_conjugated_coupling_matrix = (
                self._rotate_coupling_matrix_by_eigvecs(eigenvectors)
            )
            rotated_coupling_matrix *= rotated_conjugated_coupling_matrix

            yield np.real(rotated_coupling_matrix)

    def reaction_matrix_stream(
        self,
        indices: Sequence[int],
        *,
        observe: Callable[[Draw], None] | None = None,
        energies: np.ndarray[tuple[int], np.dtype[np.floating | np.complexfloating]],
    ) -> Iterator[tuple[MatrixFloatFunction, RealEigenvalues]]:
        workspace = ReactionMatrixWorkspace(
            (energies.size, self.num_open_channels, self.num_open_channels),
            self.ensemble.dimension,
            self.ensemble.complex_dtype,
            complex_energies=np.iscomplexobj(energies),
        )

        for eigenvalues, eigenvectors in self.ensemble.eigsys_stream(
            indices=indices, observe=observe
        ):
            rotated_coupling_matrix, rotated_conjugated_coupling_matrix = (
                self._rotate_coupling_matrix_by_eigvecs(eigenvectors)
            )

            yield (
                workspace.evaluate(
                    energies,
                    eigenvalues,
                    rotated_coupling_matrix,
                    rotated_conjugated_coupling_matrix,
                ),
                eigenvalues,
            )

    def reaction_matrix_pair_stream(
        self,
        indices: Sequence[int],
        *,
        observe: Callable[[Draw], None] | None = None,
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

        for eigenvalues, eigenvectors in self.ensemble.eigsys_stream(
            indices=indices, observe=observe
        ):
            rotated_coupling_matrix, rotated_conjugated_coupling_matrix = (
                self._rotate_coupling_matrix_by_eigvecs(eigenvectors)
            )

            _ = np.subtract(energies[:, None], eigenvalues[None, :], out=resolvent)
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

            yield reaction_matrix, reaction_matrix_2, eigenvalues

    def scattering_matrix_stream(
        self,
        indices: Sequence[int],
        *,
        observe: Callable[[Draw], None] | None = None,
        energies: np.ndarray[tuple[int], np.dtype[np.floating | np.complexfloating]],
    ) -> Iterator[tuple[MatrixFloatFunction, RealEigenvalues]]:
        workspace = ScatteringWorkspace(
            (energies.size, self.num_open_channels, self.num_open_channels),
            self.ensemble.complex_dtype,
        )
        for reaction_matrix, eigenvalues in self.reaction_matrix_stream(
            indices, energies=energies, observe=observe
        ):
            yield workspace.scattering(reaction_matrix), eigenvalues

    def wigner_smith_matrix_stream(
        self,
        indices: Sequence[int],
        *,
        observe: Callable[[Draw], None] | None = None,
        energies: np.ndarray[tuple[int], np.dtype[np.floating]],
    ) -> Iterator[tuple[MatrixFloatFunction, RealEigenvalues]]:
        workspace = ScatteringWorkspace(
            (energies.size, self.num_open_channels, self.num_open_channels),
            self.ensemble.complex_dtype,
            delay=True,
        )
        for reaction, reaction_2, eigenvalues in self.reaction_matrix_pair_stream(
            indices, energies=energies, observe=observe
        ):
            yield workspace.wigner_smith(reaction, reaction_2), eigenvalues

    def time_delays_stream(
        self,
        indices: Sequence[int],
        *,
        observe: Callable[[Draw], None] | None = None,
        energies: np.ndarray[tuple[int], np.dtype[np.floating]],
    ) -> Iterator[tuple[TimeDelays, RealEigenvalues]]:
        for delay_matrix, eigenvalues in self.wigner_smith_matrix_stream(
            indices, energies=energies, observe=observe
        ):
            delays = np.linalg.eigvalsh(delay_matrix)
            if not np.isfinite(delays).all() or np.any(np.diff(delays, axis=-1) < 0):
                raise np.linalg.LinAlgError("Invalid delay spectrum")
            yield delays, eigenvalues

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

    def _add_width_matrix(self, hamiltonian: ComplexHermitianMatrix) -> None:
        diag_indices = (self._basis_contact_indices, self._basis_contact_indices)
        hamiltonian[diag_indices] -= 0.5j * (self.couplings**2)

    def _rotate_coupling_matrix_by_eigvecs(
        self,
        eigvecs: OrthogonalMatrix | UnitaryMatrix,
    ) -> tuple[CouplingMatrix, CouplingMatrix]:
        rotated_coupling_matrix = eigvecs[self._basis_contact_indices, :].T.conj()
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
