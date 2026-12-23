import math
from itertools import chain, combinations, islice
from typing import cast, override

import numpy as np
from scipy import sparse

from ..compounds import CompoundEnsemble, SYKCompoundEnsemble
from ..compounds.fermionic_compound import FermionicCompoundEnsemble
from ..ensembles.many_body_ensemble import ManyBodyEnsemble
from ..ensembles.poisson_ensemble import PoissonEnsemble
from ..ensembles.syk_model import SachdevYeKitaevEnsemble
from ..ensembles.wigner_dyson_ensemble import WignerDysonEnsemble

type ComplexArray = np.ndarray[tuple[int, ...], np.dtype[np.complexfloating]]
type RealArray = np.ndarray[tuple[int, ...], np.dtype[np.floating]]
type IntArray = np.ndarray[tuple[int, ...], np.dtype[np.integer]]
type BoolArray = np.ndarray[tuple[int, ...], np.dtype[np.bool_]]

MAX_PREPARED_UNKNOWNS: int = 128


def _poisson_action(frame, dimension, total, matrix, transposed, dual):
    match frame:
        case "GOE":
            return (total + matrix + transposed) / (3 * (dimension + 2))
        case "GUE":
            return (total + matrix) / (3 * (dimension + 1))
        case "GSE":
            if dimension == 2:
                return matrix / 3
            return (total + matrix + (matrix - dual)) / (3 * (dimension + 1))
        case _:
            raise ValueError("Poisson closure requires a GOE, GUE or GSE frame")


def _gaussian_action(family, dimension, total, transposed, dual):
    match family:
        case "GOE":
            numerator = total + transposed
        case "GUE":
            numerator = total + np.zeros_like(transposed)
        case "GSE":
            numerator = total - dual
        case "BdGC":
            numerator = total + dual
        case "BdGD":
            numerator = total - transposed
        case _:
            raise ValueError("Unknown Gaussian generator")
    return numerator / (4 * dimension)


def covariance(ensemble: ManyBodyEnsemble, matrix: np.ndarray) -> np.ndarray:
    dimension = ensemble.dimension
    matrix = np.asarray(matrix, dtype=complex)
    if matrix.shape != (dimension, dimension) or not np.isfinite(matrix).all():
        raise ValueError("Expected a finite matrix in the Hamiltonian basis")
    if isinstance(ensemble, SachdevYeKitaevEnsemble):
        return CliffordCovariance(ensemble).dense(matrix)
    total = matrix.trace() * np.eye(dimension)
    half = dimension // 2
    signs = np.where(np.arange(dimension) < half, -1, 1)
    dual = signs[:, None] * np.roll(matrix.T, (half, half), axis=(0, 1)) * signs
    if isinstance(ensemble, PoissonEnsemble):
        return _poisson_action(
            ensemble.eigvec_ensemble_flag.upper(),
            dimension,
            total,
            matrix,
            matrix.T,
            dual,
        )
    return _gaussian_action(ensemble.initialism, dimension, total, matrix.T, dual)


def majorana_masks(
    num_complex_fermions: int, *, real_basis: bool
) -> list[tuple[int, int]]:
    masks: list[tuple[int, int]] = []
    for bit in range(num_complex_fermions):
        shift = (1 << num_complex_fermions) - (1 << bit)
        masks.extend(((shift, (1 << (bit - 1)) if bit else 0), (shift, 1 << bit)))
    if real_basis:
        px, pz = 0, 0
        for x, z in masks[::2]:
            px, pz = px ^ x, pz ^ z
        masks = [
            (x ^ px, z ^ pz)
            if ((x & pz).bit_count() + (z & px).bit_count()) % 2
            else (x, z)
            for x, z in masks
        ]
    return masks


def coupling_matrix(compound: CompoundEnsemble) -> sparse.csc_array:
    if isinstance(compound, FermionicCompoundEnsemble):
        return sparse.csc_array(compound.conjugated_coupling_matrix.conj().T)
    return sparse.csc_array(
        (
            compound.couplings,
            (
                compound._basis_contact_indices,
                np.arange(compound.num_open_channels),
            ),
        ),
        shape=(compound.ensemble.dimension, compound.num_open_channels),
    )


def walsh(values: ComplexArray) -> ComplexArray:
    result = values.copy()
    length = result.shape[-1]
    width = 1
    while width < length:
        pairs = result.reshape(*result.shape[:-1], -1, 2, width)
        left, right = pairs[..., 0, :].copy(), pairs[..., 1, :].copy()
        pairs[..., 0, :] = left + right
        pairs[..., 1, :] = left - right
        width *= 2
    return result


class CliffordCovariance:
    ensemble: SachdevYeKitaevEnsemble
    dimension: int
    offset: int
    length: int
    eigenvalues: RealArray
    masks: list[tuple[int, int]]

    def __init__(
        self, ensemble: SachdevYeKitaevEnsemble, *, canonical_basis: bool = False
    ):
        self.ensemble = ensemble
        self.dimension = ensemble.dimension
        num_complex_fermions = ensemble.num_majoranas // 2
        self.offset = (
            self.dimension
            if ensemble.is_even_parity == bool(num_complex_fermions % 2)
            else 0
        )
        self.length = 2 * self.dimension
        self.masks = majorana_masks(
            num_complex_fermions,
            real_basis=ensemble.dyson_index == 1 and not canonical_basis,
        )
        num_majoranas, q = ensemble.num_majoranas, ensemble.q
        self.eigenvalues = (
            np.array(
                [
                    sum(
                        (-1) ** j * math.comb(h, j) * math.comb(num_majoranas - h, q - j)
                        for j in range(max(0, q - num_majoranas + h), min(h, q) + 1)
                    )
                    for h in range(num_majoranas + 1)
                ]
            )
            * (ensemble.std_dev / ensemble.spectral_radius) ** 2
        )
        self._multipliers: dict[int, RealArray] = {}

    def multiplier(self, band: int) -> RealArray:
        if band not in self._multipliers:
            modes = np.arange(self.length, dtype=np.uint64)
            majorana_degrees = np.zeros(self.length, dtype=np.int64)
            for x_mask, z_mask in self.masks:
                majorana_degrees += (
                    np.bitwise_count(modes & x_mask) + (band & z_mask).bit_count()
                ) % 2
            self._multipliers[band] = self.eigenvalues[majorana_degrees]
        return self._multipliers[band]

    def band(self, values: ComplexArray, mask: int) -> ComplexArray:
        embedded = np.zeros(self.length, dtype=np.complex128)
        embedded[self.offset : self.offset + self.dimension] = values
        transformed = walsh(walsh(embedded) * self.multiplier(mask)) / self.length
        return transformed[self.offset : self.offset + self.dimension]

    def dense(self, matrix: ComplexArray) -> ComplexArray:
        rows = np.arange(self.dimension)
        output = np.empty_like(matrix)
        for mask in range(self.dimension):
            output[rows, rows ^ mask] = self.band(matrix[rows, rows ^ mask], mask)
        return output


class ApertureAlgebra:
    ensemble: ManyBodyEnsemble
    dimension: int
    v: sparse.csc_array
    clifford: CliffordCovariance | None
    identity: ComplexArray
    aperture: ComplexArray
    weights: RealArray
    blocks: IntArray
    variance: float
    backend: str

    def __init__(self, compound: CompoundEnsemble, *, reduce_sectors: bool = True):
        self._covariance_operator: ComplexArray | None = None
        self._contraction_operator: ComplexArray | None = None
        self._sparse_contraction: sparse.csr_array | None = None
        self.ensemble = ensemble = compound.ensemble
        self.dimension = dimension = ensemble.dimension
        self.v = coupling_matrix(compound) / math.sqrt(ensemble.spectral_radius)
        aperture = sparse.csr_array(self.v @ self.v.conj().T / 2)
        aperture.eliminate_zeros()
        self.clifford = (
            CliffordCovariance(ensemble)
            if isinstance(ensemble, SachdevYeKitaevEnsemble)
            else None
        )
        self.sector_kernel: RealArray | None = None
        self.sector_rows: IntArray | None = None
        self.blocks = np.arange(dimension)[:, None]
        if (
            reduce_sectors
            and isinstance(ensemble, SachdevYeKitaevEnsemble)
            and ensemble.dyson_index != 1
            and ensemble.dyson_index != 4
            and np.all(cast(BoolArray, compound.couplings == compound.couplings[0]))
        ):
            number = np.zeros(2 * dimension)
            for a, c in zip(
                ensemble.majorana_fermion_basis.complex_fermions[0],
                ensemble.majorana_fermion_basis.complex_fermions[1],
                strict=True,
            ):
                number += cast(ComplexArray, (c @ a).diagonal()).real
            offset = cast(CliffordCovariance, self.clifford).offset
            numbers = np.rint(number[offset : offset + dimension]).astype(int)
            sectors, labels = cast(
                tuple[IntArray, IntArray], np.unique(numbers, return_inverse=True)
            )
            sector_list = cast(list[int], sectors.tolist())
            diagonal = cast(ComplexArray, aperture.diagonal())
            if aperture.nnz == np.count_nonzero(diagonal) and all(
                np.ptp(diagonal[labels == j]) == 0 for j in range(len(sectors))
            ):
                self.sector_rows = labels
                self.weights = np.bincount(labels) / dimension
                self.identity = np.ones(len(sectors), dtype=np.complex128)
                self.aperture = np.array(
                    [diagonal[labels == j][0] for j in range(len(sectors))],
                    dtype=np.complex128,
                )
                n, q = ensemble.num_majoranas // 2, ensemble.q
                kernel = np.zeros((len(sectors), len(sectors)))
                for i, k in enumerate(sector_list):
                    for r in range(q % 2, min(q, n) + 1, 2):
                        paired = (q - r) // 2
                        if paired > n - r:
                            continue
                        for j in range(max(0, r - n + k), min(k, r) + 1):
                            target = k + r - 2 * j
                            if target in sector_list:
                                column = sector_list.index(target)
                                kernel[i, column] += (
                                    2**r
                                    * math.comb(n - r, paired)
                                    * math.comb(k, j)
                                    * math.comb(n - k, r - j)
                                )
                self.sector_kernel = (
                    kernel * (ensemble.std_dev / ensemble.spectral_radius) ** 2
                )
                self.variance = float(np.sum(cast(RealArray, self.sector_kernel[0])))
                self.backend = "fermion-number"
                self._prepare_operators()
                return

        coo = aperture.tocoo()
        span = {0}
        for mask in cast(
            list[int],
            np.unique(cast(IntArray, coo.row) ^ cast(IntArray, coo.col)).tolist(),
        ):
            span |= {value ^ mask for value in tuple(span)}
        masks = np.array(sorted(span), dtype=int)
        representatives = [i for i in range(dimension) if i == min(i ^ masks)]
        self.blocks = np.bitwise_xor(
            np.array(representatives, dtype=np.int64)[:, None], masks[None, :]
        )
        self.identity = (
            np.broadcast_to(
                np.eye(len(masks)), (len(representatives), len(masks), len(masks))
            )
            .astype(complex)
            .copy()
        )
        aperture_rows, aperture_cols = np.broadcast_arrays(
            self.blocks[:, :, None], self.blocks[:, None, :]
        )
        self.aperture = np.asarray(
            aperture[aperture_rows.ravel(), aperture_cols.ravel()], dtype=np.complex128
        ).reshape(self.identity.shape)
        self.weights = np.array([1.0])
        self.variance = float(self.trace(self.covariance(self.identity)).real)
        self.backend = "clifford-blocks" if self.clifford else "diagonal"
        self._prepare_operators()

    def covariance(self, matrix: ComplexArray) -> ComplexArray:
        if self._covariance_operator is not None:
            return (self._covariance_operator @ matrix.ravel()).reshape(matrix.shape)
        return self._apply_covariance(matrix)

    def inverse(self, matrix: ComplexArray) -> ComplexArray:
        return 1 / matrix if self.sector_kernel is not None else np.linalg.inv(matrix)

    def trace(self, matrix: ComplexArray) -> complex:
        if self.sector_kernel is not None:
            return complex(self.weights @ matrix)
        diagonal = cast(ComplexArray, np.trace(matrix, axis1=-2, axis2=-1))
        return complex(cast(np.complexfloating, diagonal.sum())) / self.dimension

    def contraction(self, matrix: ComplexArray) -> ComplexArray:
        if self._contraction_operator is not None:
            return self._contraction_operator @ matrix.ravel()
        return self._apply_contraction(matrix)

    def retarded(self, matrix: ComplexArray, tolerance: float = 1e-9) -> bool:
        if self.sector_kernel is not None:
            return bool(np.all(matrix.imag < tolerance))
        imaginary = (matrix - matrix.conj().swapaxes(-1, -2)) / (2j)
        return bool(np.all(np.linalg.eigvalsh(imaginary) < tolerance))

    def _prepare_operators(self) -> None:
        size = self.identity.size
        if size > MAX_PREPARED_UNKNOWNS:
            return
        covariance = (
            np.empty((size, size), dtype=np.complex128)
            if self.clifford is not None and self.sector_kernel is None
            else None
        )
        contraction = np.empty((self.v.shape[1], size), dtype=np.complex128)
        basis = np.zeros_like(self.identity)
        for column in range(size):
            basis.flat[column] = 1
            if covariance is not None:
                covariance[:, column] = self._apply_covariance(basis).ravel()
            contraction[:, column] = self._apply_contraction(basis)
            basis.flat[column] = 0
        self._covariance_operator = covariance
        self._contraction_operator = contraction

    def _apply_covariance(self, matrix: ComplexArray) -> ComplexArray:
        if self.sector_kernel is not None:
            return self.sector_kernel @ matrix
        if self.clifford is not None:
            result = np.empty_like(matrix)
            rows = np.arange(self.dimension)
            for column in range(self.blocks.shape[1]):
                mask = int(cast(np.integer, self.blocks[0, column])) ^ int(
                    cast(np.integer, self.blocks[0, 0])
                )
                local = np.arange(self.blocks.shape[1]) ^ column

                band = np.empty(self.dimension, dtype=np.complex128)
                band[self.blocks] = matrix[:, np.arange(len(local)), local]
                mapped = self.clifford.band(band[rows], mask)
                result[:, np.arange(len(local)), local] = mapped[self.blocks]
            return result
        values: ComplexArray = matrix[:, 0, 0]
        total = complex(cast(np.complexfloating, values.sum()))
        ensemble = self.ensemble
        partner = np.roll(values, self.dimension // 2)
        if isinstance(ensemble, PoissonEnsemble):
            mapped = _poisson_action(
                ensemble.eigvec_ensemble_flag.upper(),
                self.dimension,
                total,
                values,
                values,
                partner,
            )
        else:
            mapped = _gaussian_action(
                ensemble.initialism, self.dimension, total, values, partner
            )
        return mapped[:, None, None]

    def _apply_contraction(self, matrix: ComplexArray) -> ComplexArray:
        if self._sparse_contraction is not None:
            return np.asarray(self._sparse_contraction @ matrix.ravel())
        channel_rows: list[int] = []
        columns: list[int] = []
        coefficients: list[complex] = []
        inverse_blocks = np.empty((self.dimension, 2), dtype=int)
        inverse_blocks[self.blocks] = np.stack(
            np.broadcast_arrays(
                np.arange(len(self.blocks))[:, None],
                np.arange(self.blocks.shape[1])[None, :],
            ),
            axis=-1,
        )
        for channel in range(self.v.shape[1]):
            start = int(cast(np.integer, self.v.indptr[channel]))
            end = int(cast(np.integer, self.v.indptr[channel + 1]))
            rows = cast(IntArray, self.v.indices[start:end])
            values = cast(ComplexArray, self.v.data[start:end])
            if self.sector_rows is not None:
                for row, value in zip(rows, values, strict=True):
                    channel_rows.append(channel)
                    columns.append(int(self.sector_rows[row]))
                    coefficients.append(abs(value) ** 2)
            else:
                locations = inverse_blocks[rows]
                for i, (block, local) in enumerate(
                    cast(list[list[int]], locations.tolist())
                ):
                    width = self.blocks.shape[1]
                    for j in np.flatnonzero(locations[:, 0] == block):
                        channel_rows.append(channel)
                        columns.append(
                            (block * width + local) * width + int(locations[j, 1])
                        )
                        coefficients.append(values[i].conjugate() * values[j])
        self._sparse_contraction = sparse.csr_array(
            (coefficients, (channel_rows, columns)),
            shape=(self.v.shape[1], self.identity.size),
            dtype=np.complex128,
        )
        return np.asarray(self._sparse_contraction @ matrix.ravel())


class _ApertureEigenbasis:
    """Unitary coordinates within the existing inverse-closed SYK blocks.

    Contract channels in these coordinates directly: rotating a strongly opened
    resolvent back first would subtract nearly equal closed-direction entries.
    """

    def __init__(self, algebra: ApertureAlgebra):
        self._algebra = algebra
        self.identity = algebra.identity
        self.variance = algebra.variance
        self.backend = algebra.backend
        values, self._basis = np.linalg.eigh(algebra.aperture)
        # VV*/2 is positive semidefinite; eigh may round a null eigenvalue below zero.
        values = np.maximum(values, 0.0)
        self._adjoint = self._basis.conj().swapaxes(-2, -1)
        self.aperture = self.identity * values[..., None, :]

        width = algebra.blocks.shape[1]
        locations = np.empty((algebra.dimension, 2), dtype=np.int64)
        locations[algebra.blocks] = np.stack(
            np.broadcast_arrays(
                np.arange(len(algebra.blocks))[:, None], np.arange(width)
            ),
            axis=-1,
        )
        channel_rows: list[int] = []
        columns: list[int] = []
        coefficients: list[complex] = []
        for channel in range(algebra.v.shape[1]):
            start, stop = algebra.v.indptr[channel : channel + 2]
            positions = locations[algebra.v.indices[start:stop]]
            coupling = algebra.v.data[start:stop]
            for block in np.unique(positions[:, 0]):
                selected = positions[:, 0] == block
                vector = np.zeros(width, dtype=np.complex128)
                vector[positions[selected, 1]] = coupling[selected]
                rotated = self._adjoint[block] @ vector
                weights = rotated.conj()[:, None] * rotated[None, :]
                left, right = np.nonzero(weights)
                channel_rows.extend([channel] * len(left))
                columns.extend(((block * width + left) * width + right).tolist())
                coefficients.extend(weights[left, right].tolist())
        self._contraction = sparse.csr_array(
            (coefficients, (channel_rows, columns)),
            shape=(algebra.v.shape[1], self.identity.size),
            dtype=np.complex128,
        )

    def to_original(self, matrix: ComplexArray) -> ComplexArray:
        return self._basis @ matrix @ self._adjoint

    def from_original(self, matrix: ComplexArray) -> ComplexArray:
        return self._adjoint @ matrix @ self._basis

    def covariance(self, matrix: ComplexArray) -> ComplexArray:
        return self.from_original(self._algebra.covariance(self.to_original(matrix)))

    def inverse(self, matrix: ComplexArray) -> ComplexArray:
        return np.linalg.inv(matrix)

    def trace(self, matrix: ComplexArray) -> complex:
        return self._algebra.trace(matrix)

    def contraction(self, matrix: ComplexArray) -> ComplexArray:
        return np.asarray(self._contraction @ matrix.ravel())

    def retarded(self, matrix: ComplexArray, tolerance: float = 1e-9) -> bool:
        return self._algebra.retarded(matrix, tolerance)


class DiagonalAperture:
    def __init__(
        self,
        compound: CompoundEnsemble,
        aperture: RealArray,
        weights: RealArray,
        channels: IntArray,
        backend: str,
    ):
        self.identity = np.ones(len(aperture), dtype=np.complex128)
        self.aperture = np.asarray(aperture, dtype=np.complex128)
        self.weights = weights
        self.channels = channels
        self.strengths = (
            compound.couplings / math.sqrt(compound.ensemble.spectral_radius)
        ) ** 2
        self.backend = backend
        self.variance = 0.0
        self.kernel: RealArray | None = None
        self.clifford: CliffordCovariance | None = None
        self.frame = ""
        self.partners = np.arange(len(aperture))
        self.dimension = compound.ensemble.dimension

    def inverse(self, matrix: ComplexArray) -> ComplexArray:
        return 1 / matrix

    def trace(self, matrix: ComplexArray) -> complex:
        return complex(self.weights @ matrix)

    def contraction(self, matrix: ComplexArray) -> ComplexArray:
        return self.strengths * matrix[self.channels]

    def covariance(self, matrix: ComplexArray) -> ComplexArray:
        if self.kernel is not None:
            return self.kernel @ matrix
        if self.clifford is not None:
            return self.clifford.band(matrix, 0)
        return _poisson_action(
            self.frame,
            self.dimension,
            self.dimension * self.trace(matrix),
            matrix,
            matrix,
            matrix[self.partners],
        )

    def retarded(self, matrix: ComplexArray, tolerance: float = 1e-9) -> bool:
        return bool(np.all(matrix.imag < tolerance))


def _groups(compound: CompoundEnsemble, *, paired: bool):
    dimension = compound.ensemble.dimension
    strengths = (
        compound.couplings / math.sqrt(compound.ensemble.spectral_radius)
    ) ** 2 / 2
    if not np.isfinite(strengths).all():
        raise ValueError("Aperture strengths must be finite after scaling.")
    contacts = compound._basis_contact_indices
    rows = dict(zip(contacts.tolist(), strengths.tolist(), strict=True))
    if paired:
        half = dimension // 2
        for row in contacts.tolist():
            rows.setdefault((row + half) % dimension, 0.0)
    keys = {
        row: (value, rows[(row + dimension // 2) % dimension] if paired else 0.0)
        for row, value in rows.items()
    }
    counts = {}
    if len(rows) < dimension:
        counts[0.0, 0.0] = dimension - len(rows)
    for key in keys.values():
        counts[key] = counts.get(key, 0) + 1
    groups = sorted(counts)
    lookup = {key: index for index, key in enumerate(groups)}
    partners = np.array(
        [
            lookup[other, own] if paired else index
            for index, (own, other) in enumerate(groups)
        ],
        dtype=int,
    )
    return (
        np.array([key[0] for key in groups]),
        np.array([counts[key] / dimension for key in groups]),
        np.array([lookup[keys[row]] for row in contacts], dtype=int),
        partners,
    )


class GaussianAperture(DiagonalAperture):
    def __init__(self, compound: CompoundEnsemble):
        family = compound.ensemble.initialism
        aperture, weights, channels, partners = _groups(
            compound, paired=family in ("GSE", "BdGC")
        )
        super().__init__(compound, aperture, weights, channels, "gaussian-finite-opening")
        self.partners = partners
        self.correction = {"GOE": 1, "GSE": -1, "BdGC": 1, "BdGD": -1}.get(family, 0)
        self.variance = (1 + self.correction / self.dimension) / 4

    @override
    def covariance(self, matrix: ComplexArray) -> ComplexArray:
        if self.correction < 0:
            weighted = self.weights * matrix
            prefix = np.r_[0j, np.cumsum(weighted)]
            suffix = np.r_[np.cumsum(weighted[::-1])[::-1], 0j]
            partners = self.partners
            return (
                prefix[partners]
                + suffix[partners + 1]
                + (self.weights[partners] - 1 / self.dimension) * matrix[partners]
            ) / 4
        return (
            self.trace(matrix) + self.correction * matrix[self.partners] / self.dimension
        ) / 4 + np.zeros_like(matrix)


def _sector_aperture(compound: CompoundEnsemble) -> DiagonalAperture | None:
    ensemble = cast(SachdevYeKitaevEnsemble, compound.ensemble)
    n, q = ensemble.num_majoranas // 2, ensemble.q
    sectors = list(range(0 if ensemble.is_even_parity else 1, n + 1, 2))
    counts = np.array([math.comb(n, j) for j in sectors])
    aperture = np.zeros(len(sectors))
    channels = np.empty(compound.num_open_channels, dtype=int)
    position = 0
    for index, (j, count) in enumerate(zip(sectors, counts, strict=True)):
        selected = (
            (int(count) if j == compound.num_free_complex_fermions else 0)
            if compound.num_free_complex_fermions is not None
            else min(int(count), compound.num_open_channels - position)
        )
        values = compound.couplings[position : position + selected]
        if selected and np.any(values):
            if selected != count or not np.all(values == values[0]):
                return None
            aperture[index] = (values[0] / math.sqrt(ensemble.spectral_radius)) ** 2 / 2
        channels[position : position + selected] = index
        position += selected
    kernel = np.zeros((len(sectors), len(sectors)))
    for i, j in enumerate(sectors):
        for r in range(0, min(q, n) + 1, 2):
            paired = (q - r) // 2
            if paired > n - r:
                continue
            for h in range(max(0, r - n + j), min(j, r) + 1):
                target = j + r - 2 * h
                kernel[i, sectors.index(target)] += (
                    2**r
                    * math.comb(n - r, paired)
                    * math.comb(j, h)
                    * math.comb(n - j, r - h)
                )
    result = DiagonalAperture(
        compound, aperture, counts / ensemble.dimension, channels, "fermion-number"
    )
    result.kernel = kernel * (ensemble.std_dev / ensemble.spectral_radius) ** 2
    result.variance = float(result.kernel[0].sum())
    return result


def prepare_aperture(
    compound: CompoundEnsemble, *, reduce_sectors: bool = True
) -> ApertureAlgebra | DiagonalAperture:
    ensemble = compound.ensemble
    if isinstance(ensemble, WignerDysonEnsemble) and reduce_sectors:
        return GaussianAperture(compound)
    if not reduce_sectors:
        return ApertureAlgebra(compound, reduce_sectors=False)
    if isinstance(ensemble, PoissonEnsemble):
        frame = ensemble.eigvec_ensemble_flag.upper()
        if frame not in ("GOE", "GUE", "GSE"):
            raise ValueError("Poisson closure requires a GOE, GUE or GSE frame")
        aperture, weights, channels, partners = _groups(compound, paired=frame == "GSE")
        result = DiagonalAperture(compound, aperture, weights, channels, "poisson-groups")
        result.frame = frame
        result.partners = partners
        result.variance = 1 / 3
        return result
    if isinstance(ensemble, SachdevYeKitaevEnsemble):
        if (
            isinstance(compound, SYKCompoundEnsemble)
            and compound.symmetry_preserving_contacts
            and ensemble.dyson_index in (1, 4)
        ):
            return ApertureAlgebra(compound, reduce_sectors=False)
        fermion_number = compound.num_free_complex_fermions
        if fermion_number is not None and ensemble.is_even_parity != (
            fermion_number % 2 == 0
        ):
            raise ValueError(
                "SYK model and `num_free_complex_fermions` must share parity."
            )
        sector = _sector_aperture(compound)
        if sector is not None:
            return sector
        num_complex_fermions = ensemble.num_majoranas // 2
        clifford = CliffordCovariance(ensemble, canonical_basis=True)
        occupations = (
            combinations(range(num_complex_fermions), fermion_number)
            if fermion_number is not None
            else chain.from_iterable(
                combinations(range(num_complex_fermions), j)
                for j in range(
                    0 if ensemble.is_even_parity else 1, num_complex_fermions + 1, 2
                )
            )
        )
        vacuum = sum(1 << bit for bit in range(0, num_complex_fermions, 2))
        rows: list[int] = []
        for occupation in islice(occupations, compound.num_open_channels):
            row = vacuum
            for bit in occupation:
                row ^= (1 << num_complex_fermions) - (1 << bit)
            rows.append(row - clifford.offset)
        channels = np.asarray(rows, dtype=int)
        aperture = np.zeros(ensemble.dimension)
        aperture[channels] = (
            compound.couplings / math.sqrt(ensemble.spectral_radius)
        ) ** 2 / 2
        result = DiagonalAperture(
            compound,
            aperture,
            np.full(ensemble.dimension, 1 / ensemble.dimension),
            channels,
            "fock-diagonal",
        )
        result.clifford = clifford
        result.variance = (ensemble.std_dev / ensemble.spectral_radius) ** 2 * math.comb(
            ensemble.num_majoranas, ensemble.q
        )
        return result
    return ApertureAlgebra(compound, reduce_sectors=False)
