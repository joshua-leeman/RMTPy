import math
import unittest
from functools import reduce
from hashlib import sha256
from itertools import combinations
from unittest.mock import patch

import attrs
import numpy as np

from rmtpy import draws, solves
from rmtpy.ensembles import GOE, GSE, GUE, SYK, BdGC, BdGD, Poisson

GOE_BYTES = (
    b'{"basis":"canonical","dimension":{"u64":"8"},'
    b'"distribution":"normal-sigma=R/(2sqrt(D))-diagonal-factor=sqrt(2)",'
    b'"energy_unit":"E","format_version":{"u64":"1"},"frame":null,'
    b'"generator":"SeedSequence-pool4-PCG64DXSM","law":"GOE",'
    b'"multiplicity":{"u64":"1"},"num_majoranas":{"u64":"8"},'
    b'"ordering":"column-diagonal-lower-real",'
    b'"precision":"float64","radius":{"f64":"0000000000002040"},'
    b'"sampler_version":{"u64":"1"},"sector":"single-parity","transform_version":{"u64":"1"}}'
)


def reference_key(record, seed, stream, index, component):
    packed = (
        bytes([1, 0, 0, 0])
        + seed.to_bytes(16, "little")
        + stream.to_bytes(16, "little")
        + sha256(record).digest()
        + index.to_bytes(8, "little")
        + component.to_bytes(4, "little")
    )
    return tuple(int.from_bytes(packed[i : i + 4], "little") for i in range(0, 80, 4))


def independent_generator(words):
    seed = np.random.SeedSequence(words, spawn_key=(), pool_size=4)
    return np.random.Generator(np.random.PCG64DXSM(seed))


def reference_goe(index, seed=231, stream=0):
    normal = independent_generator(
        reference_key(GOE_BYTES, seed, stream, index, 1)
    ).standard_normal
    H = np.zeros((8, 8))
    sigma = 4 / math.sqrt(8)
    for column in range(8):
        H[column, column] = math.sqrt(2) * sigma * normal()
        for row in range(column + 1, 8):
            H[column, row] = H[row, column] = sigma * normal()
    return H


def reference_gaussian(law, words, dtype):
    rng = independent_generator(words)
    sigma = 4 / math.sqrt(8 if law in ("GOE", "BdGD") else 16)
    size = 4 if law in ("GSE", "BdGC") else 8

    def normal(count):
        return rng.standard_normal(count, dtype=dtype).astype(np.float64)

    A = np.zeros((size, size), dtype=complex)
    for i in range(size):
        if law != "BdGD":
            A[i, i] = math.sqrt(2) * sigma * normal(1)[0]
            A[i + 1 :, i].real = sigma * normal(size - i - 1)
        if law != "GOE":
            A[i + 1 :, i].imag = sigma * normal(size - i - 1)
        A[i, i + 1 :] = A[i + 1 :, i].conj()
    if size == 8:
        return A.real if law == "GOE" else A

    B = np.zeros_like(A)
    for i in range(size):
        if law == "BdGC":
            a, b = normal(2)
            B[i, i] = math.sqrt(2) * sigma * complex(a, b)
        B[i + 1 :, i] = sigma * (normal(size - i - 1) + 1j * normal(size - i - 1))
        B[i, i + 1 :] = B[i + 1 :, i] if law == "BdGC" else -B[i + 1 :, i]
    partner = -A.conj() if law == "BdGC" else A.conj()
    return np.block([[A, B], [B.conj().T, partner]])


def small_models(dtype):
    options = dict(num_majoranas=8, seed=231, dtype=dtype)
    for law in (GOE, GUE, GSE, BdGC, BdGD):
        yield law(**options)
    for frame in ("GOE", "GUE", "GSE", "BdGC", "BdGD"):
        yield Poisson(**options, eigvec_ensemble_flag=frame)
    for q in (2, 4, 6):
        for even in (True, False):
            yield SYK(**options, q=q, is_even_parity=even)


def pauli_products(num_majoranas):
    X = np.array([[0, 1], [1, 0]])
    Y = np.array([[0, -1j], [1j, 0]])
    Z = np.diag([1, -1])
    gamma = []
    for k in range(num_majoranas // 2):
        prefix = [X] * (num_majoranas // 2 - 1 - k)
        first = [X, Z] + [np.eye(2)] * (k - 1) if k else [X]
        gamma.append(reduce(np.kron, prefix + first))
        gamma.append(reduce(np.kron, prefix + [Y] + [np.eye(2)] * k))
    parity = reduce(
        np.matmul, [1j * gamma[k] @ gamma[k + 1] for k in range(0, num_majoranas, 2)]
    )
    return gamma, np.diag(parity).real


class IndexedGenerationTests(unittest.TestCase):
    def test_seed_231_and_high_word_control(self):
        for seed, stream in ((231, 0), (2**127 + 231, 2**126 + 2**35 + 15)):
            ensemble = GOE(num_majoranas=8, seed=seed, stream=stream)
            self.assertEqual(ensemble.sequence.generation.canonical, GOE_BYTES)
            for index in (*range(1, 13), 2**32 - 1, 2**32 + 1, 2**64 - 1):
                expected = reference_key(GOE_BYTES, seed, stream, index, 1)
                item = draws.draw(ensemble.sequence, index=index)
                self.assertEqual(item.key, expected)
                self.assertEqual(
                    item.matrix.tobytes(), reference_goe(index, seed, stream).tobytes()
                )
                np.testing.assert_array_equal(
                    draws._generator(item.key).bit_generator.random_raw(4),
                    independent_generator(expected).bit_generator.random_raw(4),
                )

    def test_native_variates_and_normalization(self):
        for precision in (np.float32, np.float64):
            for ensemble in small_models(precision):
                law = ensemble.sequence.generation
                with self.subTest(law=law):
                    index = 2**32 + 3
                    item = draws.draw(
                        ensemble.sequence, index=index, frame=law.frame is not None
                    )
                    component = 2 if law.law == "SYK" else 3 if law.frame else 1
                    key = reference_key(law.canonical, 231, 0, index, component)
                    self.assertEqual(item.key, key)
                    rng = independent_generator(key)
                    if law.law == "SYK":
                        count = math.comb(8, ensemble.q)
                        sigma = math.sqrt(
                            math.factorial(ensemble.q - 1) / 8 ** (ensemble.q - 1)
                        )
                        coefficients = (
                            rng.standard_normal(count, dtype=precision).astype("<f8")
                            * sigma
                        )
                        header = b"coefficients\0<f8\0" + count.to_bytes(8, "little")
                        self.assertEqual(
                            item.coefficient_fingerprint,
                            sha256(header + coefficients.tobytes()).hexdigest(),
                        )
                        continue
                    matrix_key = key
                    if law.frame:
                        repeat = 2 if law.frame == "GSE" else 1
                        independent = np.sort(
                            rng.random(8 // repeat, dtype=precision) * 16 - 8
                        )
                        self.assertEqual(
                            item.levels.tobytes(),
                            np.repeat(independent, repeat).tobytes(),
                        )
                        matrix_key = reference_key(law.canonical, 231, 0, index, 4)
                        self.assertEqual(item.frame_key, matrix_key)
                    expected = reference_gaussian(
                        law.frame or law.law, matrix_key, precision
                    )
                    np.testing.assert_array_equal(
                        item.matrix, expected.astype(item.matrix.dtype)
                    )

    def test_no_truncation_or_implicit_seed(self):
        with self.assertRaises(ValueError):
            GOE(num_majoranas=8).generate_matrix(index=1)
        for value in (-1, True, np.bool_(False), 2**128, 3.5):
            with self.assertRaises((TypeError, ValueError)):
                GOE(num_majoranas=8, seed=value)
            with self.assertRaises((TypeError, ValueError)):
                GOE(num_majoranas=8, seed=1, stream=value)
        ensemble = GOE(num_majoranas=8, seed=3)
        for value in (False, True, 0, 1, 2**64, -1):
            with (
                patch("rmtpy.draws.draw") as sample,
                self.assertRaises((TypeError, ValueError)),
            ):
                next(ensemble.matrix_stream([1, value]))
            sample.assert_not_called()
        digest = sha256(b"fixture").digest()
        words = draws.component_key(2**99, 2**101, digest, 0, 5)
        self.assertEqual(words, reference_key(b"fixture", 2**99, 2**101, 0, 5))
        for index, component in ((1, 5), (0, 2), (0, 4), (True, 1)):
            with self.assertRaises((TypeError, ValueError)):
                draws.component_key(1, 0, digest, index, component)

    def test_common_inputs_and_memory_reuse(self):
        for dtype in ("float32", "float64"):
            for ensemble in small_models(dtype):
                with self.subTest(generation=ensemble.sequence.generation):
                    captured = []
                    indices = (2**32 + 1, 5, 2**32 - 1)
                    stream = ensemble.matrix_stream(indices, observe=captured.append)
                    previous = None
                    for index in indices:
                        matrix = next(stream)
                        if previous is not None:
                            self.assertTrue(np.shares_memory(previous, matrix))
                        self.assertEqual(
                            matrix.tobytes(),
                            ensemble.generate_matrix(index=index).tobytes(),
                        )
                        previous = matrix
                        matrix.fill(np.nan)
                    levels = []
                    pairs = []
                    for values in ensemble.eigvals_stream(
                        reversed(indices), observe=levels.append
                    ):
                        self.assertEqual(values.dtype, dtype)
                        self.assertTrue((np.diff(values) >= 0).all())
                    for values, vectors in ensemble.eigsys_stream(
                        indices, use_complex_dtype=True, observe=pairs.append
                    ):
                        self.assertEqual(values.dtype, dtype)
                        self.assertEqual(vectors.dtype, ensemble.complex_dtype)
                    self.assertEqual(tuple(entry.index for entry in captured), indices)
                    self.assertEqual(len({entry.key for entry in captured}), 3)
                    for actual, only, pair in zip(
                        captured, reversed(levels), pairs, strict=True
                    ):
                        for item in (only, pair):
                            self.assertEqual(item.key, actual.key)
                            self.assertEqual(item.fingerprint, actual.fingerprint)
                            self.assertEqual(
                                item.coefficient_fingerprint,
                                actual.coefficient_fingerprint,
                            )
                        if isinstance(ensemble, SYK):
                            self.assertIsNotNone(actual.coefficient_fingerprint)
                        if isinstance(ensemble, Poisson):
                            self.assertEqual(actual.frame_key, only.frame_key)
                            self.assertIsNone(only.frame_fingerprint)
                            self.assertIsNotNone(pair.frame_fingerprint)
                            self.assertEqual(
                                actual.frame_fingerprint, pair.frame_fingerprint
                            )
                            self.assertEqual(only.levels.tobytes(), pair.levels.tobytes())

    def test_symplectic_frame_and_doublet_projectors(self):
        for dtype in ("complex64", "complex128"):
            ensemble = Poisson(
                num_majoranas=8, seed=231, dtype=dtype, eigvec_ensemble_flag="GSE"
            )
            item = draws.draw(ensemble.sequence, index=7, frame=True)
            energies, V = next(ensemble.eigsys_stream((7,)))
            self.assertEqual(
                energies.tobytes(), ensemble.generate_eigenvalues(index=7).tobytes()
            )
            self.assertEqual(len(set(energies)), 4)
            np.testing.assert_array_equal(energies[::2], energies[1::2])
            _, U = np.linalg.eigh(item.matrix.astype(np.complex128))
            tolerance = 2e-5 if dtype == "complex64" else 1e-11
            for start in range(0, 8, 2):
                current = V[:, start : start + 2]
                expected = U[:, start : start + 2]
                np.testing.assert_allclose(
                    current @ current.conj().T,
                    expected @ expected.conj().T,
                    atol=tolerance,
                    rtol=0,
                )
            np.testing.assert_allclose(
                ensemble.generate_matrix(index=7),
                (V * energies) @ V.conj().T,
                atol=tolerance,
                rtol=0,
            )

    def test_fixed_signed_majorana_products(self):
        N = 10
        gamma, parity = pauli_products(N)
        for q in (2, 4, 6, 8):
            choices = list(combinations(gamma, q))
            phase = 1j if q % 4 == 2 else 1.0
            standard = np.zeros(len(choices))
            standard[[0, 1, -1]] = [1, -2, 0.5]
            signed = sum(
                phase * weight * reduce(np.matmul, term)
                for weight, term in zip(standard, choices, strict=True)
                if weight
            )
            sigma = math.sqrt(math.factorial(q - 1) / N ** (q - 1))
            for even in (True, False):
                ensemble = SYK(num_majoranas=N, q=q, is_even_parity=even, seed=237)
                with patch("rmtpy.draws._generator") as generator:
                    generator.return_value.standard_normal.return_value = standard.copy()
                    actual = ensemble.generate_matrix(index=7)
                keep = parity == (1 if even else -1)
                expected = sigma * signed[keep][:, keep]
                self.assertGreater(np.linalg.norm(expected), 0)
                np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
                self.assertEqual(phase / (1j ** (q // 2)), -1 if q in (4, 6) else 1)
                other = attrs.evolve(ensemble, is_even_parity=not even)
                self.assertNotEqual(other.sequence.key(7, 2), ensemble.sequence.key(7, 2))

    def test_failed_solve_never_yields_or_replaces_slot(self):
        for law, dtype, name in (
            (GOE, "float32", "ssyev"),
            (GOE, "float64", "dsyev"),
            (GUE, "complex64", "cheev"),
            (GUE, "complex128", "zheev"),
            (Poisson, "complex128", "zheev"),
        ):
            ensemble = law(num_majoranas=8, seed=231, dtype=dtype)
            for energies, status, reason in (
                (np.full(8, 17), 1, "solver_status"),
                (np.full(8, np.nan), 0, "nonfinite"),
                (np.arange(8)[::-1], 0, "unsorted"),
            ):
                captured = []
                result = (
                    energies.astype(ensemble.real_dtype),
                    np.eye(8, dtype=dtype),
                    status,
                )
                with (
                    patch.object(solves, name, return_value=result) as solve,
                    self.assertRaises(solves.SolveError) as caught,
                ):
                    next(ensemble.eigsys_stream((9, 10), observe=captured.append))
                self.assertEqual([entry.index for entry in captured], [9])
                self.assertEqual(caught.exception.args, (9, reason, status))
                self.assertEqual(solve.call_count, 1)
                self.assertEqual(solve.call_args.args[0].dtype, dtype)
