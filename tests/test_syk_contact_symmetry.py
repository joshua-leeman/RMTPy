"""Physical contact symmetry and transmission controls independent of sector reduction."""

import copy
import json
import shutil
import tempfile
import unittest
from itertools import combinations, product
from pathlib import Path

import attrs
import numpy as np
from scipy import sparse

from rmtpy.compounds import SYKCompoundEnsemble
from rmtpy.compounds.syk_compound import (
    SYK_CHANNEL_MODEL,
    SYK_SYMMETRY_PRESERVING_CHANNEL_MODEL,
)
from rmtpy.conversion import RMT_CONVERTER
from rmtpy.ensembles import SYK
from rmtpy.simulations import ScatteringCorrelationsSimulation
from rmtpy.simulations.resonance_statistics.width_references import (
    width_reference_parameters,
)
from rmtpy.simulations.transmission_coefficients import predict_transmission
from rmtpy.simulations.transmission_coefficients.transmission_closure import (
    solve_transmission_closure,
)
from rmtpy.simulations.transmission_coefficients.transmission_covariance import (
    prepare_aperture,
)


class DenseApertureControl:
    """Full matrices and an explicit sum over Majorana monomials for small controls."""

    def __init__(self, compound):
        e = compound.ensemble
        self.v = compound.conjugated_coupling_matrix.conj().T.toarray() / np.sqrt(
            e.spectral_radius
        )
        self.identity = np.eye(e.dimension, dtype=complex)
        self.aperture = self.v @ self.v.conj().T / 2
        self.backend = "dense-test-control"
        basis = e.majorana_fermion_basis
        terms = []
        for indices in combinations(range(e.num_majoranas), e.q):
            term = sparse.eye_array(basis.dimension, format="csr")
            for index in indices:
                term = term @ basis.majorana_fermions[index]
            terms.append(term[basis.parity_block_slice].toarray())
        self.terms = np.asarray(terms)
        self.factor = (e.std_dev / e.spectral_radius) ** 2
        self.variance = float(self.trace(self.covariance(self.identity)).real)

    def covariance(self, matrix):
        return self.factor * np.einsum("aij,jk,akl->il", self.terms, matrix, self.terms)

    def contraction(self, matrix):
        return np.diag(self.v.conj().T @ matrix @ self.v)

    def inverse(self, matrix):
        return np.linalg.inv(matrix)

    def trace(self, matrix):
        return np.trace(matrix) / len(matrix)

    def retarded(self, matrix, tolerance=1e-9):
        return bool(
            np.all(np.linalg.eigvalsh((matrix - matrix.conj().T) / (2j)) < tolerance)
        )


class SYKContactSymmetryTests(unittest.TestCase):
    def test_default_and_canonical_option_are_strict_and_reproducible(self):
        e = SYK(q=4, num_majoranas=8, seed=851)
        state = copy.deepcopy(e.rng.bit_generator.state)
        default = SYKCompoundEnsemble(ensemble=e, num_free_complex_fermions=0)
        canonical = SYKCompoundEnsemble(
            ensemble=e, num_free_complex_fermions=0, symmetry_preserving_contacts=False
        )
        self.assertTrue(default.symmetry_preserving_contacts)
        self.assertEqual(default.channel_model, SYK_SYMMETRY_PRESERVING_CHANNEL_MODEL)
        self.assertEqual(canonical.channel_model, SYK_CHANNEL_MODEL)
        self.assertTrue(default.opening_preserves_antiunitary())
        self.assertFalse(canonical.opening_preserves_antiunitary())
        self.assertNotEqual(default.source_path, canonical.source_path)
        self.assertEqual(state, e.rng.bit_generator.state)
        for value in (0, 1, "False", np.bool_(True), None):
            with self.assertRaises(TypeError):
                SYKCompoundEnsemble(
                    ensemble=e, num_open_channels=1, symmetry_preserving_contacts=value
                )
        with self.assertRaisesRegex(ValueError, "contradicts"):
            attrs.evolve(default, channel_model=SYK_CHANNEL_MODEL)

    def test_contacts_have_full_rank_and_preserve_actual_antiunitary(self):
        for nm, even, count in (
            (8, True, 8),
            (8, False, 7),
            (16, True, 70),
            (12, True, 32),
            (12, False, 20),
        ):
            for dtype in ("complex64", "complex128"):
                with self.subTest(nm=nm, even=even, count=count, dtype=dtype):
                    e = SYK(q=4, num_majoranas=nm, is_even_parity=even, dtype=dtype)
                    strengths = np.linspace(0.2, 1.1, count)
                    if e.dyson_index == 4:
                        strengths[1::2] = strengths[::2]
                    c = SYKCompoundEnsemble(
                        ensemble=e, num_open_channels=count, couplings=strengths
                    )
                    c.validate_channels()
                    b = c.conjugated_coupling_matrix.toarray()
                    tolerance = 3e-5 if dtype == "complex64" else 1e-11
                    np.testing.assert_allclose(
                        b @ b.conj().T, np.diag(strengths**2), atol=tolerance
                    )
                    self.assertEqual(np.linalg.matrix_rank(b, tol=1e-5), count)
                    self.assertTrue(c.opening_preserves_antiunitary())
                    if e.dyson_index == 1:
                        self.assertTrue(np.isrealobj(b))
                        self.assertTrue(c.opening_preserves_antiunitary((0,)))
                    else:
                        self.assertFalse(c.opening_preserves_antiunitary((0,)))
                        self.assertTrue(c.opening_preserves_antiunitary((0, 1)))

    def test_fermion_sector_half_filling_and_zero_strengths(self):
        for nm, nf in ((8, 2), (16, 4), (12, 3)):
            e = SYK(q=4, num_majoranas=nm, is_even_parity=nf % 2 == 0)
            c = SYKCompoundEnsemble(
                ensemble=e, num_free_complex_fermions=nf, couplings=1e-12
            )
            c.validate_channels()
            self.assertEqual(
                np.linalg.matrix_rank(c.conjugated_coupling_matrix.toarray(), tol=1e-16),
                c.num_open_channels,
            )
            zero = attrs.evolve(c, couplings=np.zeros(c.num_open_channels))
            zero.validate_channels()
            self.assertTrue(zero.opening_preserves_antiunitary())
            self.assertIsNone(width_reference_parameters(c)[2])

    def test_gse_rejects_incompatible_requests_and_canonical_opt_out_accepts_them(self):
        e = SYK(q=4, num_majoranas=12)
        for kwargs in (
            {"num_open_channels": 3},
            {"num_open_channels": 2, "couplings": [0.4, 0.8]},
        ):
            with self.assertRaisesRegex(ValueError, "symmetry_preserving_contacts=False"):
                SYKCompoundEnsemble(ensemble=e, **kwargs)
            c = SYKCompoundEnsemble(
                ensemble=e, symmetry_preserving_contacts=False, **kwargs
            )
            c.validate_channels()

    def test_reciprocity_and_unitarity_against_dense_physical_resolvents(self):
        for nm, dtype in product((8, 12), ("complex64", "complex128")):
            e = SYK(q=4, num_majoranas=nm, seed=1602, dtype=dtype)
            c = SYKCompoundEnsemble(
                ensemble=e, num_open_channels=4, couplings=[0.5, 0.5, 0.9, 0.9]
            )
            h = next(
                SYK(q=4, num_majoranas=nm, seed=1602, dtype=dtype).matrix_stream(1)
            ).copy()
            w = c.conjugated_coupling_matrix.conj().T.toarray()
            energies = e.spectral_radius * np.array([-0.13, 0.0, 0.27])
            actual, _ = next(c.scattering_matrix_stream(1, energies=energies))
            tolerance = 3e-5 if dtype == "complex64" else 1e-11
            j = np.kron(np.eye(2), [[0, -1], [1, 0]]) if nm == 12 else np.eye(4)
            for energy, s in zip(energies, actual, strict=True):
                expected = np.eye(4) - 1j * w.conj().T @ np.linalg.solve(
                    energy * np.eye(e.dimension) - h + 0.5j * w @ w.conj().T, w
                )
                np.testing.assert_allclose(s, expected, atol=tolerance)
                np.testing.assert_allclose(s @ s.conj().T, np.eye(4), atol=tolerance)
                np.testing.assert_allclose(s, j @ s.T @ j.conj().T, atol=tolerance)

    def test_other_syk_classes_retain_canonical_contacts(self):
        for nm, q in ((6, 2), (10, 4), (10, 6)):
            e = SYK(q=q, num_majoranas=nm)
            a = SYKCompoundEnsemble(ensemble=e, num_open_channels=3)
            b = SYKCompoundEnsemble(
                ensemble=e, num_open_channels=3, symmetry_preserving_contacts=False
            )
            np.testing.assert_array_equal(
                a.conjugated_coupling_matrix.toarray(),
                b.conjugated_coupling_matrix.toarray(),
            )

    def test_transmission_blocks_match_independent_dense_covariance_and_closure(self):
        for nm, count in ((8, 3), (12, 4)):
            e = SYK(q=4, num_majoranas=nm, seed=119)
            c = SYKCompoundEnsemble(ensemble=e, num_open_channels=count)
            a = prepare_aperture(c)
            dense = DenseApertureControl(c)
            self.assertEqual(a.backend, "clifford-blocks")
            rng = np.random.default_rng(135)
            matrix = rng.normal(size=a.identity.shape) + 1j * rng.normal(
                size=a.identity.shape
            )
            full = np.zeros((e.dimension, e.dimension), complex)
            for block, indices in zip(matrix, a.blocks, strict=True):
                full[np.ix_(indices, indices)] = block
            mapped = dense.covariance(full)
            expected = np.array(
                [mapped[np.ix_(indices, indices)] for indices in a.blocks]
            )
            np.testing.assert_allclose(a.covariance(matrix), expected, atol=2e-14)
            np.testing.assert_allclose(
                a.contraction(matrix), dense.contraction(full), atol=2e-14
            )
            if nm == 8:
                energies = e.spectral_radius * np.array([0.0, 0.6, 1.2])
                predicted = predict_transmission(compound=c, energies=energies)
                control = solve_transmission_closure(
                    compound=c, energies=energies, _algebra=dense
                )
                np.testing.assert_allclose(
                    predicted.mean_scattering_amplitudes,
                    control.mean_scattering_amplitudes,
                    atol=1e-8,
                    rtol=1e-6,
                )

    def test_model_round_trip_and_missing_provenance_rejection(self):
        e = SYK(q=4, num_majoranas=8)
        for preserve in (False, True):
            c = SYKCompoundEnsemble(
                ensemble=e, num_open_channels=3, symmetry_preserving_contacts=preserve
            )
            source = RMT_CONVERTER.unstructure(c)
            restored = SYKCompoundEnsemble.create(source)
            self.assertEqual(restored.symmetry_preserving_contacts, preserve)
            np.testing.assert_array_equal(
                restored.conjugated_coupling_matrix.toarray(),
                c.conjugated_coupling_matrix.toarray(),
            )
            if not preserve:
                del source["parameters"]["symmetry_preserving_contacts"]
                with self.assertRaisesRegex(ValueError, "symmetry_preserving_contacts"):
                    SYKCompoundEnsemble.create(source)
            del source["parameters"]["channel_model"]
            with self.assertRaises(ValueError):
                SYKCompoundEnsemble.create(source)

    def test_simulation_archive_round_trip_and_mixed_model_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            runs = []
            for preserve in (False, True):
                c = SYKCompoundEnsemble(
                    ensemble=SYK(q=4, num_majoranas=8, seed=811),
                    num_open_channels=3,
                    symmetry_preserving_contacts=preserve,
                )
                run = ScatteringCorrelationsSimulation(
                    compound=c,
                    correlation_indices=((0, 0, 0, 0),),
                    epsilon_over_gamma_w=np.array([0.0, 0.5, 1.0]),
                    realizs=4,
                    coupling_multipliers=(1.0,),
                    compute_theory=False,
                )
                run.execute()
                destination = run.save(directory)
                if not preserve:
                    manifest_path = destination / "manifest.json"
                    original = manifest_path.read_text()
                    legacy = json.loads(original)
                    del legacy["configuration"]["parameters"]["compound"]["parameters"][
                        "symmetry_preserving_contacts"
                    ]
                    manifest_path.write_text(json.dumps(legacy))
                    with self.assertRaisesRegex(
                        ValueError, "symmetry_preserving_contacts"
                    ):
                        ScatteringCorrelationsSimulation.load(destination)
                    manifest_path.write_text(original)
                restored = ScatteringCorrelationsSimulation.load(destination)
                self.assertEqual(restored.compound.symmetry_preserving_contacts, preserve)
                runs.append(destination)
            jobs = Path(directory) / "mixed_jobs"
            for index, source in enumerate(runs):
                shutil.copytree(source, jobs / f"job_{index}_outputs")
            with self.assertRaisesRegex(ValueError, "incompatible configuration"):
                ScatteringCorrelationsSimulation.aggregate(jobs)
