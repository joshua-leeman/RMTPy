"""Canonical contacts, basis covariance, and Eq. (6.9) across SYK classes."""

import copy
import math
import tempfile
import unittest
from itertools import combinations, product

import attrs
import numpy as np
from scipy import sparse

from rmtpy import api, contacts
from rmtpy.compounds import SYKCompoundEnsemble
from rmtpy.compounds.syk_compound import SYK_CHANNEL_MODEL
from rmtpy.conversion import RMT_CONVERTER
from rmtpy.ensembles import SYK
from rmtpy.fermions import (
    MajoranaFermionBasis,
    build_charge_conjugation_unitary_from_majoranas,
)
from rmtpy.simulations.correlation_statistics import validate_correlation_compound
from rmtpy.simulations.resonance_statistics.width_references import (
    width_reference_parameters,
)
from rmtpy.simulations.transmission_coefficients import predict_transmission
from rmtpy.simulations.transmission_coefficients.transmission_covariance import (
    CliffordCovariance,
    DiagonalAperture,
    prepare_aperture,
)
from rmtpy.simulations.transmission_coefficients.transmission_prediction import (
    MODEL_IDENTIFIER,
)
from tests.support import PlotTestCase
from tests.test_partial_widths_statistics import estimate, width_plan
from tests.test_self_consistent_transmission import direct_syk_covariance


def canonical_frame(ensemble):
    basis = MajoranaFermionBasis(
        num_majoranas=ensemble.num_majoranas, is_even_parity=ensemble.is_even_parity
    )
    if ensemble.dyson_index == 1:
        p = build_charge_conjugation_unitary_from_majoranas(basis.majorana_fermions)
        u = ((sparse.eye_array(basis.dimension, format="csr") - 1j * p) / np.sqrt(2))[
            basis.parity_block_slice
        ].toarray()
    else:
        u = np.eye(ensemble.dimension, dtype=complex)
    return basis, u


class CanonicalSYKChannelTests(unittest.TestCase):
    def test_weak_contacts_keep_their_complex_components(self):
        for dtype in ("complex64", "complex128"):
            e = SYK(num_majoranas=8, q=4, dtype=dtype, seed=521)
            c = SYKCompoundEnsemble(
                symmetry_preserving_contacts=False,
                ensemble=e,
                num_free_complex_fermions=0,
                couplings=1e-12,
            )
            w = c.conjugated_coupling_matrix
            self.assertTrue(np.iscomplexobj(w.data))
            tolerance = 2e-6 if dtype == "complex64" else 1e-14
            np.testing.assert_allclose(
                (w @ w.conj().T).toarray(), [[1e-24]], rtol=tolerance, atol=0
            )
            c.validate_canonical_channels()
            _, vectors = next(e.eigsys_stream((1,)))
            projected = contacts.project(vectors, c.contacts)
            np.testing.assert_allclose(
                np.sum(np.abs(projected) ** 2), 1e-24, rtol=tolerance, atol=0
            )

    def test_distinct_contacts_gram_widths_and_real_eigenvector_projection(self):
        for (nm, nf), dtype in product(
            ((8, 0), (8, 2), (10, 0), (12, 0), (12, 1), (12, 2)),
            ("complex64", "complex128"),
        ):
            with self.subTest(Nm=nm, Nf=nf, dtype=dtype):
                e = SYK(
                    num_majoranas=nm,
                    q=4,
                    is_even_parity=nf % 2 == 0,
                    dtype=dtype,
                    seed=193,
                )
                count = math.comb(nm // 2, nf)
                strengths = np.linspace(0.4, 1.3, count)
                c = SYKCompoundEnsemble(
                    symmetry_preserving_contacts=False,
                    ensemble=e,
                    num_free_complex_fermions=nf,
                    couplings=strengths,
                )
                c.validate_canonical_channels()
                validate_correlation_compound(None, None, c)
                w = c.conjugated_coupling_matrix.toarray()
                tolerance = 3e-6 if dtype == "complex64" else 2e-12
                np.testing.assert_allclose(
                    w @ w.conj().T, np.diag(strengths**2), atol=tolerance
                )
                self.assertEqual(np.linalg.matrix_rank(w, tol=1e-5), count)
                width = w.conj().T @ w
                np.testing.assert_allclose(width, width.conj().T, atol=tolerance)
                self.assertGreaterEqual(np.linalg.eigvalsh(width).min(), -tolerance)
                levels, vectors = next(e.eigsys_stream((1,)))
                before = vectors.copy()
                v = contacts.project(vectors, c.contacts)
                vh = (before.conj().T @ w.conj().T).conj()
                np.testing.assert_array_equal(vectors, before)
                np.testing.assert_allclose(vh, (w @ before).T, atol=tolerance)
                np.testing.assert_allclose(v, vh.conj(), atol=tolerance)
                if e.dyson_index == 1:
                    self.assertTrue(np.isrealobj(before))
                    self.assertTrue(np.iscomplexobj(v))
                    np.testing.assert_array_equal(vectors, before)
                energy = 0.153 * e.spectral_radius
                h = before @ np.diag(levels) @ before.conj().T
                actual = np.eye(count) - 1j * w @ np.linalg.solve(
                    energy * np.eye(e.dimension) - h + 0.5j * width, w.conj().T
                )
                np.testing.assert_allclose(
                    actual @ actual.conj().T, np.eye(count), atol=10 * tolerance
                )
                self.assertTrue(
                    np.all(np.linalg.eigvals(h - 0.5j * width).imag <= 10 * tolerance)
                )

    def test_joint_basis_change_preserves_each_realization(self):
        rng = np.random.default_rng(67)
        for even, nf in ((True, 0), (True, 2), (False, 1)):
            e = SYK(num_majoranas=8, q=4, is_even_parity=even)
            c = SYKCompoundEnsemble(
                symmetry_preserving_contacts=False,
                ensemble=e,
                num_free_complex_fermions=nf,
                couplings=0.7,
            )
            base, u = canonical_frame(e)
            h = np.zeros((base.dimension, base.dimension), complex)
            rotated = h.copy()
            identity = np.eye(base.dimension, dtype=complex)
            for indices in combinations(range(8), 4):
                coefficient = rng.normal()
                a, b = identity.copy(), identity.copy()
                for index in indices:
                    a = a @ base.majorana_fermions[index].toarray()
                    b = b @ e.majorana_fermion_basis.majorana_fermions[index].toarray()
                h += coefficient * a
                rotated += coefficient * b
            h = h[base.parity_block_slice]
            rotated = rotated[base.parity_block_slice]
            np.testing.assert_allclose(rotated, u @ h @ u.conj().T, atol=2e-14)
            w0 = base.build_conjugated_compound_coupling_matrix(
                num_free_complex_fermions=nf, coupling_strengths=c.couplings
            ).toarray()
            v = c.conjugated_coupling_matrix.conj().T.toarray()
            np.testing.assert_allclose(
                v @ v.conj().T, u @ w0.conj().T @ w0 @ u.conj().T, atol=1e-14
            )

            def scattering(h, v):
                return np.eye(v.shape[1]) - 1j * v.conj().T @ np.linalg.solve(
                    0.37 * np.eye(h.shape[0]) - h + 0.5j * v @ v.conj().T, v
                )

            np.testing.assert_allclose(
                scattering(h, w0.conj().T), scattering(rotated, v), atol=3e-13
            )

    def test_diagonal_covariance_and_optical_projection_use_canonical_coordinates(self):
        rng = np.random.default_rng(871)
        for (nm, q, even), dtype in product(
            (
                (6, 2, True),
                (8, 4, True),
                (8, 4, False),
                (12, 4, True),
                (12, 4, False),
                (10, 6, False),
                (10, 8, True),
                (12, 8, True),
                (12, 10, True),
            ),
            ("complex64", "complex128"),
        ):
            e = SYK(num_majoranas=nm, q=q, is_even_parity=even, dtype=dtype, seed=871)
            c = SYKCompoundEnsemble(
                symmetry_preserving_contacts=False,
                ensemble=e,
                num_open_channels=3,
                couplings=[0.4, 0.7, 1.2],
            )
            a = prepare_aperture(c)
            assert isinstance(a, DiagonalAperture)
            self.assertEqual(a.backend, "fock-diagonal")
            base, u = canonical_frame(e)
            m = rng.normal(size=e.dimension) - 1j * (1 + rng.random(e.dimension))
            m_sim = u @ np.diag(m) @ u.conj().T
            explicit = direct_syk_covariance(e, m_sim)
            np.testing.assert_allclose(
                u @ np.diag(a.covariance(m)) @ u.conj().T, explicit, atol=2e-14
            )
            if e.dyson_index == 1:
                with self.assertRaises(AssertionError):
                    np.testing.assert_allclose(
                        a.covariance(m), CliffordCovariance(e).band(m, 0), atol=1e-14
                    )
            v = c.conjugated_coupling_matrix.conj().T.toarray() / np.sqrt(
                e.spectral_radius
            )
            np.testing.assert_allclose(
                v.conj().T @ m_sim @ v, np.diag(a.contraction(m)), atol=2e-14
            )
            energies = e.spectral_radius * np.array([0.0, 0.63, 1.2])
            state = copy.deepcopy(e.sequence)
            reduced = predict_transmission(compound=c, energies=energies)
            control = predict_transmission(
                compound=c, energies=energies, reduce_sectors=False
            )
            np.testing.assert_allclose(
                reduced.mean_scattering_amplitudes,
                control.mean_scattering_amplitudes,
                atol=1e-8,
                rtol=1e-6,
            )
            np.testing.assert_allclose(
                reduced.transmission_coefficients,
                control.transmission_coefficients,
                atol=1e-8,
                rtol=1e-6,
            )
            self.assertEqual(state, e.sequence)

    def test_provenance_rejects_legacy_openings(self):
        c = SYKCompoundEnsemble(
            symmetry_preserving_contacts=False,
            ensemble=SYK(num_majoranas=8, q=4),
            num_free_complex_fermions=0,
        )
        source = RMT_CONVERTER.unstructure(c)
        self.assertEqual(source["parameters"]["channel_model"], SYK_CHANNEL_MODEL)
        restored = SYKCompoundEnsemble.create(source)
        self.assertEqual(restored.channel_model, SYK_CHANNEL_MODEL)
        del source["parameters"]["channel_model"]
        with self.assertRaisesRegex(ValueError, "channel_model"):
            SYKCompoundEnsemble.create(source)
        with self.assertRaises(ValueError):
            attrs.evolve(c, channel_model="legacy")
        self.assertEqual(MODEL_IDENTIFIER, "ensemble-transmission-v4")

    def test_width_reference_symmetry_checks_actual_occupation_partners(self):
        for nm, nf, allowed in (
            (8, 0, False),
            (8, 2, True),
            (12, 0, False),
            (12, 1, False),
            (12, 3, True),
        ):
            c = SYKCompoundEnsemble(
                symmetry_preserving_contacts=False,
                ensemble=SYK(num_majoranas=nm, q=4, is_even_parity=nf % 2 == 0),
                num_free_complex_fermions=nf,
            )
            reason = width_reference_parameters(c)[2]
            self.assertEqual(reason is None, allowed)
        c = SYKCompoundEnsemble(
            symmetry_preserving_contacts=False,
            ensemble=SYK(num_majoranas=8, q=4),
            num_free_complex_fermions=2,
            couplings=[0.2, 0.3, 0.4, 0.4, 0.3, 0.2],
        )
        self.assertIsNone(width_reference_parameters(c)[2])
        self.assertIsNotNone(
            width_reference_parameters(
                attrs.evolve(c, couplings=[0.1, 0.3, 0.4, 0.4, 0.3, 0.2])
            )[2]
        )


class CanonicalSYKReferencePlotTests(PlotTestCase):
    def test_porter_thomas_overlays_require_the_actual_contact_symmetry(self):
        for nf in (0, 2):
            c = SYKCompoundEnsemble(
                symmetry_preserving_contacts=False,
                ensemble=SYK(num_majoranas=8, q=4, seed=831),
                num_free_complex_fermions=nf,
            )
            from matplotlib.figure import Figure

            plan = width_plan(
                c,
                ensemble=c.ensemble,
                states=(0,),
                channels=tuple(range(c.num_open_channels)),
            )
            with tempfile.TemporaryDirectory() as root:
                run = api.save(
                    api.sample(plan, indices=range(1, 4), workers=1), store=root
                )
                for channel in ("total", 0):
                    settings = dict(
                        state=0, channel=channel, edges=np.linspace(0.0, 4.0, 21)
                    )
                    observation = estimate(run, **settings)
                    curve = api.predict(
                        run, model=dict(law="porter_thomas", **settings), reference=None
                    )
                    axes = Figure().subplots()
                    api.plot(observation, predictions=[curve], axes=axes)
                    labels = axes.get_legend_handles_labels()[1]
                    allowed = nf == 2 and channel == "total"
                    self.assertEqual("Porter-Thomas benchmark" in labels, allowed)
                    self.assertEqual(np.isfinite(curve.values["density"]).all(), allowed)
                    finite = api.predict(
                        run, model=dict(law="finite_frame", **settings), reference=None
                    )
                    self.assertEqual(
                        finite.details["theory"]["reason"], "unsupported_eigenvector_law"
                    )


if __name__ == "__main__":
    unittest.main()
