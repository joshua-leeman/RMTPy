from itertools import combinations

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.linalg import expm

from rmtpy import api
from rmtpy.ensembles import SYK
from rmtpy.families.state_statistics import score
from tests.cdo_support import SavedStates, state_plan


class MeanState(SavedStates):
    def test_majorana_monomial_sign_orbits_both_sectors(self):
        for n, q in ((6, 2), (8, 4), (10, 4), (10, 6), (10, 8), (12, 4)):
            for parity in (True, False):
                model = SYK(num_majoranas=n, q=q, is_even_parity=parity)
                basis = model.majorana_fermion_basis
                indices, values = model._decomposed_q_monomials
                D = model.dimension
                signs = np.array(
                    [[(-1) ** ((i & j).bit_count()) for i in range(D)] for j in range(D)]
                )
                for bit in signs[1:]:
                    assert_array_equal(
                        np.ptp(bit[indices[:, 0]] * bit[indices[:, 1]], axis=1), 0
                    )
                H = api.draw(state_plan(model).sequence, index=1).matrix
                psi = expm(-0.35j * H)[:, 1]
                orbit = signs * psi
                rho = orbit.T @ orbit.conj() / D
                assert_allclose(rho, np.diag(abs(psi) ** 2), atol=1e-15)
                coefficients = np.zeros(len(values))
                coefficients[:3] = [0.3, -1, 0.7]
                M = np.empty_like(H)
                model._build_matrix(M, coefficients, indices, values)
                explicit = np.zeros_like(H, dtype=complex)
                for scale, term in zip(
                    coefficients[:3], list(combinations(range(n), q))[:3], strict=True
                ):
                    product = np.eye(2 * D, dtype=complex)
                    for label in term:
                        product = product @ basis.majorana_fermions[label].toarray()
                    explicit += (
                        scale
                        * (1j if q % 4 == 2 else 1)
                        * product[basis.parity_block_slice]
                    )
                assert_allclose(M, explicit, atol=1e-14)
                if model.dyson_index == 4:
                    J = basis.charge_conjugation_unitary[
                        basis.parity_block_slice
                    ].toarray()
                    assert_array_equal(J @ J.conj(), -np.eye(D))
                    assert_allclose(J @ H.conj(), H @ J, atol=1e-14)
                    run = self.save(state_plan(model, initial=1))
                    scalar = self.predict(run)
                    aware = self.predict(run, benchmark="partner")
                    partner = abs(J[:, 1]).argmax()
                    self.assertEqual(aware.details["partner"], partner)
                    assert_array_equal(aware.values["prediction"][partner], 0)
                    self.assertGreater(scalar.values["prediction"][partner, 0], 0)
                    assert_allclose(aware.values["leakage"], 0, atol=1e-26)

    def test_redistribution_and_observed_state_observables(self):
        run = self.save(state_plan(SYK(num_majoranas=10, q=4), initial=3))
        result = api.estimate(
            run, statistic=dict(kind="populations"), uncertainty="delete_draw"
        )
        rows = np.stack([r.populations for r in run.rows])
        p = rows.mean(axis=0)
        values = result.values
        assert_allclose(values["populations"], p)
        assert_allclose(
            values["populations_se"],
            rows.std(axis=0, ddof=1) / np.sqrt(len(rows)),
            atol=1e-14,
        )
        assert_allclose(values["purity"], np.sum(p**2, axis=0))
        assert_allclose(values["kl_baseline"], values["entropy"])
        residual = rows[:, 7] - (1 - rows[:, 3]) / 15
        assert_allclose(values["redistribution"][7], residual.mean(axis=0), atol=1e-14)
        assert_allclose(
            values["redistribution_se"][7],
            residual.std(axis=0, ddof=1) / np.sqrt(len(rows)),
            atol=1e-14,
        )
        self.assertGreater(np.ptp(np.delete(p[:, 0], 3)), 1e-4)

    def test_named_comparison_and_regular_errors(self):
        run = self.save(state_plan("Poisson", frame="GUE", times=[1, 2]))
        values = self.predict(run, compare="analytical").values
        expected = self.predict(run, "analytical").values
        rows = np.stack([r.populations for r in run.rows])
        for name, normalizer, scale in (("hs", 0.75, 16), ("kl", np.log(4), 4)):
            for suffix in ("", "_se"):
                assert_allclose(
                    values[name + "_scaled_excess" + suffix],
                    scale * values[name + "_excess" + suffix],
                )
                assert_allclose(
                    values[name + "_normalized" + suffix],
                    values[name + suffix] / normalizer,
                )
            observations = np.stack(
                [
                    score(row[None], prediction=expected["prediction"])[name]
                    for row in rows
                ]
            )
            assert_allclose(
                expected[name + "_se"],
                observations.std(axis=0, ddof=1) / np.sqrt(5),
                atol=1e-14,
            )
            assert_allclose(values[name + "_difference"], values[name] - expected[name])
            assert_allclose(
                values[name + "_comparison_ratio"], values[name] / expected[name]
            )
            ratios = []
            differences = []
            for i in range(5):
                reduced = np.delete(rows, i, axis=0)
                levels = np.delete(run.energies, i, axis=0)
                F = np.mean(
                    abs(
                        np.exp(-1j * levels[:, :, None] * np.array(run.plan.times)).mean(
                            axis=1
                        )
                    )
                    ** 2,
                    axis=0,
                )
                q = np.tile((1 - F) * 4 / 15, (4, 1))
                q[0] = (1 + 4 * F) / 5
                a = score(reduced, prediction=q)[name]
                b = score(reduced, prediction=expected["prediction"])[name]
                ratios.append(a / b)
                differences.append(a - b)
            assert_allclose(
                values[name + "_difference_se"],
                2 * np.std(differences, axis=0),
                atol=1e-14,
            )
            assert_allclose(
                values[name + "_comparison_ratio_se"],
                2 * np.std(ratios, axis=0),
                atol=1e-14,
            )
