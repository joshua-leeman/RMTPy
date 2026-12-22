import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.integrate import quad

from rmtpy import api
from rmtpy.families.state_statistics import joint_statistics
from rmtpy.families.states import measure, populations
from rmtpy.theory import states
from tests.cdo_support import SavedStates, state_plan


def paired(power, deficit):
    return states.populations(
        power, deficit=deficit, dimension=4, initial_index=0, frame="GSE", partner=2
    )


class PairedStates(SavedStates):
    def test_fixed_projectors_are_not_a_frame_average(self):
        scales = np.array([1 / 6, 1 / 3, 0.5, 2 / 3, 1])
        X = np.kron(np.eye(2), [[0, 1], [1, 0]])
        rows = []
        for a in scales:
            E, V = np.linalg.eigh(a * X)
            rows.append(populations(E, V, initial_index=0, times=[np.pi / 2]))
        power = np.cos(scales * np.pi / 2) ** 2
        assert_allclose(rows[-1][:, 0], [0, 1, 0, 0], atol=1e-14)
        assert_allclose(paired([0], [1])[:, 0], [0.2, 0.4, 0, 0.4], atol=1e-14)
        values = joint_statistics(
            np.stack(rows),
            initial=0,
            partner=2,
            state_ids=range(5),
            powers=np.stack([power, np.sin(scales * np.pi / 2) ** 2], axis=1)[:, :, None],
            reference_ids=range(5),
            predict=paired,
        )
        assert_allclose(values["contrast"], (power.mean() - 1) / 5, atol=1e-14)
        self.assertAlmostEqual(values["contrast_se"][0], 0.03351425190507596, 14)
        self.assertAlmostEqual(
            np.hypot(values["survival_se"], values["predicted_survival_se"])[0],
            0.214595918673,
            12,
        )
        self.assertAlmostEqual(values["distance_se"][0], 0.10054275571522789, 14)

    def test_invariant_projector_moments_and_sole_pair(self):
        for phase in (0, 0.24, np.pi, 5):
            F = abs(1 + np.exp(1j * phase)) ** 2 / 4
            expected = quad(
                lambda x, phase=phase: (
                    6 * x * (1 - x) * abs(x + (1 - x) * np.exp(1j * phase)) ** 2
                ),
                0,
                1,
            )[0]
            self.assertAlmostEqual(
                paired([F], [np.sin(phase / 2) ** 2])[0, 0], expected, 14
            )
        q = states.populations(
            [1, 0], dimension=2, initial_index=1, frame="GSE", partner=0
        )
        assert_array_equal(q[:, 0], [0, 1])
        self.assertTrue(np.isnan(q[:, 1]).all())
        from rmtpy.ensembles import GSE, Poisson

        for model in (
            GSE(num_majoranas=4),
            Poisson(num_majoranas=4, eigvec_ensemble_flag="GSE"),
        ):
            run = self.save(state_plan(model, initial=1, times=[0, 1, 1000]))
            for law in ("measured", "analytical"):
                values = self.predict(run, law).values
                assert_array_equal(values["prediction"], [[0, 0, 0], [1, 1, 1]])
                assert_array_equal(values["populations"], values["prediction"])
                assert_array_equal(values["power"], 1)
        for frame in ("GOE", "GUE", "GSE"):
            F = np.array([0, 0.2, 0.7, 1])
            q = states.populations(
                F,
                dimension=4,
                initial_index=2,
                frame=frame,
                partner=0 if frame == "GSE" else None,
            )
            a = 2 if frame == "GOE" else 1
            assert_allclose(q[2], (a + 4 * F) / (a + 4), rtol=0, atol=1e-14)
            assert_allclose(q.sum(axis=0), 1, rtol=0, atol=1e-14)
            self.assertTrue((q >= 0).all())
        self.assertTrue(np.isnan(paired([1 + 1e-12, -1e-12], [-1e-12, 1 + 1e-12])).all())

    def test_time_reversal_and_indexed_reference(self):
        J = np.kron([[0, 1], [-1, 0]], np.eye(2))
        assert_array_equal(J @ J.conj(), -np.eye(4))
        for plan in (state_plan(), state_plan("Poisson", frame="GSE")):
            for index in (1, 2, 7):
                item = api.draw(
                    plan.sequence, index=index, frame=plan.generation.law == "Poisson"
                )
                H = item.matrix.copy()
                assert_array_equal(J @ H.conj(), H @ J)
                _, V = np.linalg.eigh(H)
                for pair in np.split(V, 2, axis=1):
                    P = pair @ pair.conj().T
                    assert_allclose(P @ J, J @ P.conj(), atol=3e-14, rtol=0)
                    assert_allclose(np.diag(J.T @ P), 0, atol=3e-14)
                row = measure(item, plan=plan)
                if item.levels is not None:
                    assert_array_equal(
                        row.energies, api.draw(plan.sequence, index=index).levels
                    )
                    self.assertTrue((row.energies[::2] == row.energies[1::2]).all())
            run = self.save(plan)
            result = self.predict(run)
            val = result.values
            assert_array_equal(val["prediction"][2], 0)
            assert_allclose(val["populations"][2], 0, atol=1e-26)
            self.assertTrue(np.isnan(val["kl"][0]))
            self.assertTrue(np.isinf(val["raw_kl"][0]))
            self.assertTrue(np.isfinite(val["hs"][0]))
            powers = (
                np.abs(np.exp(-1j * run.energies[:, :, None] * result.times).mean(axis=1))
                ** 2
            )
            observed = np.stack([row.populations[0] for row in run.rows])
            assert_allclose(val["power"], powers.mean(axis=0), atol=1e-14)
            residual = observed - (1 + 4 * powers) / 5
            assert_allclose(
                val["contrast_se"],
                residual.std(axis=0, ddof=1) / np.sqrt(len(residual)),
                atol=1e-14,
            )
            key = api.attach(run, result)
            fresh = api.load(key, store=self.store)
            for name, values in val.items():
                assert_array_equal(fresh.values[name], values)

    def test_fixed_independent_and_partial_references(self):
        run = self.save()
        fixed = self.predict(run, "fixed")
        assert_allclose(
            fixed.values["contrast_se"], fixed.values["survival_se"], atol=1e-14
        )
        for reference, mode in (
            (self.save(state_plan(stream=2)), "independent"),
            (self.save(indices=range(3, 8)), "partial"),
        ):
            joint = self.predict(run, reference=reference)
            self.assertEqual(joint.details["overlap"], mode)
            self.assertEqual(joint.reference_ids, (reference.id,))
            self.assertEqual(
                api.load(api.attach(run, joint), store=self.store).reference_ids,
                (reference.id,),
            )
            residual = {}
            for k, r in run.indexed_rows():
                residual[k] = r.populations[0] / 5
            for k, r in reference.indexed_rows():
                F = (
                    abs(np.exp(-1j * np.outer(r.energies, run.plan.times)).mean(axis=0))
                    ** 2
                )
                residual[k] = residual.get(k, 0) - (1 + 4 * F) / 25
            a, b = set(run.membership), set(reference.membership)
            var = sum(
                len(group) * np.var([residual[k] for k in group], axis=0, ddof=1)
                for group in (a & b, a - b, b - a)
                if group
            )
            assert_allclose(joint.values["contrast_se"], np.sqrt(var), atol=1e-14)
        singleton = self.predict(run, reference=self.save(indices=range(2, 7)))
        self.assertTrue(np.isnan(singleton.values["contrast_se"]).all())
        self.assertTrue(np.isfinite(singleton.values["contrast"]).all())

    def test_reopened_levels_and_measurements_survive_new_analysis(self):
        plan = state_plan("Poisson", frame="GSE", seed=231)
        spectrum = api.plan(
            plan.generation,
            "spectra",
            sequence=plan.sequence,
            measurements={"coordinate": "raw", "fields": ["energies"]},
        )
        levels = self.save(spectrum)
        run = self.save(plan)
        assert_array_equal(run.energies, levels.energies)
        observed = self.predict(run)
        raw = api.estimate(
            levels,
            statistic=dict(kind="power", times=plan.times, window=None),
            uncertainty="delete_draw",
        )
        assert_allclose(raw.ordinary, observed.values["power"], rtol=0, atol=2e-14)
        assert_allclose(raw.ordinary_se, observed.values["power_se"], rtol=0, atol=2e-14)
        api.estimate(
            run,
            statistic=dict(
                kind="power",
                times=[2, 1],
                coordinate="ensemble",
                window=dict(kind="gaussian", center=0, width=0.5),
            ),
            uncertainty="delete_draw",
        )
        repeated = self.predict(api.load(run.id, store=self.store))
        for name in observed.values:
            assert_array_equal(observed.values[name], repeated.values[name])
