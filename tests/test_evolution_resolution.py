from dataclasses import replace
from unittest import TestCase

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rmtpy import api
from rmtpy.evolution import amplitudes, phase_diagnostics
from rmtpy.families.states import measure, populations
from rmtpy.solves import eigensystem
from tests.cdo_support import SavedStates, state_plan


class EvolutionResolution(TestCase):
    def test_poisson_nonseed_probabilities_and_trace_on_same_auxiliary_inputs(self):
        times = np.array([0.0, -1e-4, 1e-4, -5e-9, 5e-9])
        for precision in ("float32", "float64"):
            for mode in ("native", "mixed"):
                plan = state_plan(
                    "Poisson",
                    frame="GUE",
                    precision=precision,
                    times=times.tolist(),
                    evolution=mode,
                )
                product = precision if mode == "native" else "float32"
                eps = float(np.finfo(product).eps)
                for index in range(1, 9):
                    with self.subTest(precision=precision, mode=mode, index=index):
                        item = api.draw(plan.sequence, index=index, frame=True)
                        _, V = np.linalg.eigh(item.matrix.astype(complex))
                        phases = np.expm1(-1j * np.outer(item.levels, times))
                        expected = abs(V[1:] @ (phases * V[0, :, None].conj())) ** 2
                        row = measure(item, plan=plan)
                        self.assertTrue(row.valid)
                        assert_array_equal(row.energies, item.levels)
                        self.assertTrue((expected[:, 1:] > 0).all())
                        assert_allclose(
                            row.populations[1:], expected, rtol=512 * eps, atol=0
                        )
                        assert_array_equal(row.populations[:, 0], [1, 0, 0, 0])
                        assert_array_equal(row.norm_error, row.populations.sum(0) - 1)
                        tail = expected.sum(0)
                        budget = 32 * np.finfo(float).eps + 128 * eps * tail
                        self.assertTrue((abs(row.norm_error) <= budget).all())

    def test_common_phase_small_transfer_and_imperfect_seed_norm(self):
        times = np.array([1e-4, 0, -5e-9, 0.5, 5e-9])
        levels = np.array([2**20 - 1, 2**20 + 1], dtype=float)
        V = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
        expected = np.array([np.cos(times), 1j * np.sin(times)])
        expected *= np.exp(-1j * 2**20 * times)
        parts = amplitudes(levels, V, initial_index=0, times=times, tile=2)
        assert_allclose(
            np.column_stack([a for _, a in parts]), expected, atol=0, rtol=2e-14
        )
        for direction in (-1, 1):
            perturbed = V.astype(np.float32) * (1 + direction * 2.0**-22)
            gram = perturbed @ perturbed.T
            self.assertGreater(direction * (gram[0, 0] - 1), 1e-7)
            result = populations(
                levels, perturbed, initial_index=0, times=times[:3], tile=2
            )
            assert_allclose(result[1], np.sin(times[:3]) ** 2, atol=0, rtol=3e-6)
            assert_allclose(result.sum(0), 1, atol=5e-14, rtol=0)

    def test_same_matrix_doublet_control_and_phase_resolution(self):
        times = np.array([0, 0.5, 1, -1e6, 1e7, 1e8])
        J = np.kron([[0, 1], [-1, 0]], np.eye(2))
        for precision in ("float32", "float64"):
            plan = state_plan(precision=precision, times=times.tolist())
            for index in range(1, 9):
                item = api.draw(plan.sequence, index=index)
                H = item.matrix.astype(complex)
                assert_array_equal(H.conj().T, H)
                assert_array_equal(J @ H.conj(), H @ J)
                A = H - np.eye(4) * H.trace() / 4
                r = np.linalg.norm(A[:, 0])
                self.assertGreater(r, 0)
                assert_allclose(A @ A, np.eye(4) * r**2, atol=2e-15 * r**2, rtol=0)
                expected = (
                    abs(
                        np.eye(4)[:, :1] * np.cos(r * times)
                        - 1j * A[:, :1] * np.sin(r * times) / r
                    )
                    ** 2
                )
                exact_power = np.cos(r * times) ** 2
                solved = eigensystem(item.matrix.copy(order="F"), vectors=True)
                for mode in ("native", "mixed"):
                    with self.subTest(precision=precision, mode=mode, index=index):
                        row = measure(
                            replace(item, matrix=item.matrix.copy(order="F")),
                            plan=replace(plan, evolution=mode),
                        )
                        self.assertTrue(row.valid)
                        assert_array_equal(row.energies, solved.energies)
                        assert_array_equal(row.populations[2], row.leakage)
                        power = (
                            abs(np.exp(-1j * np.outer(row.energies, times)).mean(0)) ** 2
                        )
                        diagnostic = phase_diagnostics(
                            [row], times=times, generation=plan.generation
                        )
                        split = max(row.energies[1::2] - row.energies[::2])
                        assert_array_equal(
                            diagnostic["max_split_phase"], split * abs(times)
                        )
                        mask = diagnostic["phase_unresolved"]
                        self.assertFalse(mask[:3].any())
                        if precision == "float32":
                            self.assertTrue(mask[3:].all())
                        eps = np.finfo(precision).eps
                        product_eps = eps if mode == "native" else np.finfo("float32").eps
                        budget = 64 * (max(eps, product_eps) + eps * r * abs(times))
                        self.assertTrue(
                            (abs(power - exact_power)[~mask] <= budget[~mask]).all()
                        )
                        errors = abs(row.populations - expected)
                        self.assertTrue((errors[:, ~mask] <= budget[~mask]).all())

    def test_phase_sources_are_distinct_and_depend_on_actual_grid(self):
        plan = state_plan()
        row = measure(api.draw(plan.sequence, index=1), plan=plan)
        levels = np.array([0.0, 0.0, 1.0, 1.0])
        times = [1, 0, -1e7]

        def diagnostics(observation, **options):
            return phase_diagnostics(
                [observation], times=times, generation=plan.generation, **options
            )

        raw = replace(row, residual=1e-14, energies=levels)
        assert_array_equal(diagnostics(raw)["phase_unresolved"], [False, False, True])
        mapped = diagnostics(raw, levels=[levels])
        self.assertNotIn("residual_times_time", mapped)
        self.assertFalse(mapped["phase_unresolved"].any())
        split = levels.copy()
        split[1] += 1e-14
        unresolved = diagnostics(replace(raw, residual=0, energies=split))
        assert_array_equal(unresolved["phase_unresolved"], [False, False, True])
        auxiliary = state_plan("Poisson", frame="GSE")
        poiss = phase_diagnostics([raw], times=times, generation=auxiliary.generation)
        assert_array_equal(
            poiss["residual_times_time"], abs(np.array(times)) * raw.residual
        )
        self.assertFalse(poiss["phase_unresolved"].any())


class SavedResolution(SavedStates):
    def test_phase_evidence_survives_new_time_grid_and_mixed_products(self):
        times = [0.0, 0.5, 1.0, -1e6, 1e7, 1e8]
        for precision in ("float32", "float64"):
            for mode in ("native", "mixed"):
                with self.subTest(precision=precision, mode=mode):
                    plan = state_plan(precision=precision, times=times, evolution=mode)
                    run = self.save(plan, indices=range(1, 9))
                    estimate = api.estimate(
                        run, statistic={"kind": "populations"}, uncertainty="delete_draw"
                    )
                    prediction = self.predict(run)
                    state = api.load(api.attach(run, prediction), store=self.store)
                    grid = times[::-1] + [1.2]
                    power = api.estimate(
                        run,
                        statistic=dict(kind="power", window=None, times=grid),
                        uncertainty="delete_draw",
                    )
                    spectrum = api.load(api.attach(run, power), store=self.store)
                    self.assertEqual(spectrum.point_status("ordinary")[-1], "ok")
                    for name in (
                        "phase_per_relative_epsilon",
                        "max_split_phase",
                        "residual_times_time",
                    ):
                        assert_array_equal(
                            state.values[name], spectrum.extra[name][-2::-1]
                        )
                        assert_array_equal(state.values[name], estimate.values[name])
                    mask = state.point_status("power") == "phase_unresolved"
                    self.assertFalse(mask[:3].any())
                    self.assertTrue(mask[-1])
                    if precision == "float32":
                        self.assertTrue(mask[3:].all())
                    for name in ("ordinary", "ordinary_se", "connected", "connected_se"):
                        assert_array_equal(
                            spectrum.point_status(name)[-2::-1] == "phase_unresolved",
                            mask,
                        )
                    for result, names in (
                        (
                            state,
                            (
                                "contrast",
                                "contrast_se",
                                "power",
                                "power_se",
                                "prediction",
                                "prediction_se",
                            ),
                        ),
                        (estimate, ("populations", "survival", "survival_se")),
                    ):
                        for name in names:
                            self.assertTrue(
                                np.isnan(result.values[name][..., mask]).all()
                            )
                            self.assertTrue(
                                (
                                    result.point_status(name)[..., mask]
                                    == "phase_unresolved"
                                ).all()
                            )
                    self.assertTrue(np.isfinite(state.values["leakage"]).all())
                    assert_array_equal(
                        state.point_status("leakage")[mask], "diagnostic_only"
                    )
                    assert_array_equal(
                        api.load(run.id, store=self.store).populations, run.populations
                    )

    def test_external_spectrum_cannot_invalidate_independent_observations(self):
        plan = state_plan("Poisson", frame="GUE", precision="float32", times=[0, 1, 2000])
        run = self.save(plan, indices=(1, 4, 7, 10))
        spectra = api.plan(
            plan.generation,
            "spectra",
            sequence=plan.sequence,
            measurements={"coordinate": "raw", "fields": ["energies"]},
        )
        reference = self.save(spectra, indices=(2, 5, 9, 17))
        cutoff = 1 / np.sqrt(np.finfo(np.float32).eps)
        self.assertLess(abs(run.energies).max() * 2000, cutoff)
        self.assertGreater(abs(reference.energies).max() * 2000, cutoff)
        for law in ("fixed", "measured"):
            prediction = self.predict(run, law=law, reference=reference)
            result = api.load(api.attach(run, prediction), store=self.store)
            for name in (
                "power",
                "predicted_survival",
                "contrast",
                "contrast_se",
                "hs",
                "hs_se",
            ):
                assert_array_equal(
                    result.point_status(name), ["ok", "ok", "reference_phase_unresolved"]
                )
                self.assertTrue(np.isnan(result.values[name][-1]))
            for name in ("survival", "survival_se", "entropy", "hs_baseline"):
                assert_array_equal(result.point_status(name), "ok")
                self.assertTrue(np.isfinite(result.values[name]).all())
