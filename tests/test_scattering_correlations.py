import ast
import json
import tempfile
import unittest
from pathlib import Path
from typing import cast
from unittest.mock import patch

import numpy as np

from rmtpy import api, probes, solves
from rmtpy.families.correlations import statistics
from rmtpy.grids import refine_energy_grid_near_zero
from rmtpy.scattering import RealSeries
from tests.scattering_support import sweep


def _notebook_scattering_grids(name: str) -> tuple[RealSeries, RealSeries]:
    notebook = json.loads(
        (Path(__file__).parents[1] / "notebooks" / f"{name}.ipynb").read_text()
    )
    source = next(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if "EPSILON_OVER_GAMMA_W = " in "".join(cell["source"])
    )
    assignments: list[ast.stmt] = [
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name)
            and target.id in ("EPSILON_OVER_GAMMA_W", "THEORY_EPSILON_OVER_GAMMA_W")
            for target in node.targets
        )
    ]
    namespace: dict[str, object] = {
        "np": np,
        "refine_energy_grid_near_zero": refine_energy_grid_near_zero,
    }
    exec(
        compile(ast.Module(assignments, type_ignores=[]), "notebook grids", "exec"),
        namespace,
    )
    return (
        cast(RealSeries, namespace["EPSILON_OVER_GAMMA_W"]),
        cast(RealSeries, namespace["THEORY_EPSILON_OVER_GAMMA_W"]),
    )


class NotebookGridTests(unittest.TestCase):
    def test_all_scattering_notebooks_sample_the_full_interval(self):
        for name in (
            "scattering_correlations",
            "all_simulations",
        ):
            mc, theory = _notebook_scattering_grids(name)
            np.testing.assert_array_equal(mc, np.linspace(0, 5.5, 42))
            base = np.linspace(0.0, 5.5, 101)
            expected = refine_energy_grid_near_zero(
                base, half_width=base[10], scale=base[10] / 100, num_points=103
            )
            np.testing.assert_array_equal(theory, expected)
            self.assertEqual(len(theory), 151)
            self.assertTrue(np.all(np.isin(base, theory)))


class CorrelationStatisticsTests(unittest.TestCase):
    def test_covariance_and_errors_match_independent_jackknife(self):
        rng = np.random.default_rng(425)
        x, y = rng.standard_normal((2, 12)) + 1j * rng.standard_normal((2, 12))
        values = statistics(x, y, groups=4)

        def direct(mask):
            a, b = x[mask], y[mask]
            return np.sum((a - a.mean()) * (b - b.mean()).conj()) / (len(a) - 1)

        group = np.arange(12) % 4
        full = direct(group >= 0)
        deleted = np.array([direct(group != i) for i in range(4)])
        np.testing.assert_allclose(values["normal"], full, atol=1e-15)
        np.testing.assert_allclose(values["deleted"], deleted, atol=1e-15)
        for key, array in (("real", deleted.real), ("imag", deleted.imag)):
            self.assertAlmostEqual(values[key + "_se"], array.std() * np.sqrt(3))

    def test_insufficient_samples_zero_variance_and_reset(self):
        for n in range(1, 7):
            data = statistics(np.zeros(n), np.ones(n))
            self.assertEqual(np.isfinite(data["normal"]), n >= 2)
            self.assertEqual(np.isfinite(data["residual"]), n >= 4)
            if n >= 2:
                self.assertEqual(data["normal"], 0)
        self.assertEqual(statistics(np.array([-1j, 1j]), np.array([-1, 1]))["normal"], 2j)

    def test_weak_signal_uses_centered_accumulators(self):
        f = np.arange(18).reshape(6, 3) * 1.0e-8
        for x in (1 + f + 1j * f).T:
            c = statistics(x, x)["normal"]
            np.testing.assert_allclose(c.real, x.var(ddof=1), rtol=2e-9)
            self.assertEqual(c.imag, 0)


class ScatteringSimulationTests(unittest.TestCase):
    def setUp(self):
        self.root = self.enterContext(tempfile.TemporaryDirectory())

    def saved(self, plan, indices=(1, 2, 3, 4, 5, 6)):
        return api.save(api.sample(plan, indices=indices, workers=1), store=self.root)

    def test_shorter_interval_keeps_the_default_independent_theory_grid(self):
        r = self.saved(sweep(gaps=(0.0, 0.2)))
        grid = np.linspace(0, 1, 9)
        pred = api.predict(
            r,
            model=dict(law="optical", branch="GUE", gaps=grid, pairs=[(0, 1, 1, 2)]),
            reference=None,
        )
        np.testing.assert_array_equal(pred.times, grid)
        self.assertEqual(r.plan.gaps, (0.0, 0.2))

    def test_per_coupling_probes_use_theoretical_width_before_sampling(self):
        p = sweep(gaps=(0.3, 0.0, -0.3, 0.3), tile=2)
        with (
            patch.object(probes, "bind", side_effect=AssertionError),
            patch.object(solves, "amplitudes", wraps=solves.amplitudes) as calls,
        ):
            r = self.saved(p)
        self.assertEqual(calls.call_count, len(p.probes) * 6)
        self.assertEqual(len(p.probes), 6)
        np.testing.assert_array_equal(r.amplitudes[:, :, 0], r.amplitudes[:, :, 2, ::-1])
        np.testing.assert_array_equal(r.amplitudes[:, :, 0], r.amplitudes[:, :, 3])
        np.testing.assert_allclose(
            p.binding["gaps"], np.outer(p.binding["width"], p.gaps)
        )

    def test_ideal_and_closed_transmission_predictions_set_or_reject_the_scale(self):
        p = sweep(contacts=np.eye(4, 3) * np.sqrt(6), multipliers=(1.0,))
        np.testing.assert_allclose(p.binding["T"], np.ones((1, 3)))
        self.assertAlmostEqual(
            p.binding["width"][0], 3 * p.binding["spacing"] / (2 * np.pi)
        )
        with self.assertRaises(ValueError):
            sweep(multipliers=(0.0,))
        run = self.saved(sweep(multipliers=(0.0,), units="energy"))
        np.testing.assert_array_equal(
            run.amplitudes, np.broadcast_to(np.eye(3).ravel(), run.amplitudes.shape)
        )

    def test_absorption_does_not_change_escape_scale(self):
        a, b = sweep(), sweep(loss=0.6)
        self.assertEqual(a.binding["width"], b.binding["width"])
        self.assertAlmostEqual(
            b.binding["shift"], 0.6 * b.binding["spacing"] / (4 * np.pi)
        )
        self.assertNotEqual(a.measurement_id, b.measurement_id)

    def test_invalid_grids_and_unrepresentable_or_unsupported_probes(self):
        for options in (
            dict(gaps=[]),
            dict(loss=-1),
            dict(gaps=[np.inf]),
            dict(gaps=[0.0, True]),
            dict(center=1.0, gaps=[1e-20]),
            dict(gaps=[1e4]),
            dict(pairs=[(0, 0, 0, 3)]),
            dict(units="guess"),
        ):
            with (
                self.subTest(options=options),
                self.assertRaises((TypeError, ValueError)),
            ):
                sweep(**options)

    def test_future_archives_omit_ratio_and_rotation_fields(self):
        r = self.saved(sweep())
        path = Path(self.root) / "objects" / r.id
        from rmtpy.records import canonical

        manifest = json.loads((path / "manifest.json").read_bytes())
        self.assertEqual(
            set(manifest["inventory"]),
            {"energies", "sequence", "valid", "index", "amplitudes", "evidence"},
        )
        self.assertEqual(
            np.load(path / "amplitudes.npy", allow_pickle=False).shape,
            (6, len(r.plan.probes), 9),
        )
        self.assertEqual(
            manifest["probe_routes"], json.loads(canonical(r.plan.routes.tolist()))
        )

    def test_theory_grid_conversion_includes_zero_as_an_ordinary_point(self):
        r = self.saved(sweep(units="spacing", gaps=[-0.25, 0.0, 0.5]))
        pred = api.predict(r, model=dict(law="optical", branch="GUE"), reference=None)
        np.testing.assert_array_equal(pred.values["frequency"], [r.plan.gaps] * 2)
        np.testing.assert_allclose(pred.values["energies"], r.plan.binding["energies"])

    def test_future_archives_restore_without_prediction_and_detect_changed_scale(self):
        r = self.saved(sweep())
        with patch.object(probes.placement, "solve", side_effect=AssertionError):
            self.assertEqual(api.load(r.id, store=self.root).plan, r.plan)
        from dataclasses import replace

        b = r.plan.binding
        b["width"][0] *= 1.01
        with self.assertRaises(ValueError):
            self.saved(replace(r.plan, probe_record=json.dumps(b)))

    def test_aggregation_and_deferred_theory_use_saved_scale(self):
        a, b = self.saved(sweep(), [1, 2]), self.saved(sweep(), [3, 4, 5])
        with patch.object(probes, "bind", side_effect=AssertionError):
            run = api.save(api.pool([b, a]), store=self.root)
            result = api.predict(
                run,
                model=dict(law="self_consistent", branch="GUE", pairs=[(0, 1, 1, 2)]),
                reference=None,
            )
            np.testing.assert_array_equal(
                result.values["energies"], a.plan.binding["energies"]
            )
            self.assertEqual(
                api.load(api.attach(run, result), store=self.root).parent_id, run.id
            )

    def test_attachment_rechecks_reference_slots_and_draw_membership(self):
        from dataclasses import replace

        run = self.saved(sweep())
        good = self.saved(sweep("enhancement"))
        missing = self.saved(
            sweep("enhancement", slots=(), pairs=(), directions=((1, 0),))
        )
        partial = self.saved(sweep("enhancement"), range(2, 8))
        shifted = self.saved(sweep("enhancement", loss=0.1))
        estimate = api.estimate(
            run,
            statistic=dict(
                kind="enhancement", directions=((0, 1),), contrast=(1, 0), reference=good
            ),
            uncertainty="delete_group",
        )
        key = api.attach(run, estimate)
        for source in (missing, partial, shifted):
            with self.assertRaises(ValueError):
                api.attach(
                    run,
                    replace(
                        estimate, reference_ids=(source.id,), calculation_digest=None
                    ),
                )
        self.assertEqual(api.load(key, store=self.root).reference_ids, (good.id,))
        with self.assertRaises(ValueError):
            sweep(binding=run.plan.binding)

        source = Path(self.root) / "objects" / good.id
        hidden = Path(self.root) / "absent"
        source.rename(hidden)
        with self.assertRaises((ValueError, FileNotFoundError)):
            api.load(key, store=self.root)
        with self.assertRaises((ValueError, FileNotFoundError)):
            api.attach(run, estimate)
        np.testing.assert_array_equal(
            api.load(run.id, store=self.root).amplitudes, run.amplitudes
        )
        hidden.rename(source)
        self.assertEqual(api.attach(run, estimate), key)
