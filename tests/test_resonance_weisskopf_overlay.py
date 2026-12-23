import tempfile
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import attrs
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgba

from rmtpy import api, sampling
from rmtpy.families import resonances
from rmtpy.simulations.resonance_statistics.weisskopf_reference import WeisskopfReference
from rmtpy.theory.transmission import (
    predict_transmission,
)
from slurm.configuration import ScientificSpec
from tests import transmission_support as tx
from tests.resonance_support import compare_payload, estimate, saved, scale
from tests.support import (
    PlotTestCase,
    assert_errorbar,
    assert_line,
    build_compound,
    no_sampling,
)
from tests.test_state_workers import generated

SOLVER = "rmtpy.theory.transmission.predict_transmission"

BINS = dict(
    edges=np.linspace(-1.2, 1.2, 21), width_edges=np.geomspace(10**-2.5, 10**4.5, 22)
)


def contents(directory):
    return {
        p.relative_to(directory): p.read_bytes()
        for p in directory.rglob("*")
        if p.is_file()
    }


@contextmanager
def offline():
    with (
        no_sampling(),
        patch.object(sampling, "draw", side_effect=AssertionError),
        patch.object(resonances, "solve", side_effect=AssertionError),
        patch.object(WeisskopfReference, "compute", side_effect=AssertionError),
        patch(SOLVER, side_effect=AssertionError),
        patch.object(api, "estimate", side_effect=AssertionError),
        patch.object(api, "predict", side_effect=AssertionError),
    ):
        yield


class ResonanceWeisskopfOverlayTests(PlotTestCase):
    def setUp(self):
        super().setUp()
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def resonance(self, **options):
        return saved(self.root, indices=(1, 2), **options)

    def transmission(self, *, seed=456, count=3, multipliers=(1.0,), theory=False):
        source = tx.saved(self.root, seed=seed, count=count, multipliers=multipliers)
        measured = tx.retained(source, tx.estimate(source))
        model = tx.retained(
            source,
            tx.predict(source, zero_gap=theory, **({"inner_order": 8} if theory else {})),
        )
        return source, dict(
            transmission_id=source.id,
            estimate_id=measured.id,
            prediction_id=model.id,
            transmission_opening=0,
        )

    def cross(self, run, ids, **changes):
        options = dict(store=self.root, resonance_id=run.id, opening=0, **ids)
        identifier = api.compare_transmission(**(options | changes))
        result = api.load(identifier, store=self.root)
        self.assertEqual(result.parent_id, run.id)
        self.assertEqual(result.details["resonance_id"], run.id)
        self.assertEqual(
            result.details["direction"], "transmission over resonance widths"
        )
        for key in ids:
            self.assertEqual(result.details[key], (options | changes)[key])
        return result

    def retain(self, run, result):
        loaded = api.load(api.attach(run, result), store=self.root)
        compare_payload(self, result, loaded)
        return loaded

    def test_theory_availability_matrix_reuse_and_backfill_preserve_measurements(self):
        parent = self.root
        for ready in (False, True):
            with self.subTest(transmission=ready):
                self.root = parent / str(ready)
                run = self.resonance()
                folder = self.root / "objects" / run.id
                before = contents(folder)
                with patch(SOLVER, wraps=predict_transmission) as solver:
                    transmission, dest = self.transmission(theory=ready)
                self.assertEqual(solver.call_count, 1)
                originals = {
                    key: contents(self.root / "objects" / key)
                    for key in (
                        transmission.id,
                        dest["estimate_id"],
                        dest["prediction_id"],
                    )
                }
                first = None
                for available in (False, True):
                    if available:
                        prediction = self.retain(run, scale(run))
                        np.testing.assert_allclose(
                            prediction.values["weisskopf"],
                            prediction.values["transmissions"].sum(axis=0) / (2 * np.pi),
                        )
                    with offline():
                        measured = api.load(dest["estimate_id"], store=self.root)
                        model = api.load(dest["prediction_id"], store=self.root)
                        result = self.cross(run, dest)
                    if first is None:
                        first = result.id
                    self.assertEqual(first, result.id)
                    self.assertEqual(result.retained, 2)
                    self.assertEqual(result.details["realizations"], 3)
                    self.assertEqual(contents(folder), before)
                    for key, value in originals.items():
                        self.assertEqual(contents(self.root / "objects" / key), value)
                    self.assertEqual("cov" in model.values, ready)
                    np.testing.assert_array_equal(
                        result.values["measured"], measured.values["escape"][0, 0]
                    )
                    np.testing.assert_array_equal(
                        result.values["plugin"], measured.values["escape"][1, 0]
                    )
                    np.testing.assert_allclose(
                        result.values["weisskopf"],
                        model.values["T"].sum(axis=1) / (2 * np.pi),
                    )

    def test_resonance_theory_is_required_and_immutable(self):
        run = self.resonance()
        folder = self.root / "objects" / run.id
        original = contents(folder)
        with self.assertRaisesRegex(ValueError, "support"):
            scale(run, nodes=[-0.01, 0.0, 0.01])
        prediction = self.retain(run, scale(run))
        other = self.retain(run, scale(run, rtol=0.0005))
        self.assertNotEqual(other.id, prediction.id)
        with offline():
            self.assertEqual(api.attach(run, prediction), prediction.id)
            compare_payload(self, prediction, api.load(prediction.id, store=self.root))
            with self.assertRaises(ValueError):
                api.attach(run, replace(prediction, values={"weisskopf": np.ones(3)}))
            with self.assertRaises(ValueError):
                api.attach(run, replace(other, id=prediction.id))
        self.assertEqual(contents(folder), original)

    def test_deferred_transmission_completion_and_force(self):
        run = self.resonance()
        source, ids = self.transmission()
        prior = self.cross(run, ids)
        before = contents(self.root / "objects")
        with no_sampling():
            revised = tx.retained(
                source, tx.predict(source, zero_gap=True, inner_order=8)
            )
            self.assertNotEqual(revised.id, ids["prediction_id"])
            other = self.cross(run, ids, prediction_id=revised.id)
            self.assertNotEqual(other.id, prior.id)
            self.assertEqual(self.cross(run, ids).id, prior.id)
            for path, data in before.items():
                self.assertEqual((self.root / "objects" / path).read_bytes(), data)

    def test_effective_strength_matching_and_early_rejection(self):
        base = build_compound()
        run = self.resonance(compound=attrs.evolve(base, couplings=0.1 * base.couplings))
        source, ids = self.transmission(multipliers=(0.1, 1.0))
        narrow = tx.retained(source, tx.predict(source, energies=[0.0]))
        dense = tx.retained(source, tx.predict(source, energies=np.linspace(-1, 1, 51)))
        _, wrong = self.transmission()
        larger = self.resonance(
            compound=attrs.evolve(
                base,
                ensemble=attrs.evolve(base.ensemble, num_majoranas=6),
                couplings=np.ones(3),
            )
        )
        with offline():
            self.assertEqual(self.cross(run, ids).details["transmission_multiplier"], 0.1)
            with self.assertRaisesRegex(ValueError, "cover"):
                self.cross(run, ids, prediction_id=narrow.id)
            overlay = self.cross(run, ids, prediction_id=dense.id)
            np.testing.assert_array_equal(overlay.values["theory_energies"], dense.times)
            np.testing.assert_array_equal(overlay.times, source.plan.energies)
            with self.assertRaisesRegex(ValueError, "matching physical"):
                self.cross(run, wrong)
            with self.assertRaisesRegex(ValueError, "generation"):
                self.cross(larger, ids)
            before = contents(self.root / "objects")
            for changes in (
                dict(prediction_id=wrong["prediction_id"]),
                dict(estimate_id=ids["prediction_id"]),
                dict(transmission_id="0" * 64),
                dict(resonance_id="bad"),
                dict(transmission_opening=1),
                dict(resonance_id=ids["transmission_id"], transmission_id=run.id),
            ):
                with self.assertRaises((ValueError, FileNotFoundError)):
                    self.cross(run, ids, **changes)
            self.assertEqual(contents(self.root / "objects"), before)

    def test_portable_plot_uses_white_points_green_theory_and_physical_energy(self):
        run = self.resonance()
        view = self.retain(run, estimate(run, "complex_histogram", **BINS))
        theory = self.retain(run, scale(run))
        transmission, dest = self.transmission()
        result = self.cross(run, dest)
        width = tx.estimate(transmission)
        _, lone_directory = self.transmission(count=1)
        lone = self.cross(run, lone_directory)
        with offline():
            view, theory, result = [
                api.load(item.id, store=self.root) for item in (view, theory, result)
            ]
            (self.root / "objects").rename(self.root / "detached")
            _, single_ax = plt.subplots()
            api.plot(view, predictions=[lone], axes=single_ax)
            self.assertTrue(np.all(lone.point_status("measured") == "insufficient_draws"))
            self.assertFalse(assert_errorbar(single_ax.containers[-1]).has_yerr)
            for uncertainty in (True, False):
                fig, ax = plt.subplots()
                api.plot(
                    view,
                    predictions=[theory, result],
                    axes=ax,
                    quantity=None if uncertainty else "points",
                )
                path = self.root / f"overlay-{uncertainty}.png"
                fig.savefig(path, dpi=40)
                self.assertGreater(path.stat().st_size, 0)
                self.assertEqual(fig.axes, [ax])
                self.assertEqual(ax.get_xlabel(), "$E / E_0$")
                self.assertEqual(len(ax.xaxis.get_minorticklocs()), 0)
                self.assertEqual(len(ax.yaxis.get_minorticklocs()), 0)
                np.testing.assert_allclose(np.log10(ax.get_ylim()), (-2.5, 4.5))
                curve = next(line for line in ax.lines if line.get_color() == "Lime")
                radius = run.plan.generation.radius
                np.testing.assert_array_equal(curve.get_xdata(), theory.times / radius)
                points = assert_errorbar(ax.containers[-1])
                markers = assert_line(points.lines[0])
                self.assertEqual(markers.get_color(), "White")
                self.assertEqual(markers.get_markersize(), 3)
                self.assertEqual(points.has_yerr, uncertainty)
                moldauer = next(
                    line
                    for line in ax.lines
                    if to_rgba(line.get_color()) == to_rgba("white")
                    and line.get_linestyle() == "--"
                )
                np.testing.assert_array_equal(moldauer.get_xdata(), curve.get_xdata())
                labels = ax.get_legend_handles_labels()[1]
                self.assertIn("Weisskopf theory (gaussian-finite-opening)", labels)
                self.assertIn("Moldauer–Simonius (gaussian-finite-opening)", labels)
                self.assertIn("Weisskopf estimate (Monte Carlo)", labels)
                valid = np.isfinite(width.values["escape"][0, 0]) & (
                    width.values["escape"][0, 0] > 0
                )
                self.assertTrue(valid.any())
                np.testing.assert_array_equal(
                    markers.get_xdata(), width.times[valid] / radius
                )
                np.testing.assert_array_equal(
                    markers.get_ydata(), width.values["escape"][0, 0][valid]
                )

    def test_raw_curve_is_saved_and_unfolded_complex_histograms_are_absent(self):
        run = self.resonance()
        for coordinate in ("fit", "ensemble"):
            with self.assertRaises((TypeError, ValueError)):
                estimate(run, "complex_histogram", coordinate=coordinate, **BINS)
        view = self.retain(run, estimate(run, "complex_histogram", **BINS))
        theory = self.retain(run, scale(run))
        original = contents(self.root / "objects")
        with offline():
            _, ax = plt.subplots()
            api.plot(
                api.load(view.id, store=self.root),
                predictions=[api.load(theory.id, store=self.root)],
                axes=ax,
            )
            labels = ax.get_legend_handles_labels()[1]
            self.assertIn("Weisskopf theory (gaussian-finite-opening)", labels)
            self.assertIn("Moldauer–Simonius (gaussian-finite-opening)", labels)
        self.assertEqual(contents(self.root / "objects"), original)

    def test_transmission_replot_keeps_required_source_reference_unchanged(self):
        source, ids = self.transmission(theory=True)
        original = contents(self.root / "objects")
        with offline():
            measured = api.load(ids["estimate_id"], store=self.root)
            model = api.load(ids["prediction_id"], store=self.root)
            for name in ("T", "escape", "cov"):
                axis = tx.draw(measured, name, [model])
                self.assertTrue(axis.lines)
        self.assertEqual(original, contents(self.root / "objects"))

    def test_aggregation_preserves_reference_counts_and_reuses_its_theory(self):
        first, ids = self.transmission(seed=456)
        second, _ = self.transmission(seed=789)
        pooled = api.save(api.pool([second, first]), store=self.root)
        model = tx.retained(pooled, tx.predict(pooled))
        reference = api.load(ids["prediction_id"], store=self.root)
        self.assertEqual(model.retained, 6)
        self.assertEqual(reference.retained, 3)
        for key in model.values:
            np.testing.assert_array_equal(reference.values[key], model.values[key])

    def test_reference_does_not_change_physical_measurements_or_theory(self):
        run = self.resonance()
        source, ids = self.transmission(theory=True)
        independent, _ = self.transmission(theory=True)
        prior = tx.estimate(source)
        self.cross(run, ids)
        np.testing.assert_array_equal(source.amplitudes, independent.amplitudes)
        compare_payload(self, prior, api.load(ids["estimate_id"], store=self.root))

    def test_calculation_failures_leave_both_saved_runs_unchanged(self):
        run = self.resonance()
        source, ids = self.transmission()
        before = contents(self.root / "objects")
        with (
            patch(
                "rmtpy.theory.comparison.evaluate_scattering_correlations",
                side_effect=RuntimeError("test failure"),
            ),
            self.assertRaisesRegex(RuntimeError, "test failure"),
        ):
            tx.predict(source, zero_gap=True)
        with (
            offline(),
            patch("rmtpy.store._commit", side_effect=RuntimeError("cannot publish")),
            self.assertRaisesRegex(RuntimeError, "cannot publish"),
        ):
            self.cross(run, ids)
        self.assertEqual(contents(self.root / "objects"), before)
        with offline():
            self.cross(run, ids)

    def test_resonance_slurm_workers_share_the_required_reference_once(self):
        spec = ScientificSpec.create(
            simulation="resonances",
            ensemble=dict(name="GOE", N=4, max_degree=0, seed=123),
            simulation_arguments=dict(
                fields=["poles"],
                coordinate="raw",
                contacts=build_compound(),
                multipliers=[1.0],
            ),
            tasks=2,
            realizs=4,
            directory=self.root / "slurm-results",
            plot=False,
        )
        run, report = generated(self.root, "overlay", spec)
        self.assertEqual([len(indices) for indices in report["ranks"]], [2, 2])
        self.assertEqual(len(run.rows), 4)
        self.assertEqual(
            {p.name for p in (Path(run.store) / "objects").iterdir()}, {run.id}
        )
        with (
            patch.object(
                WeisskopfReference, "compute", wraps=WeisskopfReference.compute
            ) as compute,
            no_sampling(),
        ):
            prediction = scale(run)
            key = api.attach(run, prediction)
            restored = api.load(key, store=run.store)
            compare_payload(self, prediction, restored)
            self.assertEqual(restored.retained, 4)
            self.assertEqual(compute.call_count, 1)
