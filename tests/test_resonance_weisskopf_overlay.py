import tempfile
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import attrs
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgba

from rmtpy import api, sampling
from rmtpy.families import resonances
from rmtpy.simulations import (
    TransmissionCoefficientsSimulation,
    compute_simulation_theory,
)
from rmtpy.simulations.resonance_statistics.weisskopf_reference import WeisskopfReference
from rmtpy.simulations.transmission_coefficients.transmission_coefficients_theory import (
    predict_transmission,
)
from slurm.configuration import ScientificSpec
from tests.resonance_support import compare_payload, estimate, saved, scale
from tests.support import (
    PlotTestCase,
    assert_data_equal,
    assert_errorbar,
    assert_line,
    build_compound,
    no_sampling,
)
from tests.test_state_workers import generated

SOLVER = (
    "rmtpy.simulations.transmission_coefficients."
    "transmission_coefficients_simulation.predict_transmission"
)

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
        for name in (
            "raw_transmission_theory.NUM_RAW_THEORY_POINTS",
            "transmission_coefficients.transmission_coefficients_simulation.NUM_THEORY_POINTS",
        ):
            self.enterContext(patch("rmtpy.simulations." + name, 7))

    def resonance(self, **options):
        return saved(self.root, indices=(1, 2), **options)

    def transmission(
        self, *, theory=False, seed=456, count=3, multipliers=(1.0,), folder=None
    ):
        run = TransmissionCoefficientsSimulation(
            compound=build_compound(seed=seed),
            realizs=count,
            channel_indices=(1,),
            correlation_indices=((0, 0, 0, 0),),
            coupling_multipliers=multipliers,
            compute_theory=theory,
        )
        run.execute()
        return run, run.save(self.root if folder is None else folder)

    def cross(self, run, directory, **changes):
        options = dict(
            store=self.root,
            resonance_id=run.id,
            opening=0,
            transmission_directory=directory,
            source_id=api.transmission_id(directory),
        )
        identifier = api.compare_transmission(**(options | changes))
        result = api.load(identifier, store=self.root)
        self.assertEqual(result.parent_id, run.id)
        self.assertEqual(result.details["resonance_id"], run.id)
        self.assertEqual(
            result.details["direction"], "transmission over resonance widths"
        )
        self.assertEqual(result.details["transmission_id"], options["source_id"])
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
                original = contents(dest)
                first = None
                for available in (False, True):
                    if available:
                        prediction = self.retain(run, scale(run))
                        np.testing.assert_allclose(
                            prediction.values["weisskopf"],
                            prediction.values["transmissions"].sum(axis=0) / (2 * np.pi),
                        )
                    with offline():
                        loaded = TransmissionCoefficientsSimulation.load(dest)
                        restored = api.load(run.id, store=self.root)
                        result = self.cross(run, dest)
                    if available:
                        self.assertEqual(result.id, first)
                    else:
                        first = result.id
                    self.assertEqual(restored.plan, run.plan)
                    self.assertEqual(restored.membership, run.membership)
                    self.assertEqual(result.retained, 2)
                    self.assertEqual(result.details["realizations"], 3)
                    self.assertEqual(contents(folder), before)
                    self.assertEqual(contents(dest), original)
                    raw = loaded.results[1.0]
                    self.assertEqual(raw.correlation_data.theory_computed, ready)
                    np.testing.assert_array_equal(
                        result.values["measured"], raw.weisskopf_data.weisskopf_estimate
                    )
                    np.testing.assert_array_equal(
                        result.values["weisskopf"],
                        raw.correlation_data.theory_transmission_coefficients.sum(axis=0)
                        / (2 * np.pi),
                    )
                    np.testing.assert_array_equal(
                        transmission.results[1.0]
                        .transmission_data[0]
                        .theory_transmission_coefficients,
                        raw.correlation_data.theory_transmission_coefficients[1],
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
        transmission, dest = self.transmission()
        prior = self.cross(run, dest)
        source = api.transmission_id(dest)
        measured = deepcopy(tuple(transmission))
        with offline():
            for force in (False, True):
                completed = compute_simulation_theory(
                    dest / "manifest.json", replot=False, force=force
                )
                for before, after in zip(measured, completed, strict=True):
                    for name in (
                        "scattering_diagonal_sum",
                        "realiz_feature_mean",
                        "realiz_cross_products",
                    ):
                        if hasattr(before, name):
                            np.testing.assert_array_equal(
                                getattr(before, name), getattr(after, name)
                            )
                self.assertNotEqual(api.transmission_id(dest), source)
                with self.assertRaisesRegex(ValueError, "Stale"):
                    self.cross(run, dest, source_id=source)
                replacement = self.cross(run, dest)
                self.assertNotEqual(replacement.id, prior.id)
                with self.assertRaisesRegex(ValueError, "committed ID"):
                    api.attach(run, replace(replacement, id=prior.id))
                compare_payload(self, prior, api.load(prior.id, store=self.root))
                np.testing.assert_equal(
                    prior.values["measured"], replacement.values["measured"]
                )
                source = api.transmission_id(dest)
                prior = replacement

    def test_effective_strength_matching_and_early_rejection(self):
        base = build_compound()
        run = self.resonance(compound=attrs.evolve(base, couplings=0.1 * base.couplings))
        transmission, dest = self.transmission(multipliers=(0.1, 1.0))
        _, wrong = self.transmission()
        larger = self.resonance(
            compound=attrs.evolve(
                base,
                ensemble=attrs.evolve(base.ensemble, num_majoranas=6),
                couplings=np.ones(3),
            )
        )
        with offline():
            result = self.cross(run, dest)
            self.assertEqual(result.details["transmission_multiplier"], 0.1)
            with self.assertRaisesRegex(ValueError, "matching physical opening"):
                self.cross(run, wrong)
            with self.assertRaisesRegex(ValueError, "generation"):
                self.cross(larger, dest)
            with self.assertRaisesRegex(ValueError, "Stale"):
                self.cross(run, wrong, source_id=api.transmission_id(dest))
            before = contents(self.root / "objects")
            for options in (
                dict(source_id="0" * 64),
                dict(resonance_id="bad"),
                dict(resonance_id=api.transmission_id(dest), source_id=run.id),
                dict(resonance_id=result.id),
                dict(transmission_directory=dest / "missing"),
            ):
                with (
                    self.subTest(options=options),
                    self.assertRaises((ValueError, FileNotFoundError)),
                ):
                    self.cross(run, dest, **options)
            width = transmission.results[0.1].weisskopf_data
            object.__setattr__(width, "theory_energies", width.theory_energies[1:-1])
            with (
                patch.object(
                    TransmissionCoefficientsSimulation, "load", return_value=transmission
                ),
                self.assertRaisesRegex(ValueError, "support"),
            ):
                self.cross(run, dest)
            self.assertEqual(before, contents(self.root / "objects"))

    def test_portable_plot_uses_white_points_green_theory_and_physical_energy(self):
        run = self.resonance()
        view = self.retain(run, estimate(run, "complex_histogram", **BINS))
        theory = self.retain(run, scale(run))
        transmission, dest = self.transmission()
        result = self.cross(run, dest)
        width = transmission.results[1.0].weisskopf_data
        _, lone_directory = self.transmission(count=1, folder=self.root / "single")
        lone = self.cross(run, lone_directory)
        lone_directory.rename(self.root / "single-moved")
        dest.rename(self.root / "moved")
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
                valid = np.isfinite(width.weisskopf_estimate) & (
                    width.weisskopf_estimate > 0
                )
                self.assertTrue(valid.any())
                np.testing.assert_array_equal(
                    markers.get_xdata(), width.energies[valid] / radius
                )
                np.testing.assert_array_equal(
                    markers.get_ydata(), width.weisskopf_estimate[valid]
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
        run = self.resonance()
        theory = self.retain(run, scale(run))
        view = self.retain(run, estimate(run, "complex_histogram", **BINS))
        _, dest = self.transmission(theory=True)
        result = self.cross(run, dest)
        before = contents(self.root / "objects")
        with offline():
            compute_simulation_theory(dest / "manifest.json", replot=False)
            _, ax = plt.subplots()
            api.plot(view, predictions=[theory, result], axes=ax)
        self.assertEqual(before, contents(self.root / "objects"))

    def test_aggregation_preserves_reference_counts_and_reuses_its_theory(self):
        run = self.resonance()
        view = self.retain(run, estimate(run, "complex_histogram", **BINS))
        jobs = self.root / "jobs"
        for rank in range(2):
            self.transmission(folder=jobs / f"job_{rank}_outputs", seed=rank)
        with offline():
            pooled = TransmissionCoefficientsSimulation.aggregate(
                jobs, compute_theory=True
            )
            self.assertEqual(pooled.realizs, 6)
            dest = pooled.save(self.root)
            result = self.cross(run, dest)
            self.assertEqual(result.retained, 2)
            self.assertEqual(result.details["realizations"], 6)
            compare_payload(self, view, api.load(view.id, store=self.root))
            loaded = TransmissionCoefficientsSimulation.load(dest)
            assert_data_equal(
                self,
                pooled.results[1.0].weisskopf_data,
                loaded.results[1.0].weisskopf_data,
            )
            np.testing.assert_array_equal(
                result.values["measured"],
                loaded.results[1.0].weisskopf_data.weisskopf_estimate,
            )

    def test_reference_does_not_change_physical_measurements_or_theory(self):
        run = self.resonance()
        _, dest = self.transmission(theory=True)
        independent, _ = self.transmission(theory=True, folder=self.root / "control")
        before = contents(dest)
        with offline():
            self.cross(run, dest)
            loaded = TransmissionCoefficientsSimulation.load(dest)
        self.assertEqual(contents(dest), before)
        for actual, expected in zip(
            loaded.results[1.0], independent.results[1.0], strict=True
        ):
            assert_data_equal(self, actual, expected)

    def test_calculation_failures_leave_both_saved_runs_unchanged(self):
        run = self.resonance()
        _, dest = self.transmission()
        before = contents(self.root / "objects")
        original = contents(dest)
        with (
            patch.object(
                TransmissionCoefficientsSimulation,
                "_compute_correlation_theory",
                side_effect=RuntimeError("test failure"),
            ),
            self.assertRaisesRegex(RuntimeError, "test failure"),
        ):
            compute_simulation_theory(dest / "manifest.json", replot=False, force=True)
        with (
            offline(),
            patch("rmtpy.store._commit", side_effect=RuntimeError("cannot publish")),
            self.assertRaisesRegex(RuntimeError, "cannot publish"),
        ):
            self.cross(run, dest)
        for path, data in original.items():
            self.assertEqual((dest / path).read_bytes(), data)
        self.assertEqual(contents(self.root / "objects"), before)
        with offline():
            self.cross(run, dest)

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
