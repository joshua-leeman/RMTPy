"""Raw-only reference reuse, portable overlays, and deferred backfill."""

import os
import tempfile
from copy import deepcopy
from pathlib import Path
from typing import TypedDict
from unittest.mock import patch

import attrs
import numpy as np

from rmtpy.compounds import CompoundEnsemble
from rmtpy.simulations import (
    ResonanceStatisticsSimulation,
    TransmissionCoefficientsSimulation,
    compute_simulation_theory,
)
from rmtpy.simulations.base_plot import Plot
from rmtpy.simulations.resonance_statistics.complex_energy_histogram import (
    ComplexEnergyHistogramPlot,
)
from rmtpy.simulations.resonance_statistics.weisskopf_reference import WeisskopfReference
from rmtpy.simulations.transmission_coefficients.resonance_weisskopf_plot import (
    ResonanceWeisskopfPlot,
)
from rmtpy.simulations.transmission_coefficients.self_consistent_transmission import (
    self_consistent_transmission,
)
from slurm.configuration import ScientificSpec
from slurm.runtime import merge_production, prepare_workspace, run_production_rank
from tests.support import (
    PlotTestCase,
    assert_data_equal,
    assert_errorbar,
    assert_line,
    build_compound,
    build_resonance_simulation,
    no_sampling,
)

SOLVER = (
    "rmtpy.simulations.transmission_coefficients."
    "transmission_coefficients_simulation.predict_transmission"
)


class TransmissionOverrides(TypedDict, total=False):
    compound: CompoundEnsemble
    coupling_multipliers: tuple[float, ...]
    resonance_statistics_manifest: Path


class ResonanceWeisskopfOverlayTests(PlotTestCase):
    root: Path = Path()

    def setUp(self):
        super().setUp()
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name in (
            "raw_transmission_theory.NUM_RAW_THEORY_POINTS",
            "transmission_coefficients.transmission_coefficients_simulation.NUM_THEORY_POINTS",
        ):
            self.enterContext(patch("rmtpy.simulations." + name, 7))

    def resonance(
        self, *, compound: CompoundEnsemble | None = None
    ) -> tuple[ResonanceStatisticsSimulation, Path]:
        run = build_resonance_simulation(
            compound=build_compound(max_degree=1) if compound is None else compound,
            realizs=2,
        )
        run.execute()
        return run, run.save(self.root)

    def transmission(
        self,
        source: Path,
        theory: bool,
        *,
        compound: CompoundEnsemble | None = None,
        coupling_multipliers: tuple[float, ...] = (1.0,),
        resonance_statistics_manifest: Path | None = None,
    ) -> TransmissionCoefficientsSimulation:
        return TransmissionCoefficientsSimulation(
            compound=build_compound(max_degree=1, seed=456)
            if compound is None
            else compound,
            realizs=3,
            channel_indices=(1,),
            correlation_indices=((0, 0, 0, 0),),
            coupling_multipliers=coupling_multipliers,
            compute_theory=theory,
            resonance_statistics_manifest=resonance_statistics_manifest
            if resonance_statistics_manifest is not None
            else source / "manifest.json",
        )

    def test_theory_availability_matrix_reuse_and_backfill_preserve_measurements(self):
        for source_ready, transmission_ready in (
            (True, False),
            (True, True),
        ):
            with self.subTest(source=source_ready, transmission=transmission_ready):
                resonance, source = self.resonance()
                measured_bytes = {
                    data.to_path: (source / data.to_path).read_bytes()
                    for data in resonance
                }
                original_manifest = deepcopy(resonance.manifest)
                run = self.transmission(source, transmission_ready)
                with patch(SOLVER, wraps=self_consistent_transmission) as solver:
                    run.execute()
                self.assertEqual(
                    solver.call_count,
                    int(transmission_ready and not source_ready),
                )
                reference = run.resonance_reference
                self.assertIsNotNone(reference)
                assert reference is not None
                self.assertEqual(reference.histogram.realizs, 2)
                self.assertEqual(run.realizs, 3)
                ready = source_ready or transmission_ready
                self.assertEqual(reference.theory.theory_computed, ready)
                destination = run.save(self.root)
                with no_sampling(), patch(SOLVER, side_effect=AssertionError("Solver")):
                    loaded = TransmissionCoefficientsSimulation.load(destination)
                    restored = ResonanceStatisticsSimulation.load(source)
                assert loaded.resonance_reference is not None
                self.assertEqual(loaded.resonance_reference.theory.theory_computed, ready)
                self.assertEqual(restored.raw_transmission_theory.theory_computed, ready)
                self.assertEqual(
                    restored.manifest.configuration, original_manifest.configuration
                )
                self.assertEqual(restored.manifest.rng, original_manifest.rng)
                self.assertEqual(
                    restored.manifest.execution["execution_time"],
                    original_manifest.execution["execution_time"],
                )
                for relative, before in measured_bytes.items():
                    self.assertEqual((source / relative).read_bytes(), before)
                if ready:
                    theory = reference.theory
                    np.testing.assert_allclose(
                        theory.theory_weisskopf_estimate,
                        theory.theory_transmission_coefficients.sum(axis=0) / (2 * np.pi),
                    )
                if transmission_ready:
                    np.testing.assert_array_equal(
                        run.results[1.0]
                        .transmission_data[0]
                        .theory_transmission_coefficients,
                        reference.theory.prediction(
                            energies=run.theory_energies
                        ).transmission_coefficients[1],
                    )

    def test_resonance_theory_is_required_and_immutable(self):
        run, source = self.resonance()
        before = {
            p.relative_to(source): p.read_bytes()
            for p in source.rglob("*")
            if p.is_file()
        }
        with (
            no_sampling(),
            patch.object(
                WeisskopfReference, "compute", side_effect=AssertionError("Solver")
            ),
        ):
            completed = compute_simulation_theory(source / "manifest.json", replot=False)
            assert isinstance(completed, ResonanceStatisticsSimulation)
            self.assertTrue(completed.raw_transmission_theory.theory_computed)
            forced = compute_simulation_theory(
                source / "manifest.json", replot=False, force=True
            )
            assert isinstance(forced, ResonanceStatisticsSimulation)
            with self.assertRaisesRegex(ValueError, "after sampling"):
                forced.use_weisskopf_reference(forced.raw_transmission_theory)
        for path, content in before.items():
            if (
                path == Path("manifest.json")
                or path == run.raw_buffers.wigner_time_delay_correlations.to_path
            ):
                continue
            self.assertEqual((source / path).read_bytes(), content)
        parameters = run.manifest.configuration["parameters"]
        assert isinstance(parameters, dict)
        self.assertFalse(parameters["compute_theory"])

    def test_deferred_transmission_completion_and_force(self):
        _, source = self.resonance()
        run = self.transmission(source, False)
        run.execute()
        destination = run.save(self.root)
        measured = deepcopy(tuple(run))
        with no_sampling(), patch(SOLVER, wraps=self_consistent_transmission) as solver:
            completed = compute_simulation_theory(
                destination / "manifest.json", replot=False
            )
        self.assertEqual(solver.call_count, 0)
        self.assertTrue(
            ResonanceStatisticsSimulation.load(
                source
            ).raw_transmission_theory.theory_computed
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
        with no_sampling(), patch(SOLVER, wraps=self_consistent_transmission) as solver:
            compute_simulation_theory(
                destination / "manifest.json", replot=False, force=True
            )
        self.assertEqual(solver.call_count, 0)

    def test_effective_strength_matching_and_early_rejection(self):
        base = build_compound(max_degree=1)
        _, source = self.resonance(
            compound=attrs.evolve(base, couplings=0.1 * base.couplings)
        )
        run = self.transmission(source, True, coupling_multipliers=(0.1, 1.0))
        with patch(SOLVER, wraps=self_consistent_transmission) as solver:
            run.execute()
        assert run.resonance_reference is not None
        self.assertEqual(run.resonance_reference.coupling_multiplier, 0.1)
        self.assertEqual(solver.call_count, 1)
        invalid_settings: tuple[TransmissionOverrides, ...] = (
            TransmissionOverrides(coupling_multipliers=(1.0,)),
            TransmissionOverrides(compound=build_compound(max_degree=0)),
            TransmissionOverrides(
                resonance_statistics_manifest=source / "not_manifest.json"
            ),
        )
        for options in invalid_settings:
            invalid = self.transmission(source, False, **options)
            with no_sampling(), self.assertRaises((ValueError, FileNotFoundError)):
                invalid.execute()

    def test_portable_plot_uses_white_points_green_theory_and_physical_energy(self):
        _, source = self.resonance()
        run = self.transmission(source, False)
        run.execute()
        destination = run.save(self.root)
        source.rename(source.with_name(source.name + "-moved"))
        with no_sampling(), patch(SOLVER, side_effect=AssertionError("Solver")):
            loaded = TransmissionCoefficientsSimulation.load(destination)
            loaded.plot(destination, show_uncertainty=False)
        reference = loaded.resonance_reference
        assert reference is not None
        self.assertTrue(
            (
                destination
                / reference.directory(loaded._reference_run)
                / "complex_energy_histogram_plot.png"
            ).is_file()
        )
        width = loaded.results[1.0].weisskopf_data
        for uncertainty in (True, False):
            plot = ResonanceWeisskopfPlot(
                data=reference.histogram,
                context=reference.manifest,
                raw_theory=reference.theory,
                weisskopf_data=width,
                show_uncertainty=uncertainty,
                dpi=40,
                overwrite=True,
            )
            plot.plot(self.root)
            self.assertEqual(plot.fig.axes, [plot.ax])
            self.assertEqual(plot.ax.get_xlabel(), "$E / E_0$")
            self.assertEqual(len(plot.ax.xaxis.get_minorticklocs()), 0)
            self.assertEqual(len(plot.ax.yaxis.get_minorticklocs()), 0)
            np.testing.assert_allclose(np.log10(plot.ax.get_ylim()), (-2.5, 4.5))
            curve = next(line for line in plot.ax.lines if line.get_color() == "Lime")
            np.testing.assert_array_equal(
                np.asarray(curve.get_xdata()),
                reference.theory.theory_energies / plot.compound.ensemble.spectral_radius,
            )
            points = assert_errorbar(plot.ax.containers[-1])
            self.assertEqual(assert_line(points.lines[0]).get_color(), "White")
            self.assertEqual(assert_line(points.lines[0]).get_markersize(), 3)
            self.assertEqual(points.has_yerr, uncertainty)
            self.assertIn(
                "Weisskopf theory (finite-opening Gaussian)", plot._rendered_legend.labels
            )
            moldauer_simonius = next(
                line for line in plot.ax.lines if line.get_color() == "#FFFFFF"
            )
            np.testing.assert_array_equal(
                np.asarray(moldauer_simonius.get_xdata()), np.asarray(curve.get_xdata())
            )
            self.assertEqual(moldauer_simonius.get_linestyle(), "--")
            self.assertIn(
                "Moldauer–Simonius theory (finite-opening Gaussian)",
                plot._rendered_legend.labels,
            )
            self.assertIn(
                "Weisskopf estimate (Monte Carlo)", plot._rendered_legend.labels
            )
            valid = np.isfinite(width.weisskopf_estimate) & (width.weisskopf_estimate > 0)
            np.testing.assert_array_equal(
                np.asarray(assert_line(points.lines[0]).get_xdata()),
                width.energies[valid] / plot.compound.ensemble.spectral_radius,
            )
            np.testing.assert_array_equal(
                np.asarray(assert_line(points.lines[0]).get_ydata()),
                width.weisskopf_estimate[valid],
            )

    def test_raw_curve_is_saved_and_unfolded_complex_histograms_are_absent(self):
        run, source = self.resonance()
        for buffers in (run.wgt_unfolded_buffers, *run.var_unfolded_buffers):
            self.assertFalse(hasattr(buffers, "complex_energies"))
            self.assertFalse(hasattr(buffers, "resonance_widths"))
        archive = source / run.raw_transmission_theory.to_path
        saved_reference = archive.read_bytes()
        with (
            no_sampling(),
            patch(SOLVER, side_effect=AssertionError("Solver")),
            patch.object(
                WeisskopfReference, "compute", side_effect=AssertionError("Solver")
            ),
            patch.object(Plot, "finish_plot"),
        ):
            restored = ResonanceStatisticsSimulation.load(source)
            plot = ComplexEnergyHistogramPlot(
                data=restored.raw_buffers.complex_energies,
                context=restored.manifest,
                raw_theory=restored.raw_transmission_theory,
            )
            plot.plot("unused")
        self.assertIn(
            "Weisskopf theory (finite-opening Gaussian)", plot._rendered_legend.labels
        )
        self.assertIn(
            "Moldauer–Simonius theory (finite-opening Gaussian)",
            plot._rendered_legend.labels,
        )
        self.assertEqual(archive.read_bytes(), saved_reference)

    def test_transmission_replot_keeps_required_source_reference_unchanged(self):
        run, source = self.resonance()
        before = {data.to_path: (source / data.to_path).read_bytes() for data in run}
        table = (source / run.raw_transmission_theory.to_path).read_bytes()
        transmission = self.transmission(source, True)
        transmission.execute()
        destination = transmission.save(self.root)
        with no_sampling(), patch(SOLVER, side_effect=AssertionError("Solver")):
            compute_simulation_theory(destination / "manifest.json", replot=False)
        self.assertEqual(
            (source / run.raw_transmission_theory.to_path).read_bytes(), table
        )
        for path, content in before.items():
            self.assertEqual((source / path).read_bytes(), content)

    def test_aggregation_preserves_reference_counts_and_reuses_its_theory(self):
        resonance, source = self.resonance()
        jobs = self.root / "jobs"
        for rank in range(2):
            run = self.transmission(
                source, False, compound=build_compound(max_degree=1, seed=rank)
            )
            run.execute()
            run.save(jobs / f"job_{rank}_outputs")
        with no_sampling(), patch(SOLVER, wraps=self_consistent_transmission) as solver:
            pooled = TransmissionCoefficientsSimulation.aggregate(
                jobs, compute_theory=True
            )
        self.assertEqual(solver.call_count, 0)
        self.assertEqual(pooled.realizs, 6)
        assert pooled.resonance_reference is not None
        assert_data_equal(
            self,
            resonance.raw_buffers.complex_energies,
            pooled.resonance_reference.histogram,
        )
        destination = pooled.save(self.root)
        loaded = TransmissionCoefficientsSimulation.load(destination)
        assert loaded.resonance_reference is not None
        self.assertEqual(loaded.resonance_reference.histogram.realizs, 2)

    def test_reference_does_not_change_physical_measurements_or_theory(self):
        _, source = self.resonance()
        with_reference = self.transmission(source, True)
        without_reference = attrs.evolve(
            with_reference,
            compound=build_compound(max_degree=1, seed=456),
            resonance_statistics_manifest=None,
        )
        with_reference.execute()
        without_reference.execute()
        for actual, expected in zip(
            with_reference.results[1.0],
            without_reference.results[1.0],
            strict=True,
        ):
            assert_data_equal(self, actual, expected)

    def test_calculation_failures_leave_both_saved_runs_unchanged(self):
        resonance, source = self.resonance()
        run = self.transmission(source, False)
        run.execute()
        destination = run.save(self.root)
        paths = [
            p for root in (source, destination) for p in root.rglob("*") if p.is_file()
        ]
        before = {p: p.read_bytes() for p in paths}
        with (
            patch.object(
                TransmissionCoefficientsSimulation,
                "_compute_correlation_theory",
                side_effect=RuntimeError("test failure"),
            ),
            self.assertRaisesRegex(RuntimeError, "test failure"),
        ):
            compute_simulation_theory(
                destination / "manifest.json", replot=False, force=True
            )
        for path, content in before.items():
            self.assertEqual(path.read_bytes(), content)

    def test_resonance_slurm_workers_share_the_required_reference_once(self):
        spec = ScientificSpec.create(
            simulation="resonance-statistics",
            ensemble={"name": "GOE", "N": 4, "max_degree": 0, "seed": 123},
            compound={"Nf": 1, "v": 0.7},
            simulation_arguments={
                "epsilon_over_d": [-0.4, 0.0, 0.4],
                "theory_epsilon_over_d": [-0.4, 0.0, 0.4],
                "theory_inner_order": 16,
            },
            realizs_per_task=2,
            tasks=2,
            directory=self.root / "slurm-results",
            plot=False,
        )
        workspace = prepare_workspace(self.root / "work", spec)
        workers = []
        with patch.object(
            WeisskopfReference, "compute", wraps=WeisskopfReference.compute
        ) as compute:
            for rank in range(2):
                with (
                    patch.dict(os.environ, SLURM_PROCID=str(rank), SLURM_NTASKS="2"),
                    patch.object(
                        ResonanceStatisticsSimulation,
                        "_compute_theory",
                        side_effect=AssertionError("Repeated theory"),
                    ),
                ):
                    destination = run_production_rank(workspace)
                worker = ResonanceStatisticsSimulation.load(destination)
                self.assertTrue(worker.raw_transmission_theory.theory_computed)
                self.assertEqual(worker.manifest.execution["theory_status"], "pending")
                self.assertFalse(worker.compute_theory)
                workers.append(worker)
            self.assertEqual(compute.call_count, 1)
            with no_sampling():
                destination = merge_production(workspace)
            self.assertEqual(compute.call_count, 1)
        restored = ResonanceStatisticsSimulation.load(destination)
        self.assertEqual(restored.realizs, 4)
        assert_data_equal(
            self, workers[0].raw_transmission_theory, restored.raw_transmission_theory
        )
        parameters = restored.manifest.configuration["parameters"]
        assert isinstance(parameters, dict)
        self.assertTrue(parameters["compute_theory"])
        self.assertEqual(restored.manifest.execution["theory_status"], "complete")
