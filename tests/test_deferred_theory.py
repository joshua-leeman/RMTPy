"""Deferred references preserve sampling results and update saved runs in place."""

import fcntl
import json
import os
import tempfile
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from typing import cast
from unittest.mock import patch

import attrs
import numpy as np

from rmtpy.simulations import (
    ElasticEnhancementFactorSimulation,
    ScatteringCorrelationsSimulation,
    Simulation,
    TransmissionCoefficientsSimulation,
    compute_simulation_theory,
)
from rmtpy.simulations.base_data import Data
from rmtpy.simulations.elastic_enhancement_factor.elastic_enhancement_factor_data import (
    ElasticEnhancementFactorData,
)
from rmtpy.simulations.enums import ExecutionState
from rmtpy.simulations.scattering_correlations.scattering_correlations.scattering_correlations_data import (
    ScatteringCorrelationsData,
)
from rmtpy.simulations.theory_lifecycle import theory_fields
from rmtpy.simulations.transmission_coefficients.transmission_coefficients import (
    TransmissionCoefficientsData,
)
from rmtpy.simulations.transmission_coefficients.weisskopf_estimate import (
    WeisskopfEstimateData,
)
from rmtpy.simulations.transmission_coefficients.zero_separation_correlations import (
    ZeroSeparationCorrelationsData,
)
from slurm.configuration import ScientificSpec
from slurm.runtime import merge_production, prepare_workspace, run_production_rank
from tests import test_elastic_enhancement_factor as enhancement_support
from tests.scattering_support import build_scattering_simulation
from tests.support import (
    PlotTestCase,
    assert_data_equal,
    no_references,
    no_sampling,
)
from tests.test_elastic_enhancement_factor import build as enhancement
from tests.test_physical_scattering import build_transmission as transmission

THEORY_SIMULATIONS = (
    ElasticEnhancementFactorSimulation,
    ScatteringCorrelationsSimulation,
    TransmissionCoefficientsSimulation,
)

type DeferredSimulation = (
    ElasticEnhancementFactorSimulation
    | ScatteringCorrelationsSimulation
    | TransmissionCoefficientsSimulation
)
type TheoryData = (
    ElasticEnhancementFactorData
    | ScatteringCorrelationsData
    | TransmissionCoefficientsData
    | WeisskopfEstimateData
    | ZeroSeparationCorrelationsData
)


def assert_theory_data(data: Data) -> TheoryData:
    assert isinstance(
        data,
        (
            ElasticEnhancementFactorData,
            ScatteringCorrelationsData,
            TransmissionCoefficientsData,
            WeisskopfEstimateData,
            ZeroSeparationCorrelationsData,
        ),
    )
    return data


class DeferredTheoryTests(PlotTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(
            patch(
                "rmtpy.simulations.transmission_coefficients.transmission_coefficients_simulation.NUM_THEORY_POINTS",
                7,
            )
        )

    def factories(self) -> tuple[Callable[[], DeferredSimulation], ...]:
        return (
            lambda: build_scattering_simulation(realizs=4),
            lambda: enhancement(degree=1, realizs=4),
            lambda: transmission(degree=1, realizs=4),
        )

    def forbid_repeated_transmission(self, simulation):
        # Enhancement also needs new transmission inputs outside the mandatory
        # grid to extend its parametric plot. Its saved mandatory phase is reused.
        target = (
            "rmtpy.simulations.elastic_enhancement_factor.elastic_enhancement_factor_simulation.ElasticEnhancementFactorSimulation._compute_transmission_theory"
            if isinstance(simulation, ElasticEnhancementFactorSimulation)
            else "rmtpy.simulations.transmission_coefficients.transmission_coefficients_theory.PreparedTransmission.predict"
        )
        return patch(
            target, side_effect=AssertionError("Repeated transmission calculation")
        )

    def measured_snapshot(self, simulation: Simulation) -> dict[Path, dict[str, object]]:
        return {
            data.to_path: {
                field.name: deepcopy(getattr(data, field.name))
                for field in attrs.fields(type(data))
                if field.name not in set(theory_fields(data)) | {"theory_computed"}
            }
            for data in simulation
        }

    def assert_measured(
        self, snapshot: Mapping[Path, Mapping[str, object]], simulation: Simulation
    ) -> None:
        for data in simulation:
            for name, value in snapshot[data.to_path].items():
                np.testing.assert_equal(getattr(data, name), value, err_msg=name)

    def run_deferred(
        self, factory: Callable[[], DeferredSimulation], root: str | Path
    ) -> tuple[DeferredSimulation, Path]:
        simulation = attrs.evolve(factory(), compute_theory=False)
        with no_references():
            simulation.execute()
        self.assertEqual(simulation.execution_state, ExecutionState.COMPLETE)
        self.assertEqual(simulation.manifest.execution["theory_status"], "pending")
        self.assertTrue(
            all(
                not assert_theory_data(data).theory_computed
                for data in simulation._theory_data()
            )
        )
        self.assertEqual(
            simulation.manifest.execution["transmission_theory_status"], "complete"
        )
        for data in simulation._transmission_theory_data():
            data = assert_theory_data(data)
            self.assertTrue(
                getattr(data, "transmission_theory_computed", data.theory_computed)
            )
        return simulation, simulation.save(root)

    def test_all_families_defer_then_match_inline_without_statistics_or_sampling(self):
        for factory in self.factories():
            with self.subTest(factory=factory), tempfile.TemporaryDirectory() as root:
                inline = factory()
                inline.execute()
                deferred, directory = self.run_deferred(factory, root)
                self.assertEqual(inline.to_path, deferred.to_path)
                self.assertEqual(
                    inline.manifest.rng["sequences"], deferred.manifest.rng["sequences"]
                )
                measured = self.measured_snapshot(deferred)
                metadata = deepcopy(deferred.manifest)
                with ExitStack() as stack:
                    stack.enter_context(no_sampling())
                    stack.enter_context(self.forbid_repeated_transmission(deferred))
                    for cls in {type(data) for data in deferred}:
                        stack.enter_context(
                            patch.object(
                                cls,
                                "compute_statistics",
                                side_effect=AssertionError("Repeated statistics"),
                            )
                        )
                    completed = compute_simulation_theory(
                        directory / "manifest.json", replot=False
                    )
                assert isinstance(completed, THEORY_SIMULATIONS)
                self.assertFalse(completed.compute_theory)
                self.assertEqual(
                    completed.manifest.execution["theory_status"], "complete"
                )
                for data in completed:
                    self.assertTrue(assert_theory_data(data).theory_computed)
                self.assertEqual(completed.manifest.configuration, metadata.configuration)
                self.assertEqual(completed.manifest.rng, metadata.rng)
                for key in ("execution_state", "execution_time", "statistics_seconds"):
                    self.assertEqual(
                        completed.manifest.execution[key], metadata.execution[key]
                    )
                self.assert_measured(measured, completed)
                for expected, actual in zip(inline, completed, strict=True):
                    assert_data_equal(self, expected, actual)
                if isinstance(completed, ElasticEnhancementFactorSimulation):
                    assert isinstance(inline, ElasticEnhancementFactorSimulation)
                    assert completed.plot_references is not None
                    assert inline.plot_references is not None
                    assert_data_equal(
                        self, inline.plot_references, completed.plot_references
                    )
                with no_references(), no_sampling():
                    restored = Simulation.load(directory)
                    repeated = compute_simulation_theory(
                        directory / "manifest.json", replot=False
                    )
                self.assertEqual(repeated.manifest, completed.manifest)
                for expected, actual in zip(completed, restored, strict=True):
                    assert_data_equal(self, expected, actual)

    def test_forced_correlation_completion_reuses_mandatory_transmission_references(self):
        for factory in self.factories():
            with self.subTest(factory=factory), tempfile.TemporaryDirectory() as root:
                run, directory = self.run_deferred(factory, root)
                before = self.measured_snapshot(run)
                with (
                    no_sampling(),
                    self.forbid_repeated_transmission(run),
                ):
                    completed = compute_simulation_theory(
                        directory / "manifest.json", force=True, replot=False
                    )
                self.assert_measured(before, completed)
                self.assertEqual(
                    completed.manifest.execution["transmission_theory_status"], "complete"
                )

    def test_pending_transmission_phase_is_not_a_valid_saved_run(self):
        with tempfile.TemporaryDirectory() as root:
            _, directory = self.run_deferred(self.factories()[0], root)
            path = directory / "manifest.json"
            manifest = json.loads(path.read_text())
            manifest["execution"]["transmission_theory_status"] = "pending"
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "transmission references"):
                Simulation.load(directory)

    def test_required_transmission_failure_is_not_deferred(self):
        run = attrs.evolve(self.factories()[0](), compute_theory=False)
        with (
            patch(
                "rmtpy.simulations.scattering_theory.predict_transmission",
                side_effect=RuntimeError("required prediction failed"),
            ),
            self.assertRaisesRegex(RuntimeError, "required prediction failed"),
        ):
            run.execute()
        self.assertEqual(run.execution_state, ExecutionState.FAILED)

    def test_force_recomputes_without_changing_measured_results(self):
        with tempfile.TemporaryDirectory() as root:
            _, directory = self.run_deferred(self.factories()[0], root)
            completed = compute_simulation_theory(
                directory / "manifest.json", replot=False
            )
            assert isinstance(completed, ScatteringCorrelationsSimulation)
            measured = self.measured_snapshot(completed)
            original = type(completed)._compute_theory
            with patch.object(
                type(completed), "_compute_theory", autospec=True, side_effect=original
            ) as theory:
                forced = compute_simulation_theory(
                    directory / "manifest.json", force=True, replot=False
                )
            theory.assert_called_once()
            self.assert_measured(measured, forced)

    def test_calculation_failure_leaves_pending_or_completed_archives_unchanged(self):
        for factory in self.factories():
            for ready in (False, True):
                with (
                    self.subTest(factory=factory, ready=ready),
                    tempfile.TemporaryDirectory() as root,
                ):
                    run, directory = self.run_deferred(factory, root)
                    if ready:
                        compute_simulation_theory(
                            directory / "manifest.json", replot=False
                        )
                    files = [
                        directory / "manifest.json",
                        *(directory / data.to_path for data in run),
                    ]
                    before = {path: path.read_bytes() for path in files}

                    def fail(simulation):
                        data = simulation._theory_data()[0]
                        next(
                            getattr(data, name)
                            for name in theory_fields(data)
                            if isinstance(getattr(data, name), np.ndarray)
                        )[:] = 42
                        raise RuntimeError("Failed integration")

                    with (
                        patch.object(
                            type(run), "_compute_theory", autospec=True, side_effect=fail
                        ),
                        self.assertRaisesRegex(RuntimeError, "Failed integration"),
                    ):
                        compute_simulation_theory(
                            directory / "manifest.json", force=True, replot=False
                        )
                    for path, contents in before.items():
                        self.assertEqual(path.read_bytes(), contents)
                    restored = Simulation.load(directory)
                    self.assertEqual(
                        restored.manifest.execution["theory_status"],
                        "complete" if ready else "pending",
                    )

    def test_plot_failure_keeps_theory_and_retry_reuses_it(self):
        with tempfile.TemporaryDirectory() as root:
            run, directory = self.run_deferred(self.factories()[1], root)
            with (
                patch.object(
                    type(run), "plot", side_effect=ValueError("Rendering failed")
                ),
                self.assertRaisesRegex(RuntimeError, "Theory is saved"),
            ):
                compute_simulation_theory(directory / "manifest.json")
            restored = Simulation.load(directory)
            self.assertEqual(restored.manifest.execution["theory_status"], "complete")
            with no_references(), patch.object(type(run), "plot") as plot:
                compute_simulation_theory(
                    directory / "manifest.json", show_uncertainty=False
                )
            plot.assert_called_once_with(
                directory.resolve(), show_uncertainty=False, overwrite=True
            )

    def test_lock_excludes_simultaneous_completion_and_releases_after_failure(self):
        with tempfile.TemporaryDirectory() as root:
            run, directory = self.run_deferred(self.factories()[0], root)
            with (directory / ".theory.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with (
                    patch.object(type(run), "_compute_theory") as theory,
                    self.assertRaisesRegex(RuntimeError, "already active"),
                ):
                    compute_simulation_theory(directory / "manifest.json", replot=False)
                theory.assert_not_called()
                fcntl.flock(lock, fcntl.LOCK_UN)
            with (
                patch.object(
                    type(run), "_compute_theory", side_effect=RuntimeError("test")
                ),
                self.assertRaises(RuntimeError),
            ):
                compute_simulation_theory(directory / "manifest.json", replot=False)
            compute_simulation_theory(directory / "manifest.json", replot=False)

    def test_valid_undefined_enhancement_counts_as_completed(self):
        with tempfile.TemporaryDirectory() as root:

            def factory():
                return attrs.evolve(
                    enhancement(degree=0, realizs=3),
                    compound=attrs.evolve(enhancement().compound, couplings=[0, 1, 1, 1]),
                    channel_pairs=((0, 1),),
                )

            _, directory = self.run_deferred(factory, root)
            result = compute_simulation_theory(directory / "manifest.json", replot=False)
            assert isinstance(result, ElasticEnhancementFactorSimulation)
            self.assertTrue(all(data.theory_computed for data in result))
            self.assertTrue(np.all(np.isnan(result.data.theory_enhancement)))
            with no_references():
                compute_simulation_theory(directory / "manifest.json", replot=False)

    def test_aggregation_reuses_theory(self):
        for factory in self.factories():
            with self.subTest(factory=factory), tempfile.TemporaryDirectory() as root:
                sources = []
                for index in range(2):
                    template = factory()
                    first = index * template.realizs + 1
                    run = attrs.evolve(
                        template, indices=range(first, first + template.realizs)
                    )
                    run.execute()
                    run.save(Path(root) / f"job_{index}_outputs")
                    sources.append(run)
                with no_references(), no_sampling():
                    aggregate = Simulation.aggregate(root)
                self.assertTrue(aggregate.manifest.execution["theory_reused"])
                self.assertEqual(aggregate.manifest.execution["theory_seconds"], 0)
                for expected, data in zip(sources[0], aggregate, strict=True):
                    for name in theory_fields(data):
                        np.testing.assert_equal(
                            getattr(data, name), getattr(expected, name)
                        )
                path = aggregate.save(Path(root) / "combined")
                self.assertEqual(
                    Simulation.load(path).manifest.execution["theory_status"], "complete"
                )

    def test_aggregation_pending_override_and_mixed_execution_policies(self):
        for policies in ((False, False), (False, True)):
            with tempfile.TemporaryDirectory() as root:
                for index, policy in enumerate(policies):
                    run = attrs.evolve(
                        enhancement(degree=0, realizs=3, seed=42 + index),
                        compute_theory=policy,
                    )
                    run.execute()
                    run.save(Path(root) / f"job_{index}_outputs")
                if len(set(policies)) == 1:
                    with no_references():
                        pending = Simulation.aggregate(root)
                    self.assertEqual(
                        pending.manifest.execution["theory_status"], "pending"
                    )
                    done = Simulation.aggregate(root, compute_theory=True)
                    self.assertEqual(done.manifest.execution["theory_status"], "complete")
                else:
                    with self.assertRaisesRegex(ValueError, "Mixed theory policies"):
                        Simulation.aggregate(root)
                    with no_references():
                        reused = Simulation.aggregate(root, compute_theory=False)
                    assert isinstance(reused, ElasticEnhancementFactorSimulation)
                    self.assertEqual(
                        reused.manifest.execution["theory_status"], "complete"
                    )
                    self.assertFalse(reused.compute_theory)

    def test_cluster_workers_skip_and_merge_runs_theory_once_or_defers(self):
        for family in (
            "elastic-enhancement-factor",
            "scattering-correlations",
            "transmission-coefficients",
        ):
            for enabled in (True, False):
                with (
                    self.subTest(family=family, enabled=enabled),
                    tempfile.TemporaryDirectory() as root,
                ):
                    if family == "elastic-enhancement-factor":
                        spec = enhancement_support.EnhancementSlurmTests().spec(
                            Path(root) / "results", compute_theory=enabled
                        )
                    else:
                        arguments: dict[str, object] = {
                            "coupling_multipliers": [0.2, 1.0],
                            "compute_theory": enabled,
                        }
                        arguments.update(
                            {
                                "channel_indices": [0],
                                "correlation_indices": [[0, 0, 0, 0]],
                            }
                            if family == "transmission-coefficients"
                            else {
                                "correlation_indices": [[0, 1, 0, 1]],
                                "epsilon_over_gamma_w": [0.0, 0.1],
                                "theory_epsilon_over_gamma_w": [0.0, 0.05, 0.1],
                                "theory_inner_order": 8,
                            }
                        )
                        spec = ScientificSpec.create(
                            simulation=family,
                            ensemble={
                                "name": "GOE",
                                "N": 8,
                                "max_degree": 0,
                                "seed": 123,
                            },
                            compound={"Nf": 1, "v": 0.7},
                            simulation_arguments=arguments,
                            realizs=6,
                            tasks=2,
                            directory=Path(root) / "results",
                            plot=False,
                        )
                    workspace = prepare_workspace(Path(root) / "work", spec)
                    for rank in range(spec.tasks):
                        with (
                            patch.dict(
                                os.environ,
                                SLURM_PROCID=str(rank),
                                SLURM_NTASKS=str(spec.tasks),
                            ),
                            no_references(),
                        ):
                            destination = run_production_rank(workspace)
                        worker = Simulation.load(destination)
                        assert isinstance(worker, THEORY_SIMULATIONS)
                        self.assertFalse(worker.compute_theory)
                        self.assertEqual(
                            worker.manifest.execution["theory_status"], "pending"
                        )
                        self.assertEqual(
                            worker.manifest.execution["transmission_theory_status"],
                            "complete",
                        )
                    cls = spec.manifest.simulation_class
                    assert issubclass(cls, THEORY_SIMULATIONS)
                    original = cls._compute_theory
                    with (
                        patch.object(
                            cls, "_compute_theory", autospec=True, side_effect=original
                        ) as theory,
                        no_sampling(),
                    ):
                        result = Simulation.load(merge_production(workspace))
                    assert isinstance(result, THEORY_SIMULATIONS)
                    self.assertEqual(theory.call_count, int(enabled))
                    self.assertEqual(result.compute_theory, enabled)
                    self.assertEqual(
                        result.manifest.execution["theory_status"],
                        "complete" if enabled else "pending",
                    )

    def test_measurement_figures_are_refreshed_in_place_and_unrelated_files_survive(self):
        from rmtpy.simulations.base_plot import Plot
        from rmtpy.simulations.scattering_correlations.scattering_fluctuations import (
            ScatteringFluctuationsPlot,
        )

        def scattering():
            run = build_scattering_simulation(realizs=4, indices=((0, 1, 0, 1),))
            return attrs.evolve(
                run,
                compound=attrs.evolve(
                    run.compound,
                    ensemble=attrs.evolve(
                        run.compound.ensemble, max_spectral_polynomial_degree=0
                    ),
                ),
            )

        factories = (
            scattering,
            lambda: attrs.evolve(
                enhancement(degree=0, realizs=4), channel_pairs=((0, 1),)
            ),
            lambda: attrs.evolve(
                transmission(degree=0, realizs=4, factors=(1.0,)), channel_indices=(0,)
            ),
        )
        finish = Plot.finish_plot
        observed = []

        def render(plot, path):
            plot.dpi = 35
            from rmtpy.simulations.transmission_coefficients.transmission_coefficients import (
                TransmissionCoefficientsPlot,
            )
            from rmtpy.simulations.transmission_coefficients.weisskopf_estimate import (
                WeisskopfEstimatePlot,
            )

            if isinstance(plot, (TransmissionCoefficientsPlot, WeisskopfEstimatePlot)):
                self.assertTrue(plot.data.theory_computed)
                self.assertIn("Finite-opening Gaussian approx.", plot.legend.labels)
            if not plot.data.theory_computed:
                empirical_zero = (
                    isinstance(plot, ScatteringFluctuationsPlot)
                    and plot.observable == "non_gaussian"
                )
                self.assertEqual(
                    len(plot.legend.handles),
                    len(plot.ax.containers) + int(empirical_zero),
                )
            observed.append(plot.data.theory_computed)
            finish(cast(Plot, cast(object, plot)), path)

        for factory in factories:
            with (
                self.subTest(factory=factory),
                tempfile.TemporaryDirectory() as root,
                patch.object(Plot, "finish_plot", autospec=True, side_effect=render),
            ):
                run, directory = self.run_deferred(factory, root)
                with no_references():
                    run.plot(directory)
                pending = {path: path.stat().st_ino for path in directory.rglob("*.png")}
                self.assertTrue(pending)
                self.assertFalse(any("discrepancy" in path.name for path in pending))
                unrelated = directory / "unrelated.png"
                unrelated.write_bytes(b"preserve this file")
                with self.assertRaises(FileExistsError):
                    run.plot(directory)
                compute_simulation_theory(directory / "manifest.json")
                for path, inode in pending.items():
                    self.assertNotEqual(path.stat().st_ino, inode)
                self.assertEqual(unrelated.read_bytes(), b"preserve this file")
                self.assertFalse(tuple(directory.rglob("*discrepancy_plot.png")))
                with no_references():
                    compute_simulation_theory(directory / "manifest.json")
        self.assertIn(False, observed)
        self.assertIn(True, observed)

    def test_boolean_validation_and_inconsistent_status_are_rejected(self):
        for factory in self.factories():
            with self.assertRaises(TypeError):
                attrs.evolve(factory(), compute_theory=1)
        with tempfile.TemporaryDirectory() as root:
            _, directory = self.run_deferred(self.factories()[0], root)
            path = directory / "manifest.json"
            manifest = json.loads(path.read_text())
            manifest["execution"]["theory_status"] = "complete"
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "theory status"):
                Simulation.load(directory)
