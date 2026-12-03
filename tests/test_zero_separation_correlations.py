import tempfile
import unittest
from collections.abc import Callable
from itertools import product
from pathlib import Path
from typing import Literal, cast
from unittest.mock import PropertyMock, patch

import attrs
import numpy as np
from matplotlib import pyplot as plt

from rmtpy.compounds import SYKCompoundEnsemble
from rmtpy.compounds._scattering import ReactionMatrixWorkspace, ScatteringWorkspace
from rmtpy.ensembles import SYK
from rmtpy.scattering import VWZ, GUECorrelation
from rmtpy.simulations import (
    TransmissionCoefficientsSimulation,
    compute_simulation_theory,
)
from rmtpy.simulations.base_plot import Plot
from rmtpy.simulations.transmission_coefficients.self_consistent_transmission import (
    self_consistent_transmission,
)
from rmtpy.simulations.transmission_coefficients.zero_separation_correlations import (
    ZeroSeparationCorrelationsData,
    ZeroSeparationCorrelationsPlot,
)
from tests.scattering_support import mock_references
from tests.support import (
    PlotTestCase,
    assert_data_equal,
    assert_errorbar,
    assert_line,
    build_compound,
    no_references,
    no_sampling,
)

MODULE = (
    "rmtpy.simulations.transmission_coefficients.transmission_coefficients_simulation"
)
COMPONENTS = ((0, 1, 1, 0), (0, 1, 0, 1), (0, 0, 1, 1))


def data_from_samples(samples):
    data = ZeroSeparationCorrelationsData(
        file_name="zero_separation_correlations",
        energies=np.array([-1.0, 0.0, 1.0]),
        theory_energies=np.linspace(-1, 1, 5),
        num_open_channels=2,
        correlation_indices=COMPONENTS,
    )
    for sample in samples:
        data.accumulate_scattering(sample)
    data.compute_statistics()
    return data


def covariance(first, second):
    return np.sum(
        (first - first.mean(axis=0)) * (second - second.mean(axis=0)).conj(), axis=0
    ) / (len(first) - 1)


def simulation(
    *,
    realizs: int = 5,
    compute_theory: bool = True,
    factors: tuple[float, ...] = (0.5, 1.0),
    seed: int = 123,
) -> TransmissionCoefficientsSimulation:
    return TransmissionCoefficientsSimulation(
        compound=attrs.evolve(build_compound(seed=seed), couplings=[0.4, 0.9]),
        channel_indices=(0,),
        correlation_indices=COMPONENTS,
        coupling_multipliers=factors,
        realizs=realizs,
        compute_theory=compute_theory,
        theory_inner_order=8,
        theory_atol=1e-8,
        theory_rtol=1e-7,
    )


class ZeroSeparationStatisticsTests(unittest.TestCase):
    def samples(self, count=17):
        rng = np.random.default_rng(25)
        samples = (
            rng.normal(size=(count, 3, 2, 2))
            + 1j * rng.normal(size=(count, 3, 2, 2))
            + 2
            + 3j
        )
        samples[:, :, 1, 0] += (0.3 + 0.2j) * samples[:, :, 0, 1]
        return samples

    def test_covariance_and_errors_match_independent_complex_jackknife(self):
        samples = self.samples()
        data = data_from_samples(samples)
        for component, (a, b, c, d) in enumerate(COMPONENTS):
            first, second = samples[:, :, a, b], samples[:, :, c, d]
            np.testing.assert_allclose(
                data.connected_correlation[component],
                covariance(first, second),
                atol=2e-14,
            )
            replicates = np.array(
                [
                    covariance(
                        np.delete(first, index, axis=0), np.delete(second, index, axis=0)
                    )
                    for index in range(len(samples))
                ]
            )
            for part in ("real", "imag"):
                estimates = getattr(replicates, part)
                variance = (
                    (len(samples) - 1)
                    / len(samples)
                    * np.sum((estimates - estimates.mean(axis=0)) ** 2, axis=0)
                )
                np.testing.assert_allclose(
                    getattr(data, f"{part}_standard_error")[component] ** 2,
                    variance,
                    atol=2e-13,
                    rtol=1e-11,
                )
        self.assertTrue(np.all(data.connected_correlation[1].real >= 0))
        np.testing.assert_allclose(data.connected_correlation[1].imag, 0, atol=1e-14)

    def test_unequal_size_merge_matches_pooled_samples_and_invalidates_theory(self):
        samples = self.samples()
        pooled = data_from_samples(samples)
        first, second = data_from_samples(samples[:4]), data_from_samples(samples[4:])
        first.theory_correlation.fill(1)
        object.__setattr__(first, "theory_computed", True)
        first.add_data_contribution(second)
        self.assertFalse(first.theory_computed)
        self.assertTrue(np.all(np.isnan(first.theory_correlation)))
        first.compute_statistics()
        for name in (
            "connected_correlation",
            "real_standard_error",
            "imag_standard_error",
        ):
            np.testing.assert_allclose(
                getattr(first, name) ** 2,
                getattr(pooled, name) ** 2,
                atol=2e-13,
                rtol=1e-11,
            )

    def test_insufficient_samples_and_constant_amplitudes(self):
        for count in (0, 1, 2, 5):
            data = data_from_samples(np.full((count, 3, 2, 2), 1 + 2j))
            np.testing.assert_array_equal(data.connected_correlation, 0)
            for name in ("real_standard_error", "imag_standard_error"):
                values = getattr(data, name)
                if count < 3:
                    self.assertTrue(np.all(np.isnan(values)))
                else:
                    np.testing.assert_array_equal(values, 0)

    def test_validation_and_round_trip_sufficient_statistics(self):
        data = data_from_samples(self.samples())
        for indices in (
            (),
            ((0, 0, 0, 0),) * 2,
            ((0, 1, 0),),
            ((0, 0, 0, 2),),
            ((-1, 0, 0, 0),),
        ):
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                attrs.evolve(data, correlation_indices=indices)
        for indices in (((True, 0, 0, 0),), ((0.0, 0, 0, 0),)):
            with self.subTest(indices=indices), self.assertRaises(TypeError):
                attrs.evolve(data, correlation_indices=indices)
        with tempfile.TemporaryDirectory() as root:
            data.save(directory=root)
            with no_sampling(), no_references():
                restored = ZeroSeparationCorrelationsData.load(Path(root) / data.to_path)
            assert_data_equal(self, data, restored)
        with self.assertRaises(ValueError):
            data.add_data_contribution(
                attrs.evolve(data, correlation_indices=tuple(reversed(COMPONENTS)))
            )


class ZeroSeparationSimulationTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch(MODULE + ".NUM_THEORY_POINTS", 5))

    def test_existing_grids_and_one_scattering_evaluation_per_strength_and_draw(self):
        run = simulation(compute_theory=False)
        self.assertEqual(len(run.energies), 27)
        for result in run.results.values():
            data = result.correlation_data
            np.testing.assert_array_equal(data.energies, run.energies)
            np.testing.assert_array_equal(data.theory_energies, run.theory_energies)
            self.assertFalse(data.energies.flags.writeable)
            self.assertFalse(data.theory_energies.flags.writeable)
        evaluate, scattering = (
            ReactionMatrixWorkspace.evaluate,
            ScatteringWorkspace.scattering,
        )
        with (
            no_references(),
            patch.object(
                ReactionMatrixWorkspace, "evaluate", autospec=True, side_effect=evaluate
            ) as reactions,
            patch.object(
                ScatteringWorkspace, "scattering", autospec=True, side_effect=scattering
            ) as matrices,
        ):
            run.execute()
        self.assertEqual(reactions.call_count, run.realizs)
        self.assertEqual(matrices.call_count, run.realizs * len(run.results))
        for result in run.results.values():
            self.assertEqual(result.correlation_data.realizs, run.realizs)
            self.assertEqual(result.correlation_data.connected_correlation.shape, (3, 27))
            self.assertFalse(result.correlation_data.theory_computed)

    def test_theory_reuses_one_all_channel_prediction_and_preserves_phases(self):
        run = simulation()
        with (
            mock_references(),
            patch(
                MODULE + ".predict_transmission",
                wraps=self_consistent_transmission,
            ) as solve,
        ):
            run.execute()
        self.assertEqual(solve.call_count, len(run.results))
        for multiplier, result in run.results.items():
            data = result.correlation_data
            expected = self_consistent_transmission(
                energies=run.theory_energies, compound=run.effective_compound(multiplier)
            )
            np.testing.assert_array_equal(
                data.theory_transmission_coefficients, expected.transmission_coefficients
            )
            np.testing.assert_array_equal(
                data.theory_mean_s, expected.mean_scattering_amplitudes
            )
            np.testing.assert_array_equal(data.theory_diagnostics, expected.diagnostics)
            self.assertTrue(np.any(np.abs(data.theory_mean_s.imag) > 1e-3))
            self.assertEqual(data.theory_backend, expected.backend)
            self.assertEqual(data.theory_model_identifier, expected.model_identifier)
            self.assertEqual(data.theory_inner_order, 8)
            self.assertEqual(data.theory_correlation.shape, (2, 3, 5))
            for theory in range(2):
                expected_values = (
                    expected.transmission_coefficients.sum(axis=0) / (theory + 1)
                    + expected.mean_scattering_amplitudes.sum(axis=0) ** 2
                )
                np.testing.assert_allclose(
                    data.theory_correlation[theory], np.tile(expected_values, (3, 1))
                )
                self.assertIn(f"beta={theory + 1}", data.theory_messages[theory][0][0])

    def test_theory_is_independent_of_realizations_seed_and_measured_inputs(self):
        first, second = simulation(realizs=4), simulation(realizs=7, seed=333)
        with mock_references():
            first.execute()
            second.execute()
            for a, b in zip(first.results.values(), second.results.values(), strict=True):
                np.testing.assert_array_equal(
                    a.correlation_data.theory_correlation,
                    b.correlation_data.theory_correlation,
                )
                saved = a.correlation_data.theory_correlation.copy()
                a.weisskopf_data.transmission_coefficients.fill(0.99)
                a.correlation_data.connected_correlation.fill(123j)
                first._compute_theory()
                np.testing.assert_array_equal(
                    saved, a.correlation_data.theory_correlation
                )

    def test_references_match_standalone_zero_separation_integrals(self):
        run = simulation(factors=(1.0,), compute_theory=False)
        prediction = self_consistent_transmission(
            energies=run.theory_energies, compound=run.compound
        )
        data = run.results[1.0].correlation_data
        run._compute_correlation_theory(data, prediction)
        for theory, model_cls in enumerate((VWZ, GUECorrelation)):
            for index in (0, 2, 4):
                model = model_cls(
                    transmissions=prediction.transmission_coefficients[:, index],
                    mean_s=prediction.mean_scattering_amplitudes[:, index],
                    inner_order=8,
                )
                try:
                    direct = model.correlations(
                        [0.0], COMPONENTS, atol=run.theory_atol, rtol=run.theory_rtol
                    )
                    np.testing.assert_array_equal(
                        data.theory_correlation[theory, :, index], direct.value[:, 0]
                    )
                    np.testing.assert_array_equal(
                        data.theory_outer_error[theory, :, index],
                        direct.outer_error[:, 0],
                    )
                finally:
                    model.clear_cache()

    def test_simulation_round_trip_deferred_completion_and_aggregation(self):
        with tempfile.TemporaryDirectory() as root, mock_references():
            first, second = (
                simulation(realizs=3, compute_theory=False),
                simulation(realizs=5, compute_theory=False, seed=456),
            )
            first.execute()
            second.execute()
            destinations = [
                first.save(Path(root) / "job_0_outputs"),
                second.save(Path(root) / "job_1_outputs"),
            ]
            with no_sampling(), no_references():
                loaded = TransmissionCoefficientsSimulation.load(destinations[0])
            for a, b in zip(first, loaded, strict=True):
                assert_data_equal(self, a, b)
            # Merge the actual energy-resolved accumulators before comparing aggregation.
            expected = attrs.evolve(first.results[1.0].correlation_data)
            expected.add_data_contribution(second.results[1.0].correlation_data)
            expected.compute_statistics()
            merged = TransmissionCoefficientsSimulation.aggregate(
                root, compute_theory=False
            )
            np.testing.assert_allclose(
                merged.results[1.0].correlation_data.connected_correlation,
                expected.connected_correlation,
            )
            measured = loaded.results[1.0].correlation_data.connected_correlation.copy()
            with (
                no_sampling(),
                patch.object(
                    ZeroSeparationCorrelationsData,
                    "compute_statistics",
                    side_effect=AssertionError("Unexpected statistics"),
                ),
            ):
                completed = compute_simulation_theory(
                    destinations[0] / "manifest.json", replot=False
                )
            assert isinstance(completed, TransmissionCoefficientsSimulation)
            np.testing.assert_array_equal(
                completed.results[1.0].correlation_data.connected_correlation, measured
            )
            self.assertTrue(completed.results[1.0].correlation_data.theory_computed)
            inline = simulation(realizs=3)
            inline.execute()
            for a, b in zip(inline, completed, strict=True):
                assert_data_equal(self, a, b)

    def test_required_indices_and_numerical_controls(self):
        with self.assertRaises(TypeError):
            cast(
                Callable[..., TransmissionCoefficientsSimulation],
                TransmissionCoefficientsSimulation,
            )(compound=build_compound(), channel_indices=(0,), realizs=1)
        baseline = simulation(compute_theory=False)
        for name, value in (
            ("theory_inner_order", 7),
            ("theory_atol", 0),
            ("theory_rtol", np.inf),
            ("correlation_indices", ()),
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                attrs.evolve(baseline, **{name: value})

    def test_nonorthogonal_correlation_basis_is_rejected(self):
        compound = SYKCompoundEnsemble(
            ensemble=SYK(num_majoranas=8, q=4, is_even_parity=True),
            num_free_complex_fermions=2,
        )
        coupling = compound.conjugated_coupling_matrix.tolil()
        coupling[1, :] = coupling[0, :].toarray()
        with (
            patch.object(
                SYKCompoundEnsemble,
                "conjugated_coupling_matrix",
                new_callable=PropertyMock,
                return_value=coupling.tocsc(),
            ),
            self.assertRaisesRegex(ValueError, "orthogonal"),
        ):
            attrs.evolve(simulation(compute_theory=False), compound=compound)


class ZeroSeparationPlotTests(PlotTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(patch(MODULE + ".NUM_THEORY_POINTS", 5))

    def test_real_and_imaginary_plots_use_saved_grids_curves_and_optional_errors(self):
        run = simulation(compute_theory=False, factors=(1.0,))
        run.execute()
        data = run.results[1.0].correlation_data
        data.real_standard_error.fill(0.1)
        data.imag_standard_error.fill(0.2)
        data.theory_correlation[:] = (np.linspace(-0.3, 0.5, 5) + 0.4j)[None, None, :]
        variants: tuple[tuple[bool, Literal["real", "imag"], bool], ...] = (
            (False, "real", True),
            (False, "imag", True),
            (True, "real", True),
            (True, "imag", True),
            (True, "imag", False),
        )
        for component, (ready, part, uncertainty) in product(
            range(len(data.correlation_indices)), variants
        ):
            object.__setattr__(data, "theory_computed", ready)
            plot = ZeroSeparationCorrelationsPlot(
                data=data,
                context=run.manifest,
                component_index=component,
                part=part,
                show_uncertainty=uncertainty,
            )
            with patch.object(Plot, "finish_plot"):
                plot.plot("unused")
            measured = assert_errorbar(plot.ax.containers[0])
            np.testing.assert_array_equal(
                np.asarray(assert_line(measured.lines[0]).get_xdata()), run.energies
            )
            np.testing.assert_array_equal(
                np.asarray(assert_line(measured.lines[0]).get_ydata()),
                data.num_open_channels
                * getattr(data.connected_correlation[component], part),
            )
            self.assertEqual(assert_line(measured.lines[0]).get_color(), "black")
            self.assertEqual(assert_line(measured.lines[0]).get_linestyle(), "None")
            self.assertEqual(measured.has_yerr, uncertainty)
            if uncertainty:
                expected = data.num_open_channels * getattr(
                    data.connected_correlation[component], part
                )
                errors = (
                    data.num_open_channels
                    * getattr(data, f"{part}_standard_error")[component]
                )
                segments = np.asarray(measured.lines[2][0].get_segments())
                np.testing.assert_allclose(
                    segments,
                    np.stack(
                        (
                            np.column_stack((data.energies, expected - errors)),
                            np.column_stack((data.energies, expected + errors)),
                        ),
                        axis=1,
                    ),
                )
                lower, upper = plot.ax.get_ylim()
                self.assertLessEqual(lower, np.min(expected - errors))
                self.assertGreaterEqual(upper, np.max(expected + errors))
            self.assertEqual(
                plot.legend.labels[-2:] if ready else plot.legend.labels,
                ("GOE", "GUE") if ready else (plot.monte_carlo_label(),),
            )
            self.assertEqual(plot.ax.get_yscale(), "linear")
            self.assertEqual(plot.xlim, run.compound.ensemble.spectral_density.plot_range)
            symbol = r"\operatorname{Re}" if part == "real" else r"\operatorname{Im}"
            a, b, c, d = data.correlation_indices[component]
            self.assertEqual(
                plot.axes.ylabel, rf"$\Lambda\,{symbol}\,C_{{{a}{b};{c}{d}}}(0;E)$"
            )
            if ready:
                for theory, (reference, style) in enumerate(
                    zip(plot.ax.lines[-2:], ("--", "-."), strict=True)
                ):
                    np.testing.assert_array_equal(
                        np.asarray(reference.get_xdata()), run.theory_energies
                    )
                    np.testing.assert_array_equal(
                        reference.get_ydata(),
                        data.num_open_channels
                        * getattr(data.theory_correlation[theory, component], part),
                    )
                    self.assertEqual(reference.get_linestyle(), style)
            plt.close(plot.fig)

    def test_repeated_rendering_preserves_statistics_and_explicit_limits(self):
        run = simulation(compute_theory=False, factors=(1.0,))
        run.execute()
        data = run.results[1.0].correlation_data
        data.theory_correlation.fill(0.2 + 0.3j)
        object.__setattr__(data, "theory_computed", True)
        snapshots = {name: getattr(data, name).copy() for name in data._statistics}
        with tempfile.TemporaryDirectory() as root:
            for part in ("real", "imag"):
                plot = ZeroSeparationCorrelationsPlot(
                    data=data,
                    context=run.manifest,
                    part=part,
                    ylim=(-0.02, 0.03),
                    dpi=40,
                    overwrite=True,
                )
                for _ in range(2):
                    plot.plot(root)
                    np.testing.assert_array_equal(plot.ax.get_ylim(), [-0.02, 0.03])
                    np.testing.assert_array_equal(
                        plot.ax.lines[0].get_ydata(),
                        data.num_open_channels
                        * getattr(snapshots["connected_correlation"][0], part),
                    )
                    for name, expected in snapshots.items():
                        np.testing.assert_array_equal(getattr(data, name), expected)

    def test_component_paths_pending_theory_and_no_reintegration_when_plotting(self):
        run = simulation(compute_theory=False, factors=(1.0,))
        run.execute()
        with tempfile.TemporaryDirectory() as root:
            directory = run.save(root)
            paths = []

            def inspect(plot, path):
                if isinstance(plot, ZeroSeparationCorrelationsPlot):
                    paths.append(Path(path) / (plot.file_name + ".png"))
                    self.assertEqual(plot.legend.labels, (plot.monte_carlo_label(),))
                plt.close(plot.fig)

            with (
                no_sampling(),
                no_references(),
                patch.object(Plot, "finish_plot", new=inspect),
            ):
                run.plot(directory)
            self.assertEqual(len(set(paths)), 6)
            for path in paths:
                self.assertEqual(path.parent.parent.name, "zero_separation_correlations")
                self.assertTrue(path.parent.name.startswith("indices_"))

    def test_png_output_missing_errors_and_overwrite_protection(self):
        run = simulation(compute_theory=False, factors=(1.0,))
        run.execute()
        data = run.results[1.0].correlation_data
        data.imag_standard_error.fill(np.nan)
        with tempfile.TemporaryDirectory() as root:
            plot = ZeroSeparationCorrelationsPlot(
                data=data,
                context=run.manifest,
                part="imag",
                dpi=40,
            )
            plot.plot(root)
            self.assertFalse(assert_errorbar(plot.ax.containers[0]).has_yerr)
            path = Path(root) / (plot.file_name + ".png")
            self.assertTrue(path.is_file())
            original = path.read_bytes()
            with self.assertRaises(FileExistsError):
                plot.plot(root)
            self.assertEqual(path.read_bytes(), original)
