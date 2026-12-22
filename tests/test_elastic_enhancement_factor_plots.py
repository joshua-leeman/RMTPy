import tempfile
from pathlib import Path
from unittest.mock import patch

import attrs
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.container import ErrorbarContainer
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from rmtpy.compounds import SYKCompoundEnsemble
from rmtpy.ensembles import GOE, GSE, SYK
from rmtpy.simulations import (
    ElasticEnhancementFactorSimulation,
    load_elastic_enhancement_factor_simulation,
)
from rmtpy.simulations.base_plot import Plot
from rmtpy.simulations.elastic_enhancement_factor import ElasticEnhancementFactorPlot
from rmtpy.simulations.elastic_enhancement_factor.plot_references import (
    PLOT_REFERENCE_PATH,
    VIEWS,
    _original_limits,
)
from tests.scattering_support import mock_references
from tests.support import (
    PlotTestCase,
    assert_errorbar,
    assert_line,
    no_references,
    no_sampling,
)
from tests.test_elastic_enhancement_factor import build


class EnhancementPlotTests(PlotTestCase):
    def test_syk_extensions_cover_both_branches_with_real_transmission(self):
        ensemble = SYK(num_majoranas=16, q=4, is_even_parity=True, seed=123)
        simulation = ElasticEnhancementFactorSimulation(
            compound=SYKCompoundEnsemble(
                ensemble=ensemble,
                num_free_complex_fermions=2,
                couplings=np.sqrt(ensemble.spectral_radius),
            ),
            realizs=8,
            jackknife_blocks=4,
            coupling_multipliers=(0.1, 1.0, 10.0),
            theory_coupling_multipliers=np.array([0.1, 1.0, 10.0]),
            theory_inner_order=8,
        )
        # Keep the actual SYK solver and boundary search; isolate quadrature cost.
        with mock_references():
            simulation.execute()
        data, references = simulation.data, simulation.plot_references
        assert references is not None
        original_limits = _original_limits(data)
        np.testing.assert_array_equal(references.axis_limits[:, 0], original_limits[:, 0])
        indices = np.searchsorted(
            references.coupling_multipliers, data.theory_coupling_multipliers
        )
        np.testing.assert_array_equal(
            references.enhancement[:, indices], data.theory_enhancement
        )
        floor = np.sqrt(np.finfo(float).eps)
        mean_t = references.total_transmission / data.num_open_channels
        np.testing.assert_allclose(mean_t[[0, -1]], floor, atol=1e-13, rtol=1e-6)
        self.assertLess(references.coupling_multipliers[0], 1e-3)
        self.assertGreater(references.coupling_multipliers[-1], 10000)
        self.assertTrue(np.all(np.isfinite(references.enhancement)))
        differences = np.diff(mean_t)
        self.assertTrue(np.any(differences > 0) and np.any(differences < 0))
        for coordinate, comparison in VIEWS:
            for show in (False, True):
                plot = self.render(
                    simulation,
                    coordinate=coordinate,
                    comparison=comparison,
                    show_uncertainty=show,
                    plot_references=references,
                )
                lower, upper = plot.ax.get_xlim()
                for handle in plot.legend.handles[1:]:
                    line = assert_line(handle)
                    x = np.asarray(line.get_xdata())[np.isfinite(line.get_ydata())]
                    self.assertLessEqual(x.min(), lower + 1e-10)
                    self.assertGreaterEqual(x.max(), upper - 1e-10)
        with tempfile.TemporaryDirectory() as root:
            destination = simulation.save(root)
            with no_sampling(), no_references(), patch.object(Plot, "finish_plot"):
                restored = load_elastic_enhancement_factor_simulation(
                    directory=destination
                )
                restored.plot(destination)
            assert restored.plot_references is not None
            np.testing.assert_array_equal(
                restored.plot_references.total_transmission, references.total_transmission
            )

    def test_zero_baseline_uses_visible_central_values_and_theory(self):
        simulation = build(degree=0)
        data = simulation.data
        object.__setattr__(data, "theory_computed", True)
        data.total_transmission[:] = data.coupling_multipliers
        data.theory_total_transmission[:] = data.theory_coupling_multipliers
        for coordinate in ("coupling", "transmission"):
            for negative in ("none", "measurement", "theory", "outside"):
                for uncertainty in (False, True):
                    with self.subTest(
                        coordinate=coordinate, negative=negative, uncertainty=uncertainty
                    ):
                        data.enhancement_factor.fill(10)
                        data.enhancement_standard_error.fill(20)
                        data.theory_enhancement.fill(100)
                        if negative in ("measurement", "outside"):
                            data.enhancement_factor[0, 0] = -5
                        if negative in ("theory", "outside"):
                            data.theory_enhancement[0, 0, 0] = -5
                        values = data.enhancement_factor.copy()
                        errors = data.enhancement_standard_error.copy()
                        plot = ElasticEnhancementFactorPlot(
                            data=data,
                            context=simulation.manifest,
                            coordinate=coordinate,
                            show_uncertainty=uncertainty,
                            xlim=tuple(
                                x
                                / (
                                    data.num_open_channels
                                    if coordinate == "transmission"
                                    else 1
                                )
                                for x in (0.8, 1.2)
                            )
                            if negative == "outside"
                            else (),
                        )
                        with (
                            tempfile.TemporaryDirectory() as root,
                            patch.object(
                                Figure,
                                "savefig",
                                new=lambda _fig, path, **_kw: Path(path).write_bytes(
                                    b"plot"
                                ),
                            ),
                        ):
                            plot.plot(Path(root) / "first")
                            limits = plot.ax.get_ylim()
                            plot.plot(Path(root) / "second")
                        np.testing.assert_array_equal(plot.ax.get_ylim(), limits)
                        if negative in ("none", "outside"):
                            self.assertEqual(limits[0], 0.0)
                        else:
                            self.assertLessEqual(limits[0], -5)
                        self.assertGreaterEqual(limits[1], 100)
                        np.testing.assert_array_equal(data.enhancement_factor, values)
                        np.testing.assert_array_equal(
                            data.enhancement_standard_error, errors
                        )

    def test_ericson_excluded_negative_measurements_do_not_change_baseline(self):
        simulation = build(degree=0)
        data = simulation.data
        data.enhancement_factor.fill(10)
        data.enhancement_standard_error.fill(20)
        data.total_transmission[:] = data.coupling_multipliers
        excluded = data.coupling_alphas > 0
        self.assertTrue(np.any(excluded))
        data.enhancement_factor[excluded, 0] = -5
        plot = ElasticEnhancementFactorPlot(
            data=data,
            context=simulation.manifest,
            coordinate="transmission",
            comparison="ericson",
        )
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(
                Figure,
                "savefig",
                new=lambda _fig, path, **_kw: Path(path).write_bytes(b"plot"),
            ),
        ):
            plot.plot(root)
        self.assertEqual(plot.ax.get_ylim()[0], 0.0)
        np.testing.assert_array_equal(data.enhancement_factor[excluded, 0], -5)

    def test_negative_bias_reduced_factor_and_explicit_limits(self):
        from matplotlib.figure import Figure

        simulation = build(degree=0)
        simulation.data.enhancement_factor[:, 0] = (-0.5, 1.0, 2.0)
        for limits in ((), (0.0, 3.0)):
            plot = ElasticEnhancementFactorPlot(
                data=simulation.data, context=simulation.manifest, ylim=limits
            )
            with (
                tempfile.TemporaryDirectory() as root,
                patch.object(
                    Figure,
                    "savefig",
                    new=lambda _fig, path, **_kw: Path(path).write_bytes(b"plot"),
                ),
            ):
                plot.plot(root)
            np.testing.assert_array_equal(
                np.asarray(
                    assert_line(
                        assert_errorbar(plot.ax.containers[0]).lines[0]
                    ).get_ydata()
                ),
                simulation.data.enhancement_factor[:, 0],
            )
            if limits:
                np.testing.assert_array_equal(plot.ax.get_ylim(), limits)
            else:
                self.assertLess(plot.ax.get_ylim()[0], -0.5)

    def render(self, simulation, **options):
        plot = ElasticEnhancementFactorPlot(
            data=simulation.data, context=simulation.manifest, **options
        )
        with patch.object(Plot, "finish_plot"):
            plot.plot("unused")
        plt.close(plot.fig)
        a, b = simulation.data.channel_pairs[plot.pair_index]
        self.assertEqual(plot.axes.ylabel, rf"$W_{{{a}{b}}}$")
        self.assertIn(rf"Elastic Enhancement Factor $W_{{{a}{b}}}$", plot.axes.title)
        self.assertIn(r"\lambda]", plot.axes.title)
        if plot.ax.containers:
            self.assertEqual(plot.legend.labels[0], "MC")
        self.assertEqual(
            plot.axes.xlabel,
            r"$\lambda$"
            if plot.coordinate == "coupling"
            else r"$\Lambda^{-1}\sum_c T_c(0;\lambda)$",
        )
        return plot

    def test_coupling_uses_computed_goe_gue_curves_for_every_ensemble(self):
        for kind in (GOE, GSE):
            simulation = build(kind=kind, degree=0, realizs=7)
            simulation.execute()
            plot = self.render(simulation)
            self.assertEqual(plot.ax.get_xscale(), "log")
            self.assertEqual(plot.legend.labels[1:], ("GOE", "GUE"))
            for theory, line in enumerate(plot.legend.handles[1:]):
                self.assertIsInstance(line, Line2D)
                line = assert_line(line)
                np.testing.assert_array_equal(
                    np.asarray(line.get_xdata()),
                    simulation.data.theory_coupling_multipliers,
                )
                np.testing.assert_array_equal(
                    np.asarray(line.get_ydata()),
                    simulation.data.theory_enhancement[theory, :, 0],
                )
            self.assertNotIn("E=0", plot.axes.title)

    def test_full_transmission_uses_uniform_styles_and_preserves_points_and_errors(self):
        simulation = build(degree=0, realizs=7)
        simulation.execute()
        data = simulation.data
        # Deliberately nonmonotonic coordinates must retain coupling order.
        data.total_transmission[:] = (0.8, 3.0, 0.5)
        data.total_transmission_standard_error[:] = (0.1, 0.2, 0.1)
        data.enhancement_standard_error[:, 0] = (0.1, 0.2, 0.3)
        data.theory_total_transmission[:] = np.linspace(
            1, 2, len(data.theory_total_transmission)
        )[::-1]
        plot = self.render(simulation, coordinate="transmission")
        self.assertEqual(plot.ax.get_xscale(), "linear")
        self.assertEqual(plot.legend.labels, (plot.monte_carlo_label(), "GOE", "GUE"))
        self.assertEqual(len(plot.ax.containers), 1)
        container = assert_errorbar(plot.ax.containers[0])
        self.assertIsInstance(container, ErrorbarContainer)
        self.assertTrue(container.has_xerr)
        self.assertTrue(container.has_yerr)
        marker = assert_line(container.lines[0])
        np.testing.assert_array_equal(
            np.asarray(marker.get_xdata()),
            data.total_transmission / data.num_open_channels,
        )
        np.testing.assert_array_equal(
            np.asarray(marker.get_ydata()), data.enhancement_factor[:, 0]
        )
        self.assertEqual(marker.get_marker(), "o")
        self.assertEqual(marker.get_markersize(), 3)
        self.assertEqual(marker.get_color(), "black")
        self.assertEqual(marker.get_markerfacecolor(), "black")
        self.assertEqual(marker.get_linestyle(), "None")
        x, y = (
            data.total_transmission / data.num_open_channels,
            data.enhancement_factor[:, 0],
        )
        xerr = data.total_transmission_standard_error / data.num_open_channels
        yerr = data.enhancement_standard_error[:, 0]
        np.testing.assert_allclose(
            container.lines[2][0].get_segments(),
            np.stack(
                (np.column_stack((x - xerr, y)), np.column_stack((x + xerr, y))), axis=1
            ),
        )
        np.testing.assert_allclose(
            container.lines[2][1].get_segments(),
            np.stack(
                (np.column_stack((x, y - yerr)), np.column_stack((x, y + yerr))), axis=1
            ),
        )
        for theory, (line, color) in enumerate(
            zip(plot.legend.handles[1:], ("tab:blue", "tab:orange"), strict=True)
        ):
            self.assertIsInstance(line, Line2D)
            line = assert_line(line)
            np.testing.assert_array_equal(
                np.asarray(line.get_xdata()),
                data.theory_total_transmission / data.num_open_channels,
            )
            np.testing.assert_array_equal(
                np.asarray(line.get_ydata()), data.theory_enhancement[theory, :, 0]
            )
            self.assertEqual(line.get_linestyle(), "-")
            self.assertEqual(line.get_color(), color)
        self.assertNotIn("ericson", plot.file_name)

    def test_ericson_keeps_form_factor_curves_and_filters_alpha(self):
        for kind in (GOE, GSE):
            simulation = build(kind=kind, degree=0, realizs=7)
            simulation.execute()
            data = simulation.data
            self.assertGreater(data.coupling_alphas[1], 0)  # lambda=1 is excluded.
            plot = self.render(
                simulation, coordinate="transmission", comparison="ericson"
            )
            measurement = assert_errorbar(plot.ax.containers[0])
            np.testing.assert_array_equal(
                np.asarray(assert_line(measurement.lines[0]).get_xdata()),
                data.total_transmission[data.coupling_alphas <= 0]
                / data.num_open_channels,
            )
            for row, line in enumerate(plot.legend.handles[1:]):
                line = assert_line(line)
                np.testing.assert_array_equal(
                    np.asarray(line.get_xdata()), data.ericson_t / data.num_open_channels
                )
                np.testing.assert_array_equal(
                    np.asarray(line.get_ydata()), data.ericson_enhancement[row]
                )
            self.assertEqual(len(plot.legend.handles) - 1, 1 if kind is GSE else 2)
            self.assertIn("Ericson", plot.axes.title)
            self.assertIn("_ericson", plot.file_name)

    def test_saved_figures_need_no_sampling_or_theory_and_keep_missing_errors(self):
        simulation = attrs.evolve(build(degree=0, realizs=2), channel_pairs=((0, 1),))
        simulation.execute()
        for comparison in ("correlation", "ericson"):
            for show in (False, True):
                plot = self.render(
                    simulation,
                    coordinate="transmission",
                    comparison=comparison,
                    show_uncertainty=show,
                )
                for container in plot.ax.containers:
                    container = assert_errorbar(container)
                    self.assertFalse(container.has_xerr)
                    self.assertFalse(container.has_yerr)
        finish = Plot.finish_plot

        def small_png(plot, directory):
            plot.dpi = 40
            finish(plot, directory)

        with tempfile.TemporaryDirectory() as root:
            destination = simulation.save(root)
            with (
                no_sampling(),
                no_references(),
                patch.object(Plot, "finish_plot", autospec=True, side_effect=small_png),
            ):
                restored = load_elastic_enhancement_factor_simulation(
                    directory=destination
                )
                restored.plot(destination)
            figures = tuple(Path(destination).rglob("*.png"))
            self.assertEqual(len(figures), 3)
            self.assertTrue(all(path.stat().st_size > 1000 for path in figures))
            self.assertTrue(all(path.parent.name == "indices_0_1" for path in figures))
            with self.assertRaises(FileExistsError):
                restored.plot(destination)

    def test_extended_references_cover_padded_views_and_keep_parametric_order(self):
        for kind in (GOE, GSE):
            simulation = build(kind=kind, degree=0, realizs=7)
            with mock_references():
                simulation.execute()
            references = simulation.plot_references
            self.assertIsNotNone(references)
            original = _original_limits(simulation.data)
            np.testing.assert_array_equal(references.axis_limits[:, 0], original[:, 0])
            # New support includes the original calculations exactly.
            indices = np.searchsorted(
                references.coupling_multipliers,
                simulation.data.theory_coupling_multipliers,
            )
            np.testing.assert_array_equal(
                references.enhancement[:, indices], simulation.data.theory_enhancement
            )
            differences = np.diff(references.total_transmission)
            self.assertTrue(np.any(differences > 0) and np.any(differences < 0))
            for pair in range(len(simulation.channel_pairs)):
                for view, (coordinate, comparison) in enumerate(VIEWS):
                    for show in (False, True):
                        with self.subTest(kind=kind, pair=pair, view=view, show=show):
                            plot = self.render(
                                simulation,
                                pair_index=pair,
                                coordinate=coordinate,
                                comparison=comparison,
                                show_uncertainty=show,
                                plot_references=references,
                            )
                            lower, upper = plot.ax.get_xlim()
                            np.testing.assert_array_equal(
                                (lower, upper),
                                references.axis_limits[pair, view, int(show)],
                            )
                            for line in plot.legend.handles[1:]:
                                line = assert_line(line)
                                finite = np.isfinite(line.get_ydata())
                                x = np.asarray(line.get_xdata())[finite]
                                self.assertLessEqual(x.min(), lower + 1e-10)
                                self.assertGreaterEqual(x.max(), upper - 1e-10)
            np.testing.assert_array_equal(references.axis_limits[:, 2, :, 0], 0)
            np.testing.assert_array_equal(references.axis_limits[:, 2, :, 1], 1)

    def test_singleton_scan_and_custom_limits_use_saved_support(self):
        simulation = attrs.evolve(
            build(degree=0, realizs=4),
            coupling_multipliers=(1.0,),
            theory_coupling_multipliers=np.array([1.0]),
        )
        with mock_references():
            simulation.execute()
        references = simulation.plot_references
        self.assertGreater(len(references.coupling_multipliers), 1)
        for coordinate, comparison in VIEWS:
            self.render(
                simulation,
                coordinate=coordinate,
                comparison=comparison,
                plot_references=references,
            )
        plot = self.render(simulation, plot_references=references, xlim=(0.9, 1.1))
        np.testing.assert_array_equal(plot.ax.get_xlim(), (0.9, 1.1))
        with self.assertRaisesRegex(ValueError, "wider saved theory support"):
            self.render(simulation, plot_references=references, xlim=(1e-20, 1e20))

    def test_auxiliary_integrity_and_pending_replot_do_not_evaluate_theory(self):
        simulation = build(degree=0, realizs=4)
        with mock_references():
            simulation.execute()
        with tempfile.TemporaryDirectory() as root:
            destination = simulation.save(root)
            archive = destination / PLOT_REFERENCE_PATH
            original = archive.read_bytes()
            pending = attrs.evolve(simulation, compute_theory=False)
            pending.execute()
            pending_directory = pending.save(Path(root) / "pending")
            with (
                no_sampling(),
                no_references(),
                patch.object(Plot, "finish_plot"),
                patch(
                    "rmtpy.simulations.elastic_enhancement_factor.elastic_enhancement_factor_simulation.compute_plot_references",
                    side_effect=AssertionError("Unexpected plot theory computation"),
                ),
                patch(
                    "rmtpy.simulations.elastic_enhancement_factor.plot_references.predict_scattering_inputs",
                    side_effect=AssertionError("Unexpected transmission computation"),
                ),
            ):
                restored = load_elastic_enhancement_factor_simulation(
                    directory=destination
                )
                restored.plot(destination)
                np.testing.assert_array_equal(
                    restored.plot_references.diagnostics,
                    simulation.plot_references.diagnostics,
                )
                np.testing.assert_array_equal(
                    restored.plot_references.axis_limits,
                    simulation.plot_references.axis_limits,
                )
                self.assertEqual(archive.read_bytes(), original)
                archive.unlink()
                with self.assertRaisesRegex(ValueError, "payload"):
                    load_elastic_enhancement_factor_simulation(directory=destination)
                restored = load_elastic_enhancement_factor_simulation(
                    directory=pending_directory
                )
                self.assertIsNone(restored.plot_references)
                restored.plot(pending_directory)
                self.assertFalse((pending_directory / PLOT_REFERENCE_PATH).exists())
                copied = restored.save(Path(root) / "pending_copy")
                self.assertFalse((copied / PLOT_REFERENCE_PATH).exists())

    def test_custom_ericson_grid_is_extended_without_changing_input_statistics(self):
        simulation = attrs.evolve(
            build(degree=0, realizs=7), ericson_t=np.linspace(1, 2, 5)
        )
        with mock_references():
            simulation.execute()
        original = _original_limits(simulation.data)
        references = simulation.plot_references
        self.assertLess(references.ericson_t[0], simulation.data.ericson_t[0])
        self.assertGreater(references.ericson_t[-1], simulation.data.ericson_t[-1])
        np.testing.assert_array_equal(simulation.ericson_t, np.linspace(1, 2, 5))
        np.testing.assert_allclose(
            references.axis_limits[:, 2], np.clip(original[:, 2], 0, 1)
        )
        for show in (False, True):
            plot = self.render(
                simulation,
                coordinate="transmission",
                comparison="ericson",
                show_uncertainty=show,
                plot_references=references,
            )
            lower, upper = plot.ax.get_xlim()
            for handle in plot.legend.handles[1:]:
                x = np.asarray(assert_line(handle).get_xdata())
                self.assertLessEqual(x.min(), lower)
                self.assertGreaterEqual(x.max(), upper)

    def test_transmission_normalization_uses_physical_channel_count(self):
        for channels in (2, 6):
            template = build(degree=0, realizs=7)
            compound = attrs.evolve(
                template.compound,
                num_free_complex_fermions=None,
                num_open_channels=channels,
                couplings=np.linspace(0.5, 1.5, channels),
            )
            simulation = attrs.evolve(
                template, compound=compound, channel_pairs=((0, 1),)
            )
            with mock_references():
                simulation.execute()
            data = simulation.data
            before = data.total_transmission.copy()
            for comparison in ("correlation", "ericson"):
                plot = self.render(
                    simulation,
                    coordinate="transmission",
                    comparison=comparison,
                    plot_references=simulation.plot_references,
                )
                measured = assert_errorbar(plot.ax.containers[0])
                selected = (
                    data.coupling_alphas <= 0 if comparison == "ericson" else slice(None)
                )
                x = data.total_transmission[selected] / channels
                np.testing.assert_array_equal(
                    assert_line(measured.lines[0]).get_xdata(), x
                )
                segments = measured.lines[2][0].get_segments()
                np.testing.assert_allclose(
                    np.array(segments)[:, :, 0],
                    np.column_stack(
                        (
                            x
                            - data.total_transmission_standard_error[selected] / channels,
                            x
                            + data.total_transmission_standard_error[selected] / channels,
                        )
                    ),
                )
            np.testing.assert_array_equal(data.total_transmission, before)
