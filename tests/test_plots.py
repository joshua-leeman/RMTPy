import dataclasses
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import cast, override
from unittest.mock import patch

import attrs
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from rmtpy import api
from rmtpy.ensembles import GOE
from rmtpy.simulations.base_data import Data
from rmtpy.simulations.base_plot import Plot
from rmtpy.simulations.resonance_statistics.resonance_histogram import (
    ResonanceHistogramPlot,
)
from tests import delay_views as delay
from tests.resonance_support import plot_data
from tests.support import PlotTestCase, no_references, no_sampling


@dataclasses.dataclass(kw_only=True, eq=False)
class OutputPlot(Plot[Data]):
    @override
    def plot(self, path: str | Path) -> None:
        self.build_figure()
        draw_line = cast(Callable[..., object], self.ax.plot)
        _ = draw_line([0.0, 1.0], [1.0, 2.0])
        self.finish_plot(path)


class PlotTests(PlotTestCase):
    def setUp(self) -> None:
        super().setUp()

    def test_rendered_legend_uses_instance_styles_and_finalized_density_label(
        self,
    ) -> None:
        simulation = plot_data(fill=True)
        plot = ResonanceHistogramPlot(
            data=simulation.centers,
            context=simulation.manifest,
            histogram_color="Magenta",
            pdf_color="ForestGreen",
            pdf_width=2.5,
        )

        def save_figure(_figure: Figure, path: str | Path, **_options: object) -> None:
            _ = Path(path).write_bytes(b"legend test")

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(Figure, "savefig", new=save_figure),
        ):
            plot.plot(directory)

        legend = plot.ax.get_legend()
        assert legend is not None
        self.assertEqual(
            tuple(text.get_text() for text in legend.get_texts()),
            (plot.monte_carlo_label(), r"$\rho_{\mathrm{SC}}(E)$"),
        )
        self.assertEqual(plot.ax.lines[0].get_color(), "ForestGreen")
        self.assertEqual(plot.ax.lines[0].get_label(), plot.legend.labels[1])
        self.assertEqual(plot.ax.lines[0].get_linewidth(), 2.5)
        self.assertEqual(
            cast(Patch, plot.legend.handles[0]).get_facecolor(),
            (1.0, 0.0, 1.0, plot.histogram_alpha),
        )

    def test_closed_density_artists_use_explicit_styles_and_current_profiles(self):
        ensemble = GOE(num_majoranas=8, seed=123, max_spectral_polynomial_degree=0)
        plan = api.plan(
            ensemble,
            "spectra",
            sequence=ensemble.sequence,
            measurements=dict(fields=("energies",), coordinate="raw"),
        )
        with tempfile.TemporaryDirectory() as root:
            run = api.save(api.sample(plan, indices=[1, 2, 3], workers=1), store=root)
            grid = np.linspace(*ensemble.spectral_density.support, 81)
            histogram = api.histogram(run, quantity="levels", edges=grid)
            summary = api.coefficient_statistics(run, degree=0, grid=grid)
        with no_sampling():
            figure, axis = plt.subplots()
            stairs = histogram.plot(axis)
            reference, profile = summary.plot(axis)
            stairs.set_fill(True)
            stairs.set_facecolor("Magenta")
            stairs.set_alpha(0.5)
            reference.set_color("ForestGreen")
            reference.set_linewidth(2.5)
            legend = axis.legend()
            self.assertEqual(
                [entry.get_text() for entry in legend.get_texts()],
                [stairs.get_label(), reference.get_label(), profile.get_label()],
            )
            self.assertEqual(stairs.get_facecolor(), (1.0, 0.0, 1.0, 0.5))
            self.assertEqual(reference.get_color(), "ForestGreen")
            self.assertEqual(reference.get_linewidth(), 2.5)
            np.testing.assert_array_equal(stairs.get_data().values, histogram.density)
            np.testing.assert_array_equal(
                reference.get_ydata(), ensemble.spectral_density.weight_pdf(grid)
            )
            plt.close(figure)

    def test_public_plot_dispatchers_draw_saved_scientific_curves(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            run = delay.saved(root)
            result = delay.reopen(run, delay.estimate(run))
            curve = delay.reopen(run, delay.prediction(run))
            with no_sampling(), no_references():
                fig = delay.figure(result, curve)
                fig.canvas.draw()
                for ax in fig.axes:
                    self.assertTrue(ax.patches)
                    self.assertTrue(
                        any(line.get_label().startswith("Eq.") for line in ax.lines)
                    )
                    self.assertTrue(ax.collections)
                plt.close(fig)
                self.assertFalse(
                    delay.figure(result, curve, uncertainty=False).axes[0].collections
                )

    def test_raw_density_plots_use_finalized_coefficient_means(self) -> None:
        for family in ("spectral", "resonance"):
            for max_degree in (0, 2):
                with self.subTest(family=family, degree=max_degree):
                    simulation = plot_data(
                        max_degree=max_degree, fill=family == "resonance"
                    )
                    if family == "spectral":
                        ensemble = simulation.compound.ensemble
                        plan = api.plan(
                            ensemble,
                            "spectra",
                            sequence=ensemble.sequence,
                            measurements={"fields": ("energies",), "coordinate": "raw"},
                        )
                        with tempfile.TemporaryDirectory() as root:
                            run = api.save(
                                api.sample(plan, indices=[1, 2, 3], workers=1), store=root
                            )
                            density = ensemble.spectral_density
                            grid = np.linspace(*density.support, 75)
                            with no_sampling():
                                summary = api.coefficient_statistics(
                                    run, degree=max_degree, grid=grid
                                )
                                figure, axis = plt.subplots()
                                summary.plot(axis)
                            coefficients = np.mean(
                                [
                                    density.compute_variate_coeffs(row)
                                    for row in run.energies
                                ],
                                axis=0,
                            )
                            np.testing.assert_allclose(
                                summary.mean_profile,
                                density.variate_pdf(grid, coeffs=coefficients)
                                if max_degree
                                else density.weight_pdf(grid),
                            )
                            np.testing.assert_allclose(
                                axis.lines[-1].get_ydata(), summary.mean_profile
                            )
                            plt.close(figure)
                        continue
                    data = simulation.centers
                    plot = ResonanceHistogramPlot(
                        data=data,
                        context=simulation.manifest,
                        coefficient_histograms=simulation.coefficients,
                    )
                    density = simulation.compound.resonance_density
                    with no_sampling(), patch.object(Plot, "finish_plot"):
                        plot.plot(Path("unused"))
                    energies = np.asarray(plot.ax.lines[0].get_xdata(), dtype=float)
                    coefficients = np.array(
                        [
                            1.0,
                            *(
                                histogram.average_coefficient
                                for histogram in simulation.coefficients
                            ),
                        ]
                    )
                    expected = (
                        density.variate_pdf(energies, coeffs=coefficients)
                        if max_degree
                        else density.weight_pdf(energies)
                    )
                    np.testing.assert_allclose(
                        np.asarray(plot.ax.lines[0].get_ydata(), dtype=float), expected
                    )
                    plt.close(plot.fig)

    def test_uncertainty_bands_preserve_logarithmic_gaps_and_toggle(self) -> None:
        simulation = plot_data()
        plot = ResonanceHistogramPlot(
            data=simulation.centers, context=simulation.manifest
        )
        plot.build_figure()
        set_yscale = cast(Callable[..., object], plot.ax.set_yscale)
        _ = set_yscale("log")
        coordinates = np.arange(1.0, 7.0)
        means = np.array([2.0, 2.0, 0.5, 2.0, 2.0, 2.0])
        errors = np.array([0.2, 0.2, 1.0, np.nan, 0.3, 0.3])
        with patch.object(
            plot.ax,
            "fill_between",
            wraps=cast(Callable[..., object], plot.ax.fill_between),
        ) as fill:
            plot.draw_uncertainty_band(coordinates, means, errors, color="Blue", zorder=2)
            arguments = fill.call_args
            assert arguments is not None
            np.testing.assert_array_equal(
                cast(object, arguments.kwargs["where"]),
                [True, True, False, False, True, True],
            )
            np.testing.assert_allclose(
                arguments.args[1], [1.8, 1.8, np.nan, np.nan, 1.7, 1.7]
            )
            plot.show_uncertainty = False
            plot.draw_uncertainty_band(coordinates, means, errors, color="Blue", zorder=2)
            self.assertEqual(fill.call_count, 1)

    def test_spectral_overlay_matches_variants_and_draws_saved_curves(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            source = GOE(num_majoranas=8, seed=202)
            run = delay.saved(root, source=source)
            overlay = delay.saved_overlay(root, source)
            with no_sampling():
                for key in overlay["estimates"]:
                    power = api.load(key, store=root)
                    result = delay.estimate(
                        run, coordinate=power.coordinate, degree=power.details["degree"]
                    )
                    fig = delay.figure(result, overlay=overlay, scale=2.0)
                    for ax in fig.axes[2:]:
                        self.assertEqual(ax.get_yscale(), "log")
                        for line, y in zip(
                            ax.lines[:2], (power.ordinary, power.connected), strict=True
                        ):
                            np.testing.assert_array_equal(
                                line.get_xdata(), power.times / 2
                            )
                            np.testing.assert_array_equal(
                                line.get_ydata(), np.where(y > 0, y, np.nan)
                            )
                    plt.close(fig)

    def test_overlay_mismatches_fail_before_plot_output(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            source = GOE(num_majoranas=8, seed=202)
            result = delay.estimate(delay.saved(root, source=source))
            overlay = delay.saved_overlay(root, source)
            raw = api.load(overlay["estimates"][0], store=root)
            run = api.load(raw.parent_id, store=root)
            for times, window in (
                ([1.0e12, 1.0e13], None),
                ([1.0, 2.0], dict(kind="hard", left=-100, right=100, closed=True)),
            ):
                item = api.estimate(
                    run,
                    statistic=dict(kind="power", times=times, window=window),
                    uncertainty="delete_draw",
                )
                with self.assertRaises(ValueError):
                    delay.figure(result, overlay=delay.reopen(run, item))
            other = delay.estimate(
                delay.saved(root, source=attrs.evolve(source, interaction_strength=2.0))
            )
            with self.assertRaises(ValueError):
                delay.figure(other, overlay=overlay)
            for ids in ([raw.id, raw.id], overlay["estimates"][1:]):
                with self.assertRaises(ValueError):
                    delay.figure(result, overlay=dict(store=root, estimates=ids))
            self.assertEqual(
                len(delay.figure(result, overlay=raw, xlim=(0.005, 100.0)).axes), 4
            )

    def test_png_output_is_complete_and_never_overwritten(self) -> None:
        simulation = plot_data()
        plot = OutputPlot(data=Data(file_name="example"), context=simulation.manifest)
        with tempfile.TemporaryDirectory() as root:
            plot.plot(root)
            destination = Path(root) / "example_plot.png"
            image = destination.read_bytes()
            self.assertTrue(image.startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertFalse(tuple(Path(root).glob("*.partial.png")))
            with self.assertRaises(FileExistsError):
                plot.plot(root)
            self.assertEqual(destination.read_bytes(), image)

    def test_failed_output_removes_partial_files_and_closes_figure(self) -> None:
        simulation = plot_data()
        plot = OutputPlot(data=Data(file_name="example"), context=simulation.manifest)
        plot.build_figure()

        def fail(path: str | Path, **_arguments: object) -> None:
            _ = Path(path).write_bytes(b"incomplete png")
            raise OSError("render failed")

        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(plot.fig, "savefig", side_effect=fail),
        ):
            with self.assertRaises(OSError):
                plot.finish_plot(root)
            self.assertEqual(tuple(Path(root).iterdir()), ())
        self.assertFalse(plt.fignum_exists(plot.fig.number))


class SweepPlotTests(PlotTestCase):
    def setUp(self) -> None:
        super().setUp()

    def test_strength_paths_labels_and_delay_range(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            run = delay.saved(root, multipliers=(0.1, 1.0, 10.0))
            histogram = delay.reopen(run, delay.estimate(run))
            for i, m in enumerate(run.plan.multipliers):
                fig = delay.figure(histogram, strength=i)
                self.assertIn(f"m = {m:g}", fig.axes[0].get_title())
                np.testing.assert_allclose(
                    fig.axes[0].get_xlim(), histogram.values["edges"][[0, -1]]
                )
                plt.close(fig)
