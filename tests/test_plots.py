import dataclasses
import tempfile
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import cast, override
from unittest.mock import patch

import attrs
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import Patch

import rmtpy.simulations as simulations
from rmtpy.simulations.base_data import Data
from rmtpy.simulations.base_plot import Plot
from rmtpy.simulations.coupling_sweep import CouplingSweepSimulation
from rmtpy.simulations.coupling_sweep_plot import CouplingPlot
from rmtpy.simulations.form_factors import FormFactorsData
from rmtpy.simulations.resonance_statistics.resonance_histogram import (
    ResonanceHistogramPlot,
)
from rmtpy.simulations.spectral_statistics import SpectralStatisticsSimulation
from rmtpy.simulations.spectral_statistics.spectral_form_factors import (
    SpectralFormFactorsPlot,
)
from rmtpy.simulations.spectral_statistics.spectral_histogram import SpectralHistogramPlot
from rmtpy.simulations.time_delay_statistics import TimeDelayStatisticsSimulation
from rmtpy.simulations.time_delay_statistics.spectral_form_factors_overlay import (
    SpectralFormFactorsOverlay,
)
from rmtpy.simulations.time_delay_statistics.time_delay_histogram import (
    TimeDelayHistogramPlot,
    UnfoldedTimeDelayHistogramPlot,
)
from rmtpy.simulations.transmission_coefficients.transmission_coefficients import (
    TransmissionCoefficientsData,
)
from rmtpy.simulations.transmission_coefficients.weisskopf_estimate import (
    WeisskopfEstimateData,
    WeisskopfEstimatePlot,
)
from tests.scattering_support import mock_references
from tests.support import (
    FAMILIES,
    PlotTestCase,
    SimulationFamily,
    build_simulation,
    no_references,
    no_sampling,
    simulation_ensemble,
)

PLOTTERS: dict[SimulationFamily, Callable[..., None]] = {
    "spectral": simulations.plot_spectral_statistics_simulation,
    "resonance": simulations.plot_resonance_statistics_simulation,
    "widths": simulations.plot_partial_widths_statistics_simulation,
    "delays": simulations.plot_time_delay_statistics_simulation,
    "transmission": simulations.plot_transmission_coefficients_simulation,
    "cdo": simulations.plot_cdo_estimate_simulation,
    "correlations": simulations.plot_scattering_correlations_simulation,
}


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
        self.enterContext(
            patch(
                "rmtpy.simulations.transmission_coefficients.transmission_coefficients_simulation.NUM_THEORY_POINTS",
                5,
            )
        )

    def test_rendered_legend_uses_instance_styles_and_finalized_density_label(
        self,
    ) -> None:
        simulation = build_simulation("spectral", max_degree=0)
        assert isinstance(simulation, SpectralStatisticsSimulation)
        simulation.execute()
        plot = SpectralHistogramPlot(
            data=simulation.raw_buffers.levels,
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

    def test_public_plot_dispatchers_draw_saved_scientific_curves(self) -> None:
        for family in FAMILIES:
            with self.subTest(family=family), tempfile.TemporaryDirectory() as root:
                simulation = build_simulation(family)
                with mock_references():
                    simulation.execute()
                directory = simulation.save(root)
                before = deepcopy(simulation_ensemble(simulation).rng_state)
                configuration = deepcopy(simulation.manifest.configuration)
                plotted: dict[str, Plot[Data]] = {}

                def inspect_plot(
                    plot: Plot[Data],
                    path: str | Path,
                    plotted: dict[str, Plot[Data]] = plotted,
                    directory: Path = directory,
                ) -> None:
                    self.assertTrue((directory / plot.data.to_path).is_file())
                    plotted[plot.data.file_name] = plot
                    titles = [plot.axes.title]
                    if isinstance(plot, WeisskopfEstimatePlot):
                        titles.append(plot._linear_axes.title)
                    self.assertEqual(
                        sum(title.count(plot.simulation_statement()) for title in titles),
                        1,
                    )
                    self.assertNotIn("MC:", "\n".join(plot.legend.labels))
                    if isinstance(plot.data, FormFactorsData):
                        np.testing.assert_array_equal(
                            np.asarray(plot.ax.lines[0].get_xdata(), dtype=float),
                            plot.data.times,
                        )
                        np.testing.assert_allclose(
                            np.asarray(plot.ax.lines[0].get_ydata(), dtype=float),
                            plot.data.form_factor,
                        )
                        np.testing.assert_allclose(
                            np.asarray(plot.ax.lines[1].get_ydata(), dtype=float),
                            plot.data.connected_form_factor,
                        )
                        np.testing.assert_allclose(
                            np.asarray(plot.ax.lines[-1].get_ydata(), dtype=float),
                            plot.data.single_realiz_form_factor,
                        )
                    elif isinstance(plot.data, TransmissionCoefficientsData):
                        np.testing.assert_array_equal(
                            np.asarray(plot.ax.lines[0].get_xdata(), dtype=float),
                            plot.data.energies,
                        )
                        np.testing.assert_allclose(
                            np.asarray(plot.ax.lines[0].get_ydata(), dtype=float),
                            plot.data.transmission_coefficients,
                        )
                        np.testing.assert_array_equal(
                            np.asarray(plot.ax.lines[-1].get_xdata(), dtype=float),
                            plot.data.theory_energies,
                        )
                        np.testing.assert_allclose(
                            np.asarray(plot.ax.lines[-1].get_ydata(), dtype=float),
                            plot.data.theory_transmission_coefficients,
                        )
                    elif isinstance(plot.data, WeisskopfEstimateData):
                        np.testing.assert_allclose(
                            np.asarray(plot.ax.lines[0].get_ydata(), dtype=float),
                            plot.data.weisskopf_estimate,
                            equal_nan=True,
                        )
                    plt.close(plot.fig)

                with (
                    no_sampling(),
                    no_references(),
                    patch.object(Plot, "finish_plot", new=inspect_plot),
                    patch(
                        "rmtpy.simulations.transmission_coefficients."
                        + "transmission_coefficients_simulation.predict_transmission",
                        side_effect=AssertionError("Unexpected solve during plot"),
                    ),
                ):
                    PLOTTERS[family](directory=directory)
                self.assertEqual(set(plotted), {data.file_name for data in simulation})
                self.assertEqual(simulation.manifest.configuration, configuration)
                self.assertEqual(simulation_ensemble(simulation).rng_state, before)
                for plot in plotted.values():
                    self.assertIsNot(plot.ensemble, simulation_ensemble(simulation))

    def test_raw_density_plots_use_finalized_coefficient_means(self) -> None:
        for family in ("spectral", "resonance"):
            for max_degree in (0, 2):
                with self.subTest(family=family, degree=max_degree):
                    simulation = build_simulation(family, max_degree=max_degree)
                    simulation.execute()
                    if isinstance(simulation, SpectralStatisticsSimulation):
                        data = simulation.raw_buffers.levels
                        plot = SpectralHistogramPlot(
                            data=data,
                            context=simulation.manifest,
                            coefficient_histograms=simulation.coefficient_buffers,
                        )
                        density = simulation.ensemble.spectral_density
                    else:
                        assert isinstance(
                            simulation, simulations.ResonanceStatisticsSimulation
                        )
                        data = simulation.raw_buffers.resonance_centers
                        plot = ResonanceHistogramPlot(
                            data=data,
                            context=simulation.manifest,
                            coefficient_histograms=simulation.coefficient_buffers,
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
                                for histogram in simulation.coefficient_buffers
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
        simulation = build_simulation("spectral")
        assert isinstance(simulation, SpectralStatisticsSimulation)
        plot = SpectralFormFactorsPlot(
            data=simulation.raw_buffers.form_factors, context=simulation.manifest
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
        spectral = build_simulation("spectral", seed=101, realizs=3)
        delays = build_simulation("delays", seed=202, realizs=2)
        assert isinstance(spectral, SpectralStatisticsSimulation)
        assert isinstance(delays, TimeDelayStatisticsSimulation)
        spectral.execute()
        delays.execute()
        with tempfile.TemporaryDirectory() as root:
            saved = spectral.save(root)
            with no_sampling():
                overlay = SpectralFormFactorsOverlay.from_directory(
                    directory=saved, ensemble=delays.compound.ensemble
                )
            for buffers, expected in zip(
                (
                    delays.results[1.0].raw_buffers,
                    delays.results[1.0].wgt_unfolded_buffers,
                    *delays.results[1.0].var_unfolded_buffers,
                ),
                (
                    spectral.raw_buffers,
                    spectral.wgt_unfolded_buffers,
                    *spectral.var_unfolded_buffers,
                ),
                strict=True,
            ):
                data = buffers.time_delays[0]
                selected = overlay.validate(data)
                np.testing.assert_array_equal(
                    selected.form_factor, expected.form_factors.form_factor
                )
                plot_type = (
                    TimeDelayHistogramPlot
                    if data.unfolding == "raw"
                    else UnfoldedTimeDelayHistogramPlot
                )
                plot = plot_type(
                    data=data, context=delays.manifest, spectral_form_factors=overlay
                )
                with no_sampling(), patch.object(Plot, "finish_plot"):
                    plot.plot(Path(root))
                self.assertEqual(plot.form_factors_ax.get_yscale(), "log")
                np.testing.assert_array_equal(
                    np.asarray(plot.form_factors_ax.lines[0].get_xdata(), dtype=float),
                    selected.times,
                )
                np.testing.assert_allclose(
                    np.asarray(plot.form_factors_ax.lines[0].get_ydata(), dtype=float),
                    selected.form_factor,
                )
                np.testing.assert_allclose(
                    np.asarray(plot.form_factors_ax.lines[1].get_ydata(), dtype=float),
                    selected.connected_form_factor,
                )
                plt.close(plot.fig)

    def test_overlay_mismatches_fail_before_plot_output(self) -> None:
        spectral = build_simulation("spectral")
        delays = build_simulation("delays")
        assert isinstance(spectral, SpectralStatisticsSimulation)
        assert isinstance(delays, TimeDelayStatisticsSimulation)
        spectral.execute()
        delays.execute()
        with tempfile.TemporaryDirectory() as root:
            saved = spectral.save(Path(root) / "spectral")
            mismatch = attrs.evolve(delays.compound.ensemble, interaction_strength=2.0)
            with no_sampling(), self.assertRaises(ValueError):
                _ = SpectralFormFactorsOverlay.from_directory(
                    directory=saved, ensemble=mismatch
                )
            overlay = SpectralFormFactorsOverlay(simulation=spectral)
            data = delays.results[1.0].raw_buffers.time_delays[0]
            changed = attrs.evolve(data, support=(data.support[0] - 0.1, data.support[1]))
            output = Path(root) / "plots"
            plot = TimeDelayHistogramPlot(
                data=changed, context=delays.manifest, spectral_form_factors=overlay
            )
            with no_sampling(), patch.object(Plot, "finish_plot"):
                plot.plot(output)
            np.testing.assert_allclose(
                np.asarray(
                    np.asarray(plot.form_factors_ax.lines[0].get_xdata(), dtype=float)
                ),
                overlay.validate(changed).times,
            )

    def test_png_output_is_complete_and_never_overwritten(self) -> None:
        simulation = build_simulation("spectral", max_degree=0)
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
        simulation = build_simulation("spectral", max_degree=0)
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
        self.enterContext(
            patch(
                "rmtpy.simulations.transmission_coefficients.transmission_coefficients_simulation.NUM_THEORY_POINTS",
                5,
            )
        )

    def test_strength_paths_labels_and_delay_range(self) -> None:
        for family in ("transmission", "correlations", "delays"):
            with self.subTest(family=family), tempfile.TemporaryDirectory() as root:
                simulation = build_simulation(
                    family, max_degree=1, coupling_multipliers=(0.1, 1.0, 10.0)
                )
                assert isinstance(simulation, CouplingSweepSimulation)
                with mock_references():
                    simulation.execute()
                destination = simulation.save(root)
                paths = set()
                finish = Plot.finish_plot

                def inspect(
                    plot, path, *, paths=paths, simulation=simulation, finish=finish
                ):
                    directory = Path(path)
                    path = directory / f"{plot.file_name}.png"
                    self.assertNotIn(path, paths)
                    assert isinstance(plot, CouplingPlot)
                    np.testing.assert_allclose(
                        plot.compound.couplings,
                        plot.coupling_multiplier * simulation.compound.couplings,
                    )
                    self.assertNotIn("g=", plot.axes.title)
                    title = (
                        plot._linear_axes.title
                        if isinstance(plot, WeisskopfEstimatePlot)
                        else plot.axes.title
                    )
                    self.assertIn(plot.simulation_statement(), title)
                    self.assertIn(f"{plot.compound.coupling_alpha:.2f}]", title)
                    if isinstance(plot, TimeDelayHistogramPlot):
                        np.testing.assert_allclose(plot.xlim, plot.data.bins[[0, -1]])
                        self.assertFalse(
                            any("Captured" in text.get_text() for text in plot.ax.texts)
                        )
                        self.assertTrue(plot.pdf_legend.startswith(r"Eq.\ (16)"))
                    if not paths:
                        plot.dpi = 40
                        finish(plot, directory)
                        self.assertTrue(path.is_file())
                    paths.add(path)
                    plt.close(plot.fig)

                with (
                    no_sampling(),
                    no_references(),
                    patch.object(Plot, "finish_plot", new=inspect),
                ):
                    simulation.plot(destination)
                self.assertEqual(
                    len(paths),
                    {"transmission": 15, "correlations": 18, "delays": 30}[family],
                )
