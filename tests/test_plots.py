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
from rmtpy import api
from rmtpy.simulations.base_data import Data
from rmtpy.simulations.base_plot import Plot
from rmtpy.simulations.coupling_sweep import CouplingSweepSimulation
from rmtpy.simulations.coupling_sweep_plot import CouplingPlot
from rmtpy.simulations.resonance_statistics._form_factors import (
    FormFactorsData,
    FormFactorsPlot,
)
from rmtpy.simulations.resonance_statistics.resonance_histogram import (
    ResonanceHistogramPlot,
)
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
from tests.test_time_delay_weisskopf import saved_overlay

PLOTTERS: dict[SimulationFamily, Callable[..., None]] = {
    "resonance": simulations.plot_resonance_statistics_simulation,
    "widths": simulations.plot_partial_widths_statistics_simulation,
    "delays": simulations.plot_time_delay_statistics_simulation,
    "transmission": simulations.plot_transmission_coefficients_simulation,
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
        simulation = build_simulation("resonance", max_degree=0)
        assert isinstance(simulation, simulations.ResonanceStatisticsSimulation)
        simulation.execute()
        plot = ResonanceHistogramPlot(
            data=simulation.raw_buffers.resonance_centers,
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
        simulation = build_simulation("delays", max_degree=0)
        ensemble = simulation.compound.ensemble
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
        for family in FAMILIES:
            with self.subTest(family=family), tempfile.TemporaryDirectory() as root:
                simulation = build_simulation(family)
                with mock_references():
                    simulation.execute()
                directory = simulation.save(root)
                before = deepcopy(simulation_ensemble(simulation).sequence)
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
                self.assertEqual(simulation_ensemble(simulation).sequence, before)
                for plot in plotted.values():
                    self.assertIsNot(plot.ensemble, simulation_ensemble(simulation))

    def test_raw_density_plots_use_finalized_coefficient_means(self) -> None:
        for family in ("spectral", "resonance"):
            for max_degree in (0, 2):
                with self.subTest(family=family, degree=max_degree):
                    simulation = build_simulation("resonance", max_degree=max_degree)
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
                    simulation.execute()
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
        simulation = build_simulation("resonance")
        assert isinstance(simulation, simulations.ResonanceStatisticsSimulation)
        plot = FormFactorsPlot(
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
        delays = build_simulation("delays", seed=202, realizs=2)
        assert isinstance(delays, TimeDelayStatisticsSimulation)
        delays.execute()
        with tempfile.TemporaryDirectory() as root:
            overlay = saved_overlay(root, delays.compound.ensemble)
            for buffers, expected in zip(
                (
                    delays.results[1.0].raw_buffers,
                    delays.results[1.0].wgt_unfolded_buffers,
                    *delays.results[1.0].var_unfolded_buffers,
                ),
                overlay.estimates,
                strict=True,
            ):
                data = buffers.time_delays[0]
                selected = overlay.validate(data)
                np.testing.assert_array_equal(
                    selected.ordinary, api.load(expected.id, store=root).ordinary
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
                    selected.ordinary,
                )
                np.testing.assert_allclose(
                    np.asarray(plot.form_factors_ax.lines[1].get_ydata(), dtype=float),
                    selected.connected,
                )
                plt.close(plot.fig)

    def test_overlay_mismatches_fail_before_plot_output(self) -> None:
        delays = build_simulation("delays")
        assert isinstance(delays, TimeDelayStatisticsSimulation)
        delays.execute()
        with tempfile.TemporaryDirectory() as root:
            overlay = saved_overlay(root, delays.compound.ensemble)
            mismatch = attrs.evolve(delays.compound.ensemble, interaction_strength=2.0)
            with no_sampling(), self.assertRaises(ValueError):
                SpectralFormFactorsOverlay.open(
                    store=root,
                    estimates=[item.id for item in overlay.estimates],
                    ensemble=mismatch,
                )
            raw = overlay.estimates[0]
            run = api.load(raw.parent_id, store=root)
            for times, window in (
                ([1e12, 1e13], None),
                ([1.0, 2.0], dict(kind="hard", left=-100, right=100, closed=True)),
            ):
                estimate = api.estimate(
                    run,
                    statistic=dict(kind="power", times=times, window=window),
                    uncertainty="delete_draw",
                )
                identifier = api.attach(run, estimate)
                with self.assertRaises(ValueError):
                    selected = SpectralFormFactorsOverlay.open(
                        store=root,
                        estimates=[identifier],
                        ensemble=delays.compound.ensemble,
                    )
                    selected.validate(delays.results[1.0].raw_buffers.time_delays[0])
            with self.assertRaises(ValueError):
                SpectralFormFactorsOverlay.open(
                    store=root,
                    estimates=[raw.id, raw.id],
                    ensemble=delays.compound.ensemble,
                )
            with self.assertRaises(ValueError):
                SpectralFormFactorsOverlay.open(
                    store=root, estimates=[raw.id], ensemble=delays.compound.ensemble
                ).validate(delays.results[1.0].wgt_unfolded_buffers.time_delays[0])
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
        simulation = build_simulation("resonance", max_degree=0)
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
        simulation = build_simulation("resonance", max_degree=0)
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
