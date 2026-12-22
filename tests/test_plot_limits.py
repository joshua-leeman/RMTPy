import inspect
import tempfile
from pathlib import Path
from typing import cast
from unittest.mock import patch

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.text import Text

from rmtpy import api, universal
from rmtpy._plotting import _pad_ylim, _set_tick_aligned_ylim
from rmtpy.ensembles import GOE, SYK, Poisson
from rmtpy.simulations import (
    ResonanceStatisticsSimulation,
    TimeDelayStatisticsSimulation,
    TransmissionCoefficientsSimulation,
)
from rmtpy.simulations.base_plot import Plot
from rmtpy.simulations.plot_axes import ConfigurableAxes, PlotAxes
from rmtpy.simulations.resonance_statistics._form_factors import (
    FormFactorsData,
    FormFactorsPlot,
    UnfoldedFormFactorsPlot,
)
from rmtpy.simulations.resonance_statistics.resonance_spacing_histogram import (
    ResonanceSpacingHistogramPlot,
)
from rmtpy.simulations.scattering_correlations.scattering_correlations import (
    ScatteringCorrelationsPlot,
)
from rmtpy.simulations.scattering_correlations.scattering_fluctuations import (
    ScatteringFluctuationsPlot,
)
from rmtpy.simulations.time_delay_statistics.time_delay_histogram import (
    TimeDelayHistogramPlot,
    UnfoldedTimeDelayHistogramPlot,
)
from rmtpy.simulations.transmission_coefficients.transmission_coefficients import (
    TransmissionCoefficientsPlot,
)
from rmtpy.simulations.transmission_coefficients.weisskopf_estimate import (
    WeisskopfEstimatePlot,
)
from tests.scattering_support import build_scattering_simulation, mock_references
from tests.support import (
    FAMILIES,
    PlotTestCase,
    build_simulation,
    no_references,
    no_sampling,
)
from tests.test_elastic_enhancement_factor import build as build_enhancement_simulation
from tests.test_time_delay_weisskopf import saved_overlay


class PlotLimitTests(PlotTestCase):
    def assert_balanced(self, axis: Axes, *, nonnegative: bool = False) -> None:
        lower, upper = axis.get_ylim()
        ticks = axis.get_yticks()
        ticks = ticks[(ticks >= lower) & (ticks <= upper)]
        self.assertGreaterEqual(len(ticks), 2)
        bounds = np.array([lower, ticks[0], ticks[-1], upper])
        if axis.get_yscale() == "log":
            self.assertGreater(lower, 0)
            bounds = np.log(bounds)
            ticks = np.log(ticks)
        zero_floor = nonnegative and axis.get_yscale() == "linear" and ticks[0] == 0
        if zero_floor:
            self.assertEqual(lower, 0)
        else:
            np.testing.assert_allclose(
                bounds[1] - bounds[0], bounds[3] - bounds[2], atol=1e-10
            )
        self.assertGreaterEqual(
            bounds[3] - bounds[2] + 1e-10, 0.05 * (bounds[2] - bounds[1])
        )
        steps = np.diff(ticks)
        np.testing.assert_allclose(steps, steps[0], rtol=1e-8, atol=1e-10)

    def draw(self, figure: Figure) -> None:
        # Exercise the renderer without requiring the production TeX installation.
        # Numeric ticks and labels are inspected separately before hiding text.
        for text in figure.findobj(Text):
            text.set_parse_math(False)
            text.set_visible(False)
        for axis in figure.axes:
            legend = axis.get_legend()
            if legend is not None:
                legend.set_visible(False)
        figure.canvas.draw()

    def test_every_plot_class_has_balanced_final_axes(self) -> None:
        seen: set[type] = set()
        finish = Plot.finish_plot

        def inspect_output(plot: Plot, path: str | Path) -> None:
            def save(figure: Figure, destination: str | Path, **_options: object) -> None:
                self.draw(figure)
                for axis in figure.axes:
                    if (
                        isinstance(plot, TransmissionCoefficientsPlot)
                        and not plot._custom_ylim
                    ):
                        np.testing.assert_array_equal(axis.get_ylim(), (0.0, 1.25))
                        np.testing.assert_array_equal(axis.get_yticks(), np.arange(7) / 5)
                        continue
                    if isinstance(
                        plot, (ScatteringCorrelationsPlot, ScatteringFluctuationsPlot)
                    ):
                        np.testing.assert_array_equal(axis.get_xlim(), (0.0, 5.5))
                        np.testing.assert_array_equal(
                            axis.get_xticks(), [0, 1, 2, 3, 4, 5]
                        )
                        self.assertFalse(plot._needs_ylim_padding)
                        continue
                    self.assert_balanced(
                        axis,
                        nonnegative=(
                            plot._nonnegative_ordinate
                            and (
                                axis is plot.ax or isinstance(plot, WeisskopfEstimatePlot)
                            )
                        ),
                    )
                if isinstance(plot, ResonanceSpacingHistogramPlot):
                    # Both fixed spacing windows must include every GOE/GUE/GSE
                    # reference peak, rather than cropping curves to remove space.
                    for line in plot.ax.lines:
                        values = np.asarray(line.get_ydata(), dtype=float)
                        self.assertGreaterEqual(plot.ax.get_ylim()[1], values.max())
                if isinstance(plot, FormFactorsPlot):
                    np.testing.assert_allclose(
                        np.log(plot.ax.get_ylim()) / np.log(plot.ensemble.dimension),
                        (-2.2, 0.2),
                    )
                seen.add(type(plot))
                _ = Path(destination).write_bytes(b"axis inspection")

            with patch.object(Figure, "savefig", new=save):
                finish(plot, path)

        with patch(
            "rmtpy.simulations.transmission_coefficients."
            "transmission_coefficients_simulation.NUM_THEORY_POINTS",
            5,
        ):
            for family in FAMILIES:
                with self.subTest(family=family), tempfile.TemporaryDirectory() as root:
                    simulation = build_simulation(family, max_degree=1)
                    with mock_references():
                        simulation.execute()
                    directory = simulation.save(root)
                    with (
                        no_sampling(),
                        no_references(),
                        patch.object(Plot, "finish_plot", new=inspect_output),
                    ):
                        simulation.plot(directory)
                        if isinstance(simulation, ResonanceStatisticsSimulation):
                            for cls, data in (
                                (FormFactorsPlot, simulation.raw_buffers.form_factors),
                                (
                                    UnfoldedFormFactorsPlot,
                                    simulation.wgt_unfolded_buffers.form_factors,
                                ),
                            ):
                                cls(data=data, context=simulation.manifest).plot(
                                    Path(root) / "base-form-factors"
                                )

        with tempfile.TemporaryDirectory() as root:
            enhancement = build_enhancement_simulation(degree=1)
            enhancement.execute()
            directory = enhancement.save(root)
            with (
                no_sampling(),
                patch.object(Plot, "finish_plot", new=inspect_output),
            ):
                enhancement.plot(directory)

        from rmtpy.simulations.transmission_coefficients.resonance_weisskopf_plot import (
            ResonanceWeisskopfPlot,
        )

        with tempfile.TemporaryDirectory() as root:
            resonance = build_simulation("resonance", max_degree=0)
            transmission = build_simulation("transmission", max_degree=0)
            assert isinstance(resonance, ResonanceStatisticsSimulation)
            assert isinstance(transmission, TransmissionCoefficientsSimulation)
            resonance.execute()
            transmission.execute()
            with patch.object(Plot, "finish_plot", new=inspect_output):
                ResonanceWeisskopfPlot(
                    data=resonance.raw_buffers.complex_energies,
                    context=resonance.manifest,
                    raw_theory=resonance.raw_transmission_theory,
                    weisskopf_data=transmission.results[1.0].weisskopf_data,
                ).plot(root)

        def descendants(cls: type) -> set[type]:
            children = set(cls.__subclasses__())
            return children | {child for cls in children for child in descendants(cls)}

        expected = {
            cls
            for cls in descendants(Plot)
            if cls.__module__.startswith("rmtpy.") and not inspect.isabstract(cls)
        }
        self.assertEqual(
            {cls.__name__ for cls in seen}, {cls.__name__ for cls in expected}
        )

    def test_ticks_and_labels_cannot_expand_explicit_limits(self) -> None:
        for logarithmic in (False, True):
            with self.subTest(logarithmic=logarithmic):
                figure, axis = plt.subplots()
                if logarithmic:
                    axis.set_yscale("log")
                axis.set_ylim(0.25, 1.625)
                axes = PlotAxes(
                    yticks=(0.1, 0.5, 1, 2),
                    ytick_labels=("below", "half", "one", "above"),
                    yticks_minor=(0.2, 0.75, 1.75),
                )
                axes.configure(cast(ConfigurableAxes, cast(object, axis)))
                figure.canvas.draw()
                np.testing.assert_array_equal(axis.get_ylim(), (0.25, 1.625))
                np.testing.assert_array_equal(axis.get_yticks(), (0.5, 1))
                self.assertEqual(
                    tuple(label.get_text() for label in axis.get_yticklabels()),
                    ("half", "one"),
                )
                np.testing.assert_array_equal(axis.get_yticks(minor=True), (0.75,))

    def test_density_presets_and_caller_limits_survive_configuration(self) -> None:
        for ensemble, upper in (
            (GOE(seed=123, num_majoranas=6), 3.25),
            (Poisson(seed=123, num_majoranas=6), 3.25),
            (SYK(seed=123, num_majoranas=8, q=2), 3.25),
            (SYK(seed=123, num_majoranas=8, q=4), 3.25),
        ):
            plan = api.plan(
                ensemble,
                "spectra",
                sequence=ensemble.sequence,
                measurements=dict(fields=("energies",), coordinate="raw"),
            )
            with tempfile.TemporaryDirectory() as root:
                run = api.save(api.sample(plan, indices=[1], workers=1), store=root)
                scale = np.pi * ensemble.spectral_radius
                data = api.histogram(
                    run,
                    quantity="levels",
                    edges=[-ensemble.spectral_radius, ensemble.spectral_radius],
                )
                for limits in (None, (0.25, 1.75)):
                    with self.subTest(ensemble=type(ensemble).__name__, limits=limits):
                        figure, axis = plt.subplots()
                        if limits is not None:
                            axis.set_ylim(np.asarray(limits) / scale)
                        data.plot(axis)
                        self.draw(figure)
                        np.testing.assert_allclose(
                            np.asarray(axis.get_ylim()) * scale,
                            (0, upper) if limits is None else limits,
                        )

    def test_reopened_powers_and_states_keep_caller_scales_and_labels(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        ensemble = GOE(seed=231, num_majoranas=8)
        plan = api.plan(
            ensemble,
            "states",
            sequence=ensemble.sequence,
            measurements=dict(
                fields=("energies", "populations"),
                coordinate="raw",
                initial=0,
                times=[0.125, 1.0, 2.0, 4.0],
            ),
        )
        run = api.save(api.sample(plan, indices=range(1, 6), workers=1), store=root)

        def reopen(result):
            return api.load(api.attach(run, result), store=root)

        state = reopen(
            api.estimate(
                run, statistic={"kind": "populations"}, uncertainty="delete_draw"
            )
        )
        curve = reopen(api.predict(run, model={"law": "measured"}, reference=None))
        power = reopen(
            api.estimate(
                run,
                statistic=dict(kind="power", times=state.times, window=None, single=0),
                uncertainty="delete_draw",
            )
        )
        for quantity, estimate, expected in (
            (
                "survival",
                state,
                [state.values["survival"], curve.values["predicted_survival"]],
            ),
            ("hs_ratio", state, [curve.values["hs_ratio"]]),
            (None, power, [power.ordinary, power.connected]),
        ):
            with (
                self.subTest(quantity=quantity),
                no_sampling(),
                patch(
                    "rmtpy.sampling.draw", side_effect=AssertionError("Unexpected draw")
                ),
            ):
                figure, axis = plt.subplots()
                axis.set_yscale("log", base=10 if quantity == "hs_ratio" else 8)
                if quantity != "hs_ratio":
                    axis.set_yticks([8**-2, 8**-1, 1])
                    axis.set_ylim(8**-2.2, 8**0.2)
                artists = api.plot(
                    estimate,
                    predictions=[curve] if quantity else [],
                    quantity=quantity,
                    axes=axis,
                )
                for artist, values in zip(
                    artists[: len(expected)], expected, strict=True
                ):
                    np.testing.assert_array_equal(
                        artist.lines[0].get_xdata(), state.times
                    )
                    np.testing.assert_array_equal(artist.lines[0].get_ydata(), values)
                if quantity == "hs_ratio":
                    _set_tick_aligned_ylim(axis)
                    self.assertLessEqual(axis.get_ylim()[0], min(expected[0]))
                    self.assertGreaterEqual(axis.get_ylim()[1], max(expected[0]))
                else:
                    np.testing.assert_allclose(
                        np.log(axis.get_ylim()) / np.log(8), [-2.2, 0.2]
                    )
                self.assertIn("1/E", axis.get_xlabel())
                self.assertIn("5/5", axis.get_legend().get_title().get_text())
                self.draw(figure)
                self.assert_balanced(axis)
        np.testing.assert_allclose(
            power.extra["single"],
            abs(np.exp(-1j * run.energies[0, :, None] * state.times).mean(axis=0)) ** 2,
        )

    def test_closed_spacings_keep_all_reference_peaks_visible(self):
        ensemble = GOE(seed=231, num_majoranas=8)
        plan = api.plan(
            ensemble,
            "spectra",
            sequence=ensemble.sequence,
            measurements=dict(fields=("energies",), coordinate="raw"),
        )
        root = self.enterContext(tempfile.TemporaryDirectory())
        run = api.save(api.sample(plan, indices=range(1, 7), workers=1), store=root)
        edges = np.linspace(0.0, 4.0, 81)
        histogram = api.histogram(
            run, quantity="state_spacings", coordinate="ensemble", edges=edges
        )
        figure, axis = plt.subplots()
        histogram.plot(axis)
        for beta in (0, 1, 2, 4):
            axis.plot(edges, universal.wigner_surmise(edges, dyson_index=beta))
        _set_tick_aligned_ylim(axis, nonnegative=True)
        self.draw(figure)
        for line in axis.lines:
            self.assertGreaterEqual(axis.get_ylim()[1], max(line.get_ydata()))

    def test_form_factor_overlay_retains_fixed_logarithmic_window(self) -> None:
        delays = build_simulation("delays", max_degree=1)
        assert isinstance(delays, TimeDelayStatisticsSimulation)
        delays.execute()
        with tempfile.TemporaryDirectory() as root:
            overlay = saved_overlay(root, delays.compound.ensemble)
            for buffers in (
                delays.results[1.0].raw_buffers,
                delays.results[1.0].wgt_unfolded_buffers,
                *delays.results[1.0].var_unfolded_buffers,
            ):
                data = buffers.time_delays[0]
                cls = (
                    TimeDelayHistogramPlot
                    if data.unfolding == "raw"
                    else UnfoldedTimeDelayHistogramPlot
                )
                for uncertainty in (True, False):
                    plot = cls(
                        data=data,
                        context=delays.manifest,
                        spectral_form_factors=overlay,
                        show_uncertainty=uncertainty,
                    )

                    def save(
                        figure: Figure,
                        path: str | Path,
                        *,
                        plot: TimeDelayHistogramPlot = plot,
                        **_options: object,
                    ) -> None:
                        self.draw(figure)
                        np.testing.assert_allclose(
                            np.log(plot.form_factors_ax.get_ylim())
                            / np.log(plot.ensemble.dimension),
                            (-2.2, 0.2),
                        )
                        np.testing.assert_allclose(
                            plot.log_form_factors_ax.get_ylim(),
                            plot.form_factors_ax.get_ylim(),
                        )
                        self.assert_balanced(plot.ax, nonnegative=True)
                        self.assert_balanced(plot.log_ax)
                        self.assert_balanced(plot.form_factors_ax)
                        self.assert_balanced(plot.log_form_factors_ax)
                        for axis in (plot.log_ax, plot.log_form_factors_ax):
                            self.assertEqual(len(axis.xaxis.get_minorticklocs()), 0)
                            self.assertEqual(len(axis.yaxis.get_minorticklocs()), 0)
                        self.assertEqual(
                            sum(axis.get_legend() is not None for axis in figure.axes), 2
                        )
                        _ = Path(path).write_bytes(b"overlay inspection")

                    with patch.object(Figure, "savefig", new=save):
                        plot.plot(
                            Path(root)
                            / f"{data.unfolding}-{data.polynomial_degree}-{uncertainty}"
                        )

    def test_form_factor_window_is_independent_of_extrema_and_errors(self) -> None:
        simulation = build_simulation("resonance", max_degree=0)
        assert isinstance(simulation, ResonanceStatisticsSimulation)
        dimension = simulation.compound.ensemble.dimension
        for unfolding, width in (("raw", None), ("weight", None), ("variate", 0.4)):
            data = FormFactorsData(
                dimension=dimension,
                num_times=5,
                unfolding=unfolding,
                polynomial_degree=1 if unfolding == "variate" else None,
                gaussian_window_width=width,
                file_name="form_factors",
            )
            data.form_factor[:] = [1e-30, 1e6, 0.1, 0, np.nan]
            data.connected_form_factor[:] = [1e-30, 1e6, 0.2, 0, np.nan]
            data.form_factor_standard_error[:] = 1e5
            data.connected_form_factor_standard_error[:] = 1e5
            cls = FormFactorsPlot if unfolding == "raw" else UnfoldedFormFactorsPlot
            for uncertainty in (False, True):
                with self.subTest(unfolding=unfolding, uncertainty=uncertainty):
                    plot = cls(
                        data=data,
                        context=simulation.manifest,
                        show_uncertainty=uncertainty,
                    )

                    def save(
                        figure: Figure, path: str | Path, **_options: object
                    ) -> None:
                        self.draw(figure)
                        np.testing.assert_allclose(
                            np.log(figure.axes[0].get_ylim()) / np.log(dimension),
                            (-2.2, 0.2),
                        )
                        _ = Path(path).write_bytes(b"fixed range inspection")

                    with (
                        tempfile.TemporaryDirectory() as root,
                        patch.object(Figure, "savefig", new=save),
                    ):
                        plot.plot(root)

    def test_cdo_ratio_encloses_extents_and_survival_has_fixed_log_window(self) -> None:
        for values in (
            [0.91, 1.08],
            [1.0000001, 1.0000009],
            [1, np.nextafter(1.0, 2.0)],
            [2, 2],
            [np.nan, -1, 0],
            [],
            [1e-15, 1e9],
        ):
            for survival in (False, True):
                with self.subTest(values=values, survival=survival):
                    figure, axis = plt.subplots()
                    axis.set_yscale("log", base=8 if survival else 10)
                    values_array = np.asarray(values, dtype=float)
                    valid = np.isfinite(values_array) & (values_array > 0)
                    axis.plot(
                        np.arange(len(values)), np.where(valid, values_array, np.nan)
                    )
                    if survival:
                        axis.set_yticks(
                            [8**-2, 8**-1, 1], labels=["$D^{-2}$", "$D^{-1}$", "$1$"]
                        )
                        axis.set_ylim(8**-2.2, 8**0.2)
                        _pad_ylim(axis)
                    else:
                        axis.yaxis.set_major_formatter(
                            lambda tick, _: "$10^{0}$" if tick == 1 else f"{tick:.17g}"
                        )
                        _set_tick_aligned_ylim(axis)
                    figure.canvas.draw()
                    self.assert_balanced(axis)
                    lower, upper = axis.get_ylim()
                    ticks = axis.get_yticks()
                    if survival:
                        np.testing.assert_allclose(
                            np.log((lower, upper)) / np.log(8), (-2.2, 0.2)
                        )
                        np.testing.assert_array_equal(ticks, [8**-2, 8**-1, 1])
                    else:
                        if valid.any():
                            self.assertLessEqual(lower, values_array[valid].min())
                            self.assertGreaterEqual(upper, values_array[valid].max())
                        self.assertLess(lower, ticks[0])
                        self.assertGreater(upper, ticks[-1])
                    labels = [label.get_text() for label in axis.get_yticklabels()]
                    self.assertEqual(len(labels), len(set(labels)))
                    if not survival:
                        for tick, label in zip(ticks, labels, strict=True):
                            if tick == 1:
                                self.assertEqual(label, "$10^{0}$")
                    plt.close(figure)

    def test_scattering_limits_follow_only_displayed_valid_errors(self) -> None:
        simulation = build_scattering_simulation()
        with mock_references():
            simulation.execute()
        data = simulation.results[1.0].data
        scale = data.num_open_channels
        data.connected_correlation[0] = np.array([-2, 0, 3]) / scale
        data.real_standard_error[0] = np.array([np.nan, -10, 3]) / scale
        data.theory_correlation[:, 0] = np.linspace(-3, 4, 5) / scale
        with tempfile.TemporaryDirectory() as root:
            for uncertainty, expected in ((True, (-0.1, 6.6)), (False, (-0.1, 4.4))):
                plot = ScatteringCorrelationsPlot(
                    data=data, context=simulation.manifest, show_uncertainty=uncertainty
                )
                with patch.object(Figure, "savefig", autospec=True) as save:
                    save.side_effect = lambda figure, path, **_kw: (
                        self.draw(figure),
                        Path(path).write_bytes(b"checked"),
                    )
                    plot.plot(Path(root) / str(uncertainty))
                np.testing.assert_allclose(plot.ax.get_ylim(), expected)
                self.assertEqual(plot.ax.get_yticks()[0], 0.0)

    def test_standalone_helper_includes_shared_data_and_uncertainty(self) -> None:
        figure, axes = plt.subplots(1, 2, sharey=True)
        axes[0].errorbar([0, 1], [0, 1], yerr=[0.1, 0.2])
        axes[1].fill_between([0, 1], [-2, -3], [4, 5])
        for axis in axes:
            _set_tick_aligned_ylim(axis)
        figure.canvas.draw()
        for axis in axes:
            self.assert_balanced(axis)
            lower, upper = axis.get_ylim()
            self.assertLessEqual(lower, -3)
            self.assertGreaterEqual(upper, 5)
            np.testing.assert_allclose((lower, upper), (-3.4, 5.4))

    def test_standalone_ticks_remain_aligned_after_layout_changes(self) -> None:
        figure, axis = plt.subplots(figsize=(9, 3.25))
        axis.plot([0, 1], [-0.5, 0.5])
        axis.set_ylim(-0.55, 0.78)
        _set_tick_aligned_ylim(axis)
        figure.tight_layout()
        figure.canvas.draw()
        self.assert_balanced(axis)
        first, last = axis.get_yticks()[[0, -1]]
        np.testing.assert_allclose(
            axis.get_ylim(), (first - 0.05 * (last - first), last + 0.05 * (last - first))
        )
