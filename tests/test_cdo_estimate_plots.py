import tempfile
from itertools import product
from pathlib import Path
from typing import Literal, cast
from unittest.mock import patch

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from scipy.special import xlogy

from rmtpy.ensembles import GOE, GSE, GUE, ManyBodyEnsemble, Poisson
from rmtpy.simulations import (
    CDOEstimateSimulation,
    plot_cdo_estimate_simulation,
)
from rmtpy.simulations.cdo_estimate import CDOEstimateData
from rmtpy.simulations.cdo_estimate.cdo_estimate.cdo_estimate_data import RealSeries
from rmtpy.simulations.cdo_estimate.cdo_estimate.cdo_estimate_plot import (
    CDO_EXCESS_POWERS,
    CDOEstimatePlot,
    CDOPlotMode,
    ScaledExcessView,
)
from rmtpy.simulations.cdo_estimate.cdo_estimate_plot_axes import (
    CDOAxes,
    configure_linear_y_axis,
)
from rmtpy.simulations.cdo_estimate.cdo_estimate_statistics import (
    CDOQuantity,
    cdo_estimate_and_standard_error,
)
from rmtpy.simulations.cdo_estimate.density_statistics import LossMode, plotted_loss
from rmtpy.simulations.cdo_estimate.mean_state_plots import (
    MeanStateTraceDistancePlot,
    PurityPlot,
    VonNeumannEntropyPlot,
)
from rmtpy.simulations.cdo_estimate.survival_probability import SurvivalProbabilityPlot
from rmtpy.simulations.form_factors import FormFactorsData
from rmtpy.simulations.plot_axes import ConfigurableAxes
from rmtpy.simulations.spectral_statistics.spectral_form_factors.spectral_form_factors_plot import (
    SpectralFormFactorsPlot,
    UnfoldedSpectralFormFactorsPlot,
)
from tests.cdo_support import reference_for
from tests.support import PlotTestCase, no_sampling

PLOT_CASES: tuple[tuple[CDOQuantity, CDOPlotMode], ...] = (
    ("hilbert_schmidt_divergence", "absolute"),
    ("hilbert_schmidt_divergence", "scaled_excess"),
    ("hilbert_schmidt_divergence", "ratio"),
    ("kullback_leibler_divergence", "absolute"),
    ("kullback_leibler_divergence", "scaled_excess"),
    ("kullback_leibler_divergence", "ratio"),
)


def save_figure_stub(_figure: Figure, path: str | Path, **_options: object) -> None:
    _ = Path(path).write_bytes(b"cdo plot test")


class CDOPlotTests(PlotTestCase):
    def make_data(
        self, ensemble: ManyBodyEnsemble, unfolding: str = "raw", *, num_times: int = 7
    ) -> CDOEstimateData:
        from rmtpy.simulations.cdo_estimate.cdo_estimate.cdo_estimate_data import (
            CDOFormFactor,
        )

        data = CDOEstimateData(
            dimension=ensemble.dimension,
            num_times=num_times,
            initial_state_index=1,
            unfolding=unfolding,
            polynomial_degree=1 if unfolding == "variate" else None,
            file_name="cdo_estimate"
            if unfolding == "raw"
            else f"cdo_estimate_{unfolding}_unfolded",
            logD_time_support=(-0.5, 1.5) if unfolding == "raw" else (-1.5, 0.5),
        )
        data.bind_form_factors(
            tuple(
                CDOFormFactor(
                    role=cast(Literal["ensemble", "GOE", "GUE", "GSE"], role),
                    label=role,
                    dyson_index=beta,
                    form_factor=np.full(num_times, 0.5),
                    standard_error=np.full(
                        num_times, 0.01 if role == "ensemble" else 0.0
                    ),
                )
                for role, beta in (
                    ("ensemble", ensemble.dyson_index),
                    ("GOE", 1),
                    ("GUE", 2),
                    ("GSE", 4),
                )
            )
        )
        data.populations[:] = 0.6 / (ensemble.dimension - 1)
        data.populations[1] = 0.4
        data.survival_cross_products[:] = 0.02
        object.__setattr__(data, "realizs", 3)
        data.compute_statistics()
        return data

    def test_late_time_zoom_preserves_curves_bands_and_shared_time(self) -> None:
        ensemble = GOE(num_majoranas=6, seed=123, max_spectral_polynomial_degree=0)
        context = CDOEstimateSimulation(
            ensemble=ensemble, realizs=3, spectral_reference=reference_for(ensemble)
        ).manifest
        values = np.array([0, 1000, 2, 2, 2, 20, 20.5])
        errors = np.full(7, 0.2)
        original_values, original_errors = values.copy(), errors.copy()
        for unfolding in ("raw", "weight", "variate"):
            data = self.make_data(ensemble, unfolding)
            for quantity in (
                "hilbert_schmidt_divergence",
                "kullback_leibler_divergence",
            ):
                for mode in ("paired", "scaled_excess"):
                    for visible in (True, False):
                        with self.subTest(
                            unfolding=unfolding,
                            quantity=quantity,
                            mode=mode,
                            visible=visible,
                        ):

                            def panel_loss(
                                data: CDOEstimateData,
                                quantity: str,
                                mode: LossMode,
                                column: int,
                            ) -> tuple[RealSeries, RealSeries | None]:
                                if mode == "scaled_excess":
                                    return values + column - 1, errors
                                return plotted_loss(data, quantity, mode, column)

                            plot = CDOEstimatePlot(
                                data=data,
                                context=context,
                                form_factors=data.prepared_form_factors,
                                quantity=quantity,
                                mode=cast(CDOPlotMode, mode),
                                show_uncertainty=visible,
                            )
                            with (
                                tempfile.TemporaryDirectory() as root,
                                patch(
                                    "rmtpy.simulations.cdo_estimate.cdo_estimate.cdo_estimate_plot.plotted_loss",
                                    side_effect=panel_loss,
                                ) as loss,
                                patch.object(Figure, "savefig", new=save_figure_stub),
                            ):
                                plot.plot(root)
                            axis = plot.scaled_excess_ax if mode == "paired" else plot.ax
                            inset = plot.scaled_excess_inset_ax
                            assert inset is not None
                            self.assertEqual(
                                sum(
                                    call.args[2] == "scaled_excess"
                                    for call in loss.call_args_list
                                ),
                                2,
                            )
                            # The lower bound includes the midpoint and rendered bands;
                            # the upper bound uses only the larger midpoint curve value.
                            error = 0.2 if visible else 0.0
                            lower, upper = 2 - error, 21.5 + error
                            padding = 0.1 * (upper - lower)
                            np.testing.assert_allclose(
                                axis.get_ylim(), (lower - padding, 1.1 * 3)
                            )
                            self.assertGreaterEqual(inset.get_ylim()[1], 1001 + error)
                            self.assertEqual(len(axis.collections), 2 if visible else 0)
                            self.assertEqual(
                                len(inset.collections), len(axis.collections)
                            )
                            for line, full_line in zip(
                                axis.lines, inset.lines, strict=True
                            ):
                                np.testing.assert_array_equal(
                                    line.get_xydata(), full_line.get_xydata()
                                )
                                self.assertEqual(
                                    line.get_linestyle(), full_line.get_linestyle()
                                )
                                self.assertEqual(line.get_color(), full_line.get_color())
                            for band, full_band in zip(
                                axis.collections, inset.collections, strict=True
                            ):
                                for path, full_path in zip(
                                    band.get_paths(), full_band.get_paths(), strict=True
                                ):
                                    np.testing.assert_array_equal(
                                        path.vertices, full_path.vertices
                                    )
                            np.testing.assert_array_equal(
                                axis.get_xlim(), inset.get_xlim()
                            )
                            self.assertEqual(axis.get_yscale(), "linear")
                            self.assertEqual(inset.get_yscale(), "linear")
                            self.assertEqual(inset.get_title(), "All times")
                            self.assertTrue(
                                all(
                                    float(label.get_text().strip("$")) == tick
                                    and "." not in label.get_text()
                                    and "+" not in label.get_text()
                                    for tick, label in zip(
                                        inset.get_yticks(),
                                        inset.get_yticklabels(),
                                        strict=True,
                                    )
                                )
                            )
                            self.assertIsNotNone(plot.ax.get_legend())
                            if mode == "paired":
                                self.assertIsNone(axis.get_legend())
                            self.assertIn(
                                "Late-time zoom",
                                [text.get_text() for text in axis.texts],
                            )
                            if mode == "paired":
                                self.assertTrue(
                                    plot.ax.get_shared_x_axes().joined(plot.ax, axis)
                                )
                                np.testing.assert_array_equal(
                                    plot.ax.get_xlim(), axis.get_xlim()
                                )
        np.testing.assert_array_equal(values, original_values)
        np.testing.assert_array_equal(errors, original_errors)

    def test_zoom_interpolates_standard_midpoint_even_when_cropped(self) -> None:
        ensemble = GOE(num_majoranas=6, seed=123, max_spectral_polynomial_degree=0)
        context = CDOEstimateSimulation(
            ensemble=ensemble, realizs=3, spectral_reference=reference_for(ensemble)
        ).manifest
        # The midpoint is halfway between samples 2 and 3 in log time.
        # Its curve values are 3 and 1, while subsequent values reach 6.
        high = np.array([0, 1000, 1, 5, 6, 6.0])
        low = np.array([0, 900, 0, 2, 4, 4.0])
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(Figure, "savefig", new=save_figure_stub),
        ):
            for unfolding, quantity, mode, dominant, visible, cropped in product(
                ("raw", "weight", "variate"),
                ("hilbert_schmidt_divergence", "kullback_leibler_divergence"),
                ("paired", "scaled_excess"),
                (1, 2),
                (False, True),
                (False, True),
            ):
                data = self.make_data(ensemble, unfolding, num_times=6)
                with self.subTest(
                    unfolding=unfolding,
                    quantity=quantity,
                    mode=mode,
                    dominant=dominant,
                    visible=visible,
                    cropped=cropped,
                ):

                    def panel_loss(
                        data: CDOEstimateData,
                        quantity: str,
                        mode: LossMode,
                        column: int,
                        *,
                        dominant_column: int = dominant,
                    ) -> tuple[RealSeries, RealSeries | None]:
                        if mode == "scaled_excess":
                            values = high if column == dominant_column else low
                            return values, np.full(6, 0.2)
                        return plotted_loss(data, quantity, mode, column)

                    plot = CDOEstimatePlot(
                        data=data,
                        context=context,
                        form_factors=data.prepared_form_factors,
                        quantity=quantity,
                        mode=cast(CDOPlotMode, mode),
                        scaled_excess_view="late_time",
                        xlim=(data.times[4], data.times[5]) if cropped else (),
                        show_uncertainty=visible,
                        overwrite=True,
                    )
                    with patch(
                        "rmtpy.simulations.cdo_estimate.cdo_estimate.cdo_estimate_plot.plotted_loss",
                        side_effect=panel_loss,
                    ):
                        plot.plot(root)
                    axis = plot.scaled_excess_ax if mode == "paired" else plot.ax
                    self.assertIsNotNone(plot.scaled_excess_inset_ax)
                    # Interpolated midpoint 1 sets the minimum;
                    # rendered error bands extend [1, 6] by 0.2.
                    expected_lower = 0.26 if visible else 0.5
                    np.testing.assert_allclose(axis.get_ylim(), (expected_lower, 3.3))
        np.testing.assert_array_equal(high, [0, 1000, 1, 5, 6, 6])
        np.testing.assert_array_equal(low, [0, 900, 0, 2, 4, 4])

    def test_zoom_preserves_bounds_without_usable_goe_gue_midpoint(self) -> None:
        for ensemble_type in (GOE, GSE):
            ensemble = ensemble_type(
                num_majoranas=6, seed=123, max_spectral_polynomial_degree=0
            )
            context = CDOEstimateSimulation(
                ensemble=ensemble, realizs=3, spectral_reference=reference_for(ensemble)
            ).manifest
            for unfolding in ("raw", "weight", "variate"):
                for values in (
                    # An exact but nonfinite midpoint.
                    [0, 1000, 5, np.nan, 5, 20, 21],
                    # Never interpolate across a nonfinite neighbor.
                    [0, 1000, np.nan, 5, 20, 21],
                ):
                    with self.subTest(
                        ensemble=ensemble_type, unfolding=unfolding, values=values
                    ):
                        data = self.make_data(ensemble, unfolding, num_times=len(values))
                        plot = CDOEstimatePlot(
                            data=data,
                            context=context,
                            form_factors=data.prepared_form_factors,
                        )
                        with (
                            tempfile.TemporaryDirectory() as root,
                            patch.object(Figure, "savefig", new=save_figure_stub),
                            patch(
                                "rmtpy.simulations.cdo_estimate.cdo_estimate.cdo_estimate_plot.plotted_loss",
                                return_value=(np.array(values, dtype=float), None),
                            ),
                        ):
                            plot.plot(root)
                        self.assertIsNotNone(plot.scaled_excess_inset_ax)
                        np.testing.assert_allclose(
                            plot.scaled_excess_ax.get_ylim(), (19.9, 21.1)
                        )

    def test_inset_ticks_are_unsigned_integers_at_small_and_large_scales(self) -> None:
        ensemble = GOE(num_majoranas=6, seed=123, max_spectral_polynomial_degree=0)
        context = CDOEstimateSimulation(
            ensemble=ensemble, realizs=3, spectral_reference=reference_for(ensemble)
        ).manifest
        data = self.make_data(ensemble)
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(Figure, "savefig", new=save_figure_stub),
        ):
            for quantity in (
                "hilbert_schmidt_divergence",
                "kullback_leibler_divergence",
            ):
                for peak in (0.1, 400, 1e6):
                    with self.subTest(quantity=quantity, peak=peak):
                        values = peak * np.array([0, 1, 0.01, 0.009, 0.008, 0.007, 0.006])
                        plot = CDOEstimatePlot(
                            data=data,
                            context=context,
                            form_factors=data.prepared_form_factors,
                            quantity=quantity,
                            scaled_excess_view="late_time",
                            overwrite=True,
                        )
                        with patch(
                            "rmtpy.simulations.cdo_estimate.cdo_estimate.cdo_estimate_plot.plotted_loss",
                            return_value=(values, None),
                        ):
                            plot.plot(root)
                        inset = plot.scaled_excess_inset_ax
                        assert inset is not None
                        self.assertGreaterEqual(inset.get_ylim()[1], peak)
                        self.assertGreaterEqual(len(inset.get_yticks()), 2)
                        for label in inset.get_yticklabels():
                            self.assertTrue(label.get_text().strip("$").isdecimal())
                        offset = inset.yaxis.get_major_formatter().get_offset()
                        if peak == 1e6:
                            self.assertEqual(offset, r"$\times 10^{5}$")
                            np.testing.assert_array_equal(
                                [
                                    int(label.get_text().strip("$"))
                                    for label in inset.get_yticklabels()
                                ],
                                inset.get_yticks() / 1e5,
                            )
                        else:
                            self.assertFalse(offset)

    def test_zoom_view_controls_and_explicit_limits(self) -> None:
        ensemble = GOE(num_majoranas=6, seed=123, max_spectral_polynomial_degree=0)
        context = CDOEstimateSimulation(
            ensemble=ensemble, realizs=3, spectral_reference=reference_for(ensemble)
        ).manifest
        data = self.make_data(ensemble)
        for mode in ("paired", "scaled_excess"):
            for view in ("auto", "full", "late_time"):
                for explicit in (False, True):
                    with self.subTest(mode=mode, view=view, explicit=explicit):
                        # A modest full range should zoom only when forced.
                        values = np.array([20, 24, 21, 21, 21, 20, 21.0])
                        plot = CDOEstimatePlot(
                            data=data,
                            context=context,
                            form_factors=data.prepared_form_factors,
                            mode=cast(CDOPlotMode, mode),
                            scaled_excess_view=view,
                            scaled_excess_ylim=(8, 12)
                            if explicit and mode == "paired"
                            else (),
                            ylim=(8, 12) if explicit and mode == "scaled_excess" else (),
                        )
                        with (
                            tempfile.TemporaryDirectory() as root,
                            patch(
                                "rmtpy.simulations.cdo_estimate.cdo_estimate.cdo_estimate_plot.plotted_loss",
                                return_value=(values, None),
                            ),
                            patch.object(Figure, "savefig", new=save_figure_stub),
                        ):
                            plot.plot(root)
                        axis = plot.scaled_excess_ax if mode == "paired" else plot.ax
                        self.assertEqual(
                            plot.scaled_excess_inset_ax is not None,
                            view == "late_time" and not explicit,
                        )
                        if explicit:
                            np.testing.assert_array_equal(axis.get_ylim(), (8, 12))
                        elif view != "late_time":
                            self.assertEqual(axis.get_ylim()[0], 0)
                            self.assertGreaterEqual(axis.get_ylim()[1], 24)
        with self.assertRaisesRegex(ValueError, "Unknown scaled-excess view"):
            _ = CDOEstimatePlot(
                data=data,
                context=context,
                form_factors=data.prepared_form_factors,
                scaled_excess_view=cast(ScaledExcessView, cast(object, "invalid")),
            )

    def test_zoom_threshold_window_and_fallbacks(self) -> None:
        ensemble = GOE(num_majoranas=6, seed=123, max_spectral_polynomial_degree=0)
        context = CDOEstimateSimulation(
            ensemble=ensemble, realizs=3, spectral_reference=reference_for(ensemble)
        ).manifest
        data = self.make_data(ensemble)
        for case, values, xlim, expected in (
            ("threshold", [0, 60, 5, 5, 5, 9, 11], (), True),
            ("below_threshold", [0, 59, 5, 5, 5, 9, 11], (), False),
            ("expanded_window_prevents_zoom", [0, 30, 5, 5, 5, 9, 11], (), False),
            (
                "peak_outside_view",
                [1000, 20, 20, 20, 20, 20, 21],
                (data.times[1], data.times[-1]),
                False,
            ),
            (
                "no_late_times",
                [0, 1000, 5, 5, 5, 9, 11],
                (data.times[0], data.times[2]),
                False,
            ),
            (
                "one_late_time",
                [0, 1000, 5, 5, 5, 9, 11],
                (data.times[0], data.times[3]),
                False,
            ),
            ("one_post_heisenberg_point", [0, 1000, 5, 5, 5, np.nan, 11], (), True),
            (
                "one_finite_late_time",
                [0, 1000, 5, np.nan, np.nan, np.nan, 11],
                (),
                False,
            ),
            ("constant_tail", [0, 1000, 5, 11, 11, 11, 11], (), False),
            ("nonfinite_tail", [0, 1000, 5, 5, 5, np.nan, np.inf], (), False),
            ("zero", [0] * 7, (), False),
            ("nonfinite", [np.nan] * 7, (), False),
            ("missing_references", [0, 1000, 5, 5, 5, 9, 11], (), False),
        ):
            with self.subTest(case=case):
                plot = CDOEstimatePlot(
                    data=data,
                    context=context,
                    form_factors=data.prepared_form_factors[:1]
                    if case == "missing_references"
                    else data.prepared_form_factors,
                    mode="paired",
                    xlim=tuple(float(t) for t in xlim),
                )
                with (
                    tempfile.TemporaryDirectory() as root,
                    patch(
                        "rmtpy.simulations.cdo_estimate.cdo_estimate.cdo_estimate_plot.plotted_loss",
                        return_value=(np.array(values, dtype=float), None),
                    ),
                    patch.object(Figure, "savefig", new=save_figure_stub),
                ):
                    plot.plot(root)
                self.assertEqual(plot.scaled_excess_inset_ax is not None, expected)

    def test_zoom_uses_only_rendered_uncertainty(self) -> None:
        ensemble = GOE(num_majoranas=6, seed=123, max_spectral_polynomial_degree=0)
        context = CDOEstimateSimulation(
            ensemble=ensemble, realizs=3, spectral_reference=reference_for(ensemble)
        ).manifest
        data = self.make_data(ensemble)
        values = np.array([0, 1000, 5, 5, 5, 20, 21.0])
        for visible, alpha, error, expected in (
            (True, 0.18, 1000.0, False),
            (False, 0.18, 1000.0, True),
            (True, 0.0, 1000.0, True),
            (True, 0.18, np.nan, True),
        ):
            with self.subTest(visible=visible, alpha=alpha, error=error):
                errors = np.array([0, 0, 0, 0, 0, error, error])
                plot = CDOEstimatePlot(
                    data=data,
                    context=context,
                    form_factors=data.prepared_form_factors,
                    mode="scaled_excess",
                    show_uncertainty=visible,
                    uncertainty_band_alpha=alpha,
                )
                with (
                    tempfile.TemporaryDirectory() as root,
                    patch(
                        "rmtpy.simulations.cdo_estimate.cdo_estimate.cdo_estimate_plot.plotted_loss",
                        return_value=(values, errors),
                    ),
                    patch.object(Figure, "savefig", new=save_figure_stub),
                ):
                    plot.plot(root)
                self.assertEqual(plot.scaled_excess_inset_ax is not None, expected)

    def test_losses_modes_and_reference_selection(self) -> None:
        for ensemble_type in (GOE, GSE, GUE, Poisson):
            ensemble = ensemble_type(
                num_majoranas=6, seed=123, max_spectral_polynomial_degree=0
            )
            context = CDOEstimateSimulation(
                ensemble=ensemble,
                realizs=3,
                spectral_reference=reference_for(ensemble),
                initial_state_index=1,
            ).manifest
            for unfolding in ("raw", "weight", "variate"):
                data = self.make_data(ensemble, unfolding)
                for quantity, mode in PLOT_CASES:
                    plot = CDOEstimatePlot(
                        data=data,
                        context=context,
                        form_factors=data.prepared_form_factors,
                        quantity=quantity,
                        mode=mode,
                    )
                    with patch.object(CDOEstimatePlot, "finish_plot"):
                        plot.plot(Path("unused"))
                    expected_roles = (
                        ("ensemble", "GSE")
                        if ensemble.dyson_index == 4
                        else ("ensemble", "GOE", "GUE")
                    )
                    if mode == "scaled_excess":
                        expected_roles = tuple(
                            role for role in expected_roles if role != "ensemble"
                        )
                    self.assertEqual(
                        tuple(reference.role for _, reference in plot._references),
                        expected_roles,
                    )
                    self.assertEqual(
                        tuple(index for index, _ in plot._references),
                        tuple(
                            index
                            for index, reference in enumerate(data.prepared_form_factors)
                            if reference.role in expected_roles
                        ),
                    )
                    if mode == "scaled_excess":
                        self.assertFalse(
                            any("empirical" in label for label in plot.legend.labels)
                        )
                        self.assertEqual(plot.ax.get_ylim()[0], 0)
                    for line, (index, reference) in zip(
                        plot.ax.lines, plot._references, strict=True
                    ):
                        hs = quantity == "hilbert_schmidt_divergence"
                        baseline = (
                            1 - np.sum(data.populations**2, axis=0)
                            if hs
                            else -np.sum(
                                xlogy(data.populations, data.populations), axis=0
                            )
                        )
                        if index == 0:
                            expected = baseline.copy()
                        else:
                            expected, _ = cdo_estimate_and_standard_error(
                                quantity=quantity,
                                dimension=data.dimension,
                                survival_probability=data.survival_probability,
                                survival_standard_error=data.survival_probability_standard_error,
                                reference=reference,
                            )
                        opacity = (
                            0.75
                            if mode == "scaled_excess"
                            and reference.role in ("GOE", "GUE")
                            else 1.0
                        )
                        self.assertEqual(line.get_alpha(), opacity)
                        handle = plot.legend.handles[
                            list(plot._references).index((index, reference))
                        ]
                        assert isinstance(handle, Line2D)
                        self.assertEqual(handle.get_alpha(), opacity)
                        self.assertEqual(
                            line.get_zorder(), 2 if reference.role == "ensemble" else 3
                        )
                        if mode == "absolute":
                            expected /= (
                                (1 - 1 / data.dimension) if hs else np.log(data.dimension)
                            )
                        elif mode == "scaled_excess":
                            expected = (
                                expected - baseline
                            ) * data.dimension ** CDO_EXCESS_POWERS[quantity]
                        else:
                            expected = expected / baseline
                        valid = np.isfinite(expected)
                        if mode == "ratio":
                            valid &= expected > 0
                        np.testing.assert_allclose(
                            np.asarray(line.get_ydata()),
                            np.where(valid, expected, np.nan),
                        )
                    self.assertEqual(plot.ax.get_xscale(), "log")
                    self.assertEqual(
                        plot.ax.get_yscale(), "log" if mode == "ratio" else "linear"
                    )
                    self.assertNotIn("trace_distance", plot.file_name)
                    plt.close(plot.fig)

    def test_paired_panels_match_standalone_plots_and_share_time_axis(self) -> None:
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(Figure, "savefig", new=save_figure_stub),
        ):
            for ensemble_type in (GOE, GUE, GSE, Poisson):
                ensemble = ensemble_type(
                    num_majoranas=6, seed=123, max_spectral_polynomial_degree=0
                )
                context = CDOEstimateSimulation(
                    ensemble=ensemble,
                    realizs=3,
                    spectral_reference=reference_for(ensemble),
                ).manifest
                for unfolding in ("raw", "weight", "variate"):
                    data = self.make_data(ensemble, unfolding)
                    data.divergence_standard_errors[:] = 0.01
                    original_populations = data.populations.copy()
                    original_errors = data.divergence_standard_errors.copy()
                    for quantity in (
                        "hilbert_schmidt_divergence",
                        "kullback_leibler_divergence",
                    ):
                        with self.subTest(
                            ensemble=ensemble_type, unfolding=unfolding, quantity=quantity
                        ):
                            paired, absolute, excess = (
                                CDOEstimatePlot(
                                    data=data,
                                    context=context,
                                    form_factors=data.prepared_form_factors,
                                    quantity=cast(CDOQuantity, quantity),
                                    mode=mode,
                                    overwrite=True,
                                )
                                for mode in ("paired", "absolute", "scaled_excess")
                            )
                            for plot in (paired, absolute, excess):
                                plot.plot(root)
                            self.assertEqual(paired.file_name, absolute.file_name)
                            self.assertEqual(len(paired.fig.axes), 2)
                            width, height = plt.rcParams["figure.figsize"]
                            np.testing.assert_allclose(
                                paired.fig.get_size_inches(), (width, 1.5 * height)
                            )
                            self.assertAlmostEqual(
                                paired.ax.get_position().height,
                                paired.scaled_excess_ax.get_position().height,
                            )
                            self.assertTrue(
                                paired.ax.get_shared_x_axes().joined(
                                    paired.ax, paired.scaled_excess_ax
                                )
                            )
                            self.assertFalse(paired.ax.get_xlabel())
                            self.assertFalse(paired.ax.get_xticklabels())
                            self.assertTrue(paired.scaled_excess_ax.get_xlabel())
                            self.assertFalse(paired.scaled_excess_ax.get_title())
                            self.assertEqual(
                                paired.ax.get_title(), absolute.ax.get_title()
                            )
                            for axis, standalone in (
                                (paired.ax, absolute),
                                (paired.scaled_excess_ax, excess),
                            ):
                                self.assertEqual(axis.get_xscale(), "log")
                                self.assertEqual(axis.get_yscale(), "linear")
                                self.assertEqual(
                                    axis.get_ylabel(), standalone.ax.get_ylabel()
                                )
                                np.testing.assert_allclose(
                                    axis.get_xlim(), standalone.ax.get_xlim()
                                )
                                np.testing.assert_allclose(
                                    axis.get_ylim(), standalone.ax.get_ylim()
                                )
                                for line, expected in zip(
                                    axis.lines, standalone.ax.lines, strict=True
                                ):
                                    np.testing.assert_allclose(
                                        np.asarray(line.get_ydata(), dtype=float),
                                        np.asarray(expected.get_ydata(), dtype=float),
                                    )
                                    self.assertEqual(
                                        line.get_color(), expected.get_color()
                                    )
                                    self.assertEqual(
                                        line.get_linestyle(), expected.get_linestyle()
                                    )
                                    self.assertEqual(
                                        line.get_alpha(), expected.get_alpha()
                                    )
                                    self.assertEqual(
                                        line.get_linewidth(), expected.get_linewidth()
                                    )
                                    self.assertEqual(
                                        line.get_zorder(), expected.get_zorder()
                                    )
                                for band, expected in zip(
                                    axis.collections,
                                    standalone.ax.collections,
                                    strict=True,
                                ):
                                    self.assertLess(
                                        band.get_zorder(),
                                        min(line.get_zorder() for line in axis.lines),
                                    )
                                    for path, expected_path in zip(
                                        band.get_paths(),
                                        expected.get_paths(),
                                        strict=True,
                                    ):
                                        np.testing.assert_allclose(
                                            np.asarray(path.vertices, dtype=float),
                                            np.asarray(
                                                expected_path.vertices, dtype=float
                                            ),
                                        )
                                legend = axis.get_legend()
                                expected_legend = standalone.ax.get_legend()
                                assert expected_legend is not None
                                if axis is paired.scaled_excess_ax:
                                    self.assertIsNone(legend)
                                    continue
                                assert legend is not None
                                self.assertEqual(
                                    [text.get_text() for text in legend.get_texts()],
                                    [
                                        text.get_text()
                                        for text in expected_legend.get_texts()
                                    ],
                                )
                            baseline, *references = paired.ax.lines
                            self.assertTrue(
                                all(
                                    line.get_zorder() > baseline.get_zorder()
                                    for line in references
                                )
                            )
                            for axis, legend, offset in (
                                (paired.ax, paired._rendered_legend, 1),
                                (
                                    paired.scaled_excess_ax,
                                    paired._rendered_scaled_excess_legend,
                                    0,
                                ),
                            ):
                                for line, handle in zip(
                                    axis.lines[offset:],
                                    legend.handles[offset:],
                                    strict=True,
                                ):
                                    assert isinstance(handle, tuple)
                                    self.assertIs(handle[1], line)
                            np.testing.assert_array_equal(
                                data.populations, original_populations
                            )
                            np.testing.assert_array_equal(
                                data.divergence_standard_errors, original_errors
                            )

    def test_paired_limits_and_uncertainty_are_independent(self) -> None:
        ensemble = GOE(num_majoranas=6, seed=123, max_spectral_polynomial_degree=0)
        context = CDOEstimateSimulation(
            ensemble=ensemble, realizs=3, spectral_reference=reference_for(ensemble)
        ).manifest
        data = self.make_data(ensemble)
        data.divergence_standard_errors[:] = 0.01
        time_limits = (float(data.times[1]), float(data.times[-2]))
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(Figure, "savefig", new=save_figure_stub),
        ):
            for quantity in (
                "hilbert_schmidt_divergence",
                "kullback_leibler_divergence",
            ):
                for visible in (True, False):
                    plot = CDOEstimatePlot(
                        data=data,
                        context=context,
                        form_factors=data.prepared_form_factors,
                        quantity=cast(CDOQuantity, quantity),
                        xlim=time_limits,
                        ylim=(0.1, 0.9),
                        scaled_excess_ylim=(-0.1, 1.3),
                        show_uncertainty=visible,
                        overwrite=True,
                    )
                    self.assertEqual(plot.mode, "paired")
                    plot.plot(root)
                    np.testing.assert_array_equal(plot.ax.get_ylim(), (0.1, 0.9))
                    np.testing.assert_array_equal(
                        plot.scaled_excess_ax.get_ylim(), (-0.1, 1.3)
                    )
                    for axis in (plot.ax, plot.scaled_excess_ax):
                        np.testing.assert_array_equal(axis.get_xlim(), time_limits)
                        self.assertEqual(len(axis.collections), 2 if visible else 0)
                    for legend, offset in (
                        (plot._rendered_legend, 1),
                        (plot._rendered_scaled_excess_legend, 0),
                    ):
                        self.assertTrue(
                            all(
                                isinstance(handle, tuple) == visible
                                for handle in legend.handles[offset:]
                            )
                        )
                    self.assertIsInstance(plot._rendered_legend.handles[0], Line2D)
                    self.assertTrue(
                        all(isinstance(handle, Line2D) for handle in plot.legend.handles)
                    )
                    self.assertFalse(
                        any(
                            label.get_text().startswith("$+")
                            for label in plot.scaled_excess_ax.get_yticklabels()
                        )
                    )
        for limits in ((1,), (1, 1), (2, 1), (np.nan, 1), (0, np.inf)):
            with self.assertRaisesRegex(ValueError, "Scaled-excess y limits"):
                CDOEstimatePlot(
                    data=data,
                    context=context,
                    form_factors=data.prepared_form_factors,
                    scaled_excess_ylim=limits,
                )

    def test_paired_zero_nonfinite_and_missing_references(self) -> None:
        ensemble = GOE(num_majoranas=6, seed=123, max_spectral_polynomial_degree=0)
        context = CDOEstimateSimulation(
            ensemble=ensemble, realizs=3, spectral_reference=reference_for(ensemble)
        ).manifest
        data = self.make_data(ensemble)
        for quantity, default_upper in (
            ("hilbert_schmidt_divergence", 2.0),
            ("kullback_leibler_divergence", 0.5),
        ):
            for case in ("zero", "nonfinite", "missing", "expanded", "upper_nonfinite"):
                with self.subTest(quantity=quantity, case=case):
                    values = (
                        np.full(data.num_times, np.nan)
                        if case == "nonfinite"
                        else np.linspace(0.1, 3.4, data.num_times)
                        if case in ("expanded", "upper_nonfinite")
                        else np.zeros(data.num_times)
                    )
                    errors = np.full(data.num_times, 0.6 if case == "expanded" else 0.0)

                    def panel_loss(
                        data: CDOEstimateData,
                        quantity: str,
                        mode: LossMode,
                        column: int,
                        *,
                        excess_values: RealSeries = values,
                        excess_errors: RealSeries = errors,
                        missing_upper: bool = case == "upper_nonfinite",
                    ) -> tuple[RealSeries, RealSeries | None]:
                        if mode == "scaled_excess":
                            return excess_values, excess_errors
                        if missing_upper:
                            return np.full(data.num_times, np.nan), None
                        return plotted_loss(data, quantity, mode, column)

                    plot = CDOEstimatePlot(
                        data=data,
                        context=context,
                        form_factors=data.prepared_form_factors[:1]
                        if case == "missing"
                        else data.prepared_form_factors,
                        quantity=cast(CDOQuantity, quantity),
                    )
                    with (
                        tempfile.TemporaryDirectory() as root,
                        patch(
                            "rmtpy.simulations.cdo_estimate.cdo_estimate.cdo_estimate_plot.plotted_loss",
                            side_effect=panel_loss,
                        ),
                        patch.object(Figure, "savefig", new=save_figure_stub),
                    ):
                        plot.plot(root)
                    self.assertEqual(plot.scaled_excess_ax.get_ylim()[0], 0)
                    upper_tick = plot.scaled_excess_ax.get_yticks()[-1]
                    self.assertGreaterEqual(upper_tick, default_upper)
                    self.assertAlmostEqual(
                        plot.scaled_excess_ax.get_ylim()[1], 1.05 * upper_tick
                    )
                    if case in ("nonfinite", "missing"):
                        self.assertEqual(
                            [text.get_text() for text in plot.scaled_excess_ax.texts],
                            ["No finite estimates."],
                        )
                        self.assertFalse(plot.ax.texts)
                    elif case == "upper_nonfinite":
                        self.assertTrue(plot.ax.texts)
                        self.assertFalse(plot.scaled_excess_ax.texts)
                    elif case == "zero":
                        self.assertAlmostEqual(upper_tick, default_upper)
                    else:
                        self.assertGreaterEqual(upper_tick, np.max(values + errors))

    def test_scaled_excess_zero_floor_headroom_and_missing_references(self) -> None:
        ensemble = GOE(num_majoranas=6, seed=123, max_spectral_polynomial_degree=0)
        context = CDOEstimateSimulation(
            ensemble=ensemble, realizs=3, spectral_reference=reference_for(ensemble)
        ).manifest
        data = self.make_data(ensemble)
        for quantity, default_upper in (
            ("hilbert_schmidt_divergence", 2.0),
            ("kullback_leibler_divergence", 0.5),
        ):
            for case, values, errors in (
                ("zero", np.zeros(data.num_times), np.zeros(data.num_times)),
                ("nonfinite", np.full(data.num_times, np.nan), np.zeros(data.num_times)),
                (
                    "expanded",
                    np.linspace(0.1, 3.4, data.num_times),
                    np.full(data.num_times, 0.6),
                ),
            ):
                original_values, original_errors = values.copy(), errors.copy()
                for visible in (False, True):
                    plot = CDOEstimatePlot(
                        data=data,
                        context=context,
                        form_factors=data.prepared_form_factors,
                        quantity=cast(CDOQuantity, quantity),
                        mode="scaled_excess",
                        show_uncertainty=visible,
                    )
                    with (
                        tempfile.TemporaryDirectory() as root,
                        patch(
                            "rmtpy.simulations.cdo_estimate.cdo_estimate.cdo_estimate_plot.plotted_loss",
                            return_value=(values, errors),
                        ) as loss,
                        patch.object(Figure, "savefig", new=save_figure_stub),
                    ):
                        plot.plot(root)
                    self.assertEqual(
                        tuple(call.args[-1] for call in loss.call_args_list), (1, 2)
                    )
                    self.assertEqual(len(plot.ax.lines), 2)
                    legend = plot.ax.get_legend()
                    assert legend is not None
                    self.assertEqual(len(legend.get_texts()), 2)
                    self.assertFalse(
                        any(line.get_color() == "#000000" for line in plot.ax.lines)
                    )
                    self.assertFalse(
                        any(
                            "empirical" in label for label in plot._rendered_legend.labels
                        )
                    )
                    self.assertEqual(plot.ax.get_ylim()[0], 0)
                    self.assertEqual(plot.ax.get_yticks()[0], 0)
                    upper_tick = plot.ax.get_yticks()[-1]
                    self.assertGreaterEqual(upper_tick, default_upper)
                    self.assertAlmostEqual(plot.ax.get_ylim()[1], 1.05 * upper_tick)
                    self.assertFalse(
                        any(
                            label.get_text().startswith("$+")
                            for label in plot.ax.get_yticklabels()[1:]
                        )
                    )
                    if case == "nonfinite":
                        self.assertIn(
                            "No finite estimates.",
                            [text.get_text() for text in plot.ax.texts],
                        )
                    elif case == "zero":
                        self.assertAlmostEqual(upper_tick, default_upper)
                    else:
                        self.assertGreaterEqual(
                            upper_tick,
                            float(np.max(values + errors if visible else values)),
                        )
                        if visible:
                            band_vertices = np.asarray(
                                plot.ax.collections[0].get_paths()[0].vertices
                            )
                            self.assertLess(band_vertices[:, 1].min(), 0)
                    np.testing.assert_array_equal(values, original_values)
                    np.testing.assert_array_equal(errors, original_errors)
            plot = CDOEstimatePlot(
                data=data,
                context=context,
                form_factors=data.prepared_form_factors,
                quantity=cast(CDOQuantity, quantity),
                mode="scaled_excess",
                ylim=(-0.1, 0.3),
            )
            with (
                tempfile.TemporaryDirectory() as root,
                patch.object(Figure, "savefig", new=save_figure_stub),
            ):
                plot.plot(root)
            np.testing.assert_array_equal(plot.ax.get_ylim(), (-0.1, 0.3))

    def test_survival_plot_uses_own_data_errors_and_location(self) -> None:
        ensemble = GOE(num_majoranas=6, seed=123, max_spectral_polynomial_degree=0)
        context = CDOEstimateSimulation(
            ensemble=ensemble, realizs=3, spectral_reference=reference_for(ensemble)
        ).manifest
        for unfolding in ("raw", "weight", "variate"):
            data = self.make_data(ensemble, unfolding)
            survival = data
            for uncertainty in (True, False):
                plot = SurvivalProbabilityPlot(
                    data=survival, context=context, show_uncertainty=uncertainty
                )
                with patch.object(SurvivalProbabilityPlot, "finish_plot"):
                    plot.plot(Path("unused"))
                np.testing.assert_array_equal(
                    plot.ax.lines[0].get_ydata(), survival.survival_probability
                )
                self.assertEqual(len(plot.ax.collections), int(uncertainty))
                self.assertTrue(plot.file_name.startswith("mean_survival_probability"))
                self.assertEqual(plot.ax.get_yscale(), "log")
                dimension = data.dimension
                np.testing.assert_allclose(
                    np.log(plot.ax.get_ylim()) / np.log(dimension), [-2.2, 0.2]
                )
                np.testing.assert_array_equal(
                    plot.axes.yticks, [dimension**-2, dimension**-1, 1]
                )
                self.assertEqual(
                    plot.axes.ytick_labels, (r"$D^{-2}$", r"$D^{-1}$", "$1$")
                )
                np.testing.assert_allclose(
                    plot.ax.yaxis.get_transform().transform(
                        np.array([1.0, float(dimension), float(dimension**2)])
                    ),
                    [0, 1, 2],
                )
                plt.close(plot.fig)
            survival.survival_probability[0] = 0
            survival.survival_probability_standard_error[:] = np.nan
            plot = SurvivalProbabilityPlot(data=survival, context=context)
            with patch.object(SurvivalProbabilityPlot, "finish_plot"):
                plot.plot(Path("unused"))
            self.assertTrue(np.isnan(np.asarray(plot.ax.lines[0].get_ydata())[0]))
            self.assertEqual(len(plot.ax.collections), 0)
            plt.close(plot.fig)
            time_limits = (float(data.times[1]), float(data.times[-2]))
            y_limits = (dimension**-1.5, dimension**0.1)
            plot = SurvivalProbabilityPlot(
                data=survival, context=context, xlim=time_limits, ylim=y_limits
            )
            with patch.object(SurvivalProbabilityPlot, "finish_plot"):
                plot.plot(Path("unused"))
            np.testing.assert_array_equal(plot.ax.get_ylim(), y_limits)
            self.assertEqual(plot.xlim, time_limits)
            np.testing.assert_array_equal(plot.axes.yticks, [dimension**-1, 1])
            plt.close(plot.fig)

    def test_public_plotting_reads_snapshots_and_writes_six_figures_per_variant(
        self,
    ) -> None:
        ensemble = GOE(num_majoranas=6, seed=123, max_spectral_polynomial_degree=1)
        simulation = CDOEstimateSimulation(
            ensemble=ensemble,
            realizs=3,
            spectral_reference=reference_for(ensemble),
            initial_state_index=1,
            coherence_indices=((0, 1),),
        )
        simulation.execute()
        with tempfile.TemporaryDirectory() as root:
            directory = simulation.save(root)
            with (
                no_sampling(),
                patch(
                    "rmtpy.simulations.cdo_estimate.cdo_estimate_simulation.load_spectral_reference",
                    side_effect=AssertionError("source read"),
                ),
                patch.object(
                    Figure, "savefig", autospec=True, side_effect=save_figure_stub
                ),
            ):
                plot_cdo_estimate_simulation(directory=directory, show_uncertainty=False)
            paths = list(directory.rglob("*_plot.png"))
            self.assertEqual(len(paths), 6 * len(tuple(simulation)))
            self.assertFalse(any("scaled_excess" in path.name for path in paths))
            self.assertTrue(
                any("mean_state_trace_distance" in str(path) for path in paths)
            )
            for data in tuple(simulation):
                survival = data
                self.assertTrue(
                    (
                        directory
                        / survival.to_path.parent
                        / f"{survival.file_name.replace('cdo_estimate', 'mean_survival_probability', 1)}_plot.png"
                    ).is_file()
                )
                self.assertEqual(
                    len(list((directory / data.to_path.parent).glob("*_plot.png"))),
                    6,
                )

    def test_real_pngs_use_unified_data(self) -> None:
        ensemble = GOE(num_majoranas=6, seed=123, max_spectral_polynomial_degree=0)
        context = CDOEstimateSimulation(
            ensemble=ensemble, realizs=3, spectral_reference=reference_for(ensemble)
        ).manifest
        data = self.make_data(ensemble)
        with tempfile.TemporaryDirectory() as root:
            for plot in (
                SurvivalProbabilityPlot(data=data, context=context),
                PurityPlot(data=data, context=context),
                VonNeumannEntropyPlot(data=data, context=context),
                MeanStateTraceDistancePlot(data=data, context=context),
                CDOEstimatePlot(
                    data=data,
                    form_factors=data.prepared_form_factors,
                    context=context,
                ),
                CDOEstimatePlot(
                    data=data,
                    form_factors=data.prepared_form_factors,
                    context=context,
                    quantity="kullback_leibler_divergence",
                ),
            ):
                plot.plot(root)
                self.assertEqual(
                    (Path(root) / f"{plot.file_name}.png").read_bytes()[:8],
                    b"\x89PNG\r\n\x1a\n",
                )

    def test_vertical_profiles_and_shared_time_axes(self) -> None:
        for quantity, scaled, lower, upper, step in (
            ("hilbert_schmidt_divergence", False, 0, 1, 0.25),
            ("hilbert_schmidt_divergence", True, 0, 2, 1),
            ("kullback_leibler_divergence", False, 0, 1, 0.25),
            ("kullback_leibler_divergence", True, 0, 0.5, 0.25),
        ):
            fig, ax = plt.subplots()
            axes = CDOAxes()
            configure_linear_y_axis(
                ax,
                axes,
                dimension=8,
                quantity=cast(CDOQuantity, quantity),
                scaled_excess=scaled,
            )
            np.testing.assert_allclose(
                axes.yticks, np.arange(lower, upper + step / 2, step)
            )
            axes.configure(cast(ConfigurableAxes, cast(object, ax)))
            fig.canvas.draw()
            np.testing.assert_allclose(ax.get_ylim(), (lower, upper))
            plt.close(fig)
        ensemble = GOE(num_majoranas=6, seed=123, max_spectral_polynomial_degree=0)
        context = CDOEstimateSimulation(
            ensemble=ensemble, realizs=3, spectral_reference=reference_for(ensemble)
        ).manifest
        for unfolding in ("raw", "weight"):
            data = self.make_data(ensemble, unfolding)
            plot = SurvivalProbabilityPlot(data=data, context=context)
            plot.set_derived_attributes()
            ff = (
                FormFactorsData.create_raw(ensemble=ensemble, file_name="ff")
                if unfolding == "raw"
                else FormFactorsData.create_unfolded(
                    dimension=4, unfolding="weight", file_name="ff"
                )
            )
            cls = (
                SpectralFormFactorsPlot
                if unfolding == "raw"
                else UnfoldedSpectralFormFactorsPlot
            )
            reference_plot = cls(data=ff, context=context)
            reference_plot.set_derived_attributes()
            # The same symbolic coordinates and dimension powers are used.
            np.testing.assert_allclose(
                np.asarray(plot.axes.xticks) / plot.data.scale,
                np.asarray(reference_plot.axes.xticks) / ff.scale,
            )
            self.assertEqual(plot.axes.xtick_labels, reference_plot.axes.xtick_labels)
