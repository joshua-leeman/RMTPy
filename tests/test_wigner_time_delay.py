"""Independent physical, statistical, theory, and lifecycle checks for Wigner delay."""

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import attrs
import numpy as np
from matplotlib.figure import Figure
from scipy.integrate import quad

from rmtpy.compounds import CompoundEnsemble
from rmtpy.scattering import VWZ, EricsonCorrelation, GUECorrelation
from rmtpy.simulations import ResonanceStatisticsSimulation, compute_simulation_theory
from rmtpy.simulations.base_data import Data
from rmtpy.simulations.base_plot import Plot
from rmtpy.simulations.resonance_statistics.wigner_time_delay import (
    WignerTimeDelayData,
    WignerTimeDelayPlot,
    pointwise_wigner_time_delay,
)
from rmtpy.simulations.resonance_statistics.wigner_time_delay_correlations import (
    WignerTimeDelayCorrelationsData,
    WignerTimeDelayCorrelationsPlot,
)
from rmtpy.simulations.theory_lifecycle import theory_fields
from tests.support import (
    PlotTestCase,
    ResonanceSettings,
    assert_data_equal,
    assert_errorbar,
    assert_line,
    build_compound,
    build_resonance_simulation,
    inject_stream,
    no_sampling,
    resonance_reference_for,
)


def correlation_data(
    *, theory_epsilon_over_d: np.ndarray | None = None
) -> WignerTimeDelayCorrelationsData:
    return WignerTimeDelayCorrelationsData(
        file_name="wigner_time_delay_correlations",
        num_open_channels=3,
        center_energy=0.1,
        mean_level_spacing=0.2,
        epsilon_over_d=np.array([-0.4, 0.0, 0.4]),
        theory_epsilon_over_d=np.linspace(-0.4, 0.4, 5)
        if theory_epsilon_over_d is None
        else theory_epsilon_over_d,
        jackknife_blocks=4,
    )


def samples(count=13):
    rng = np.random.default_rng(432)
    a, b, c = rng.lognormal(size=(3, count))
    first, second = np.column_stack((a, c, b)), np.column_stack((b, c, a))
    return first, second, c


def direct_correlation(first, second, center):
    if len(center) < 2 or np.mean(center) <= 0:
        return np.full(first.shape[1], np.nan)
    return (
        np.sum((first - first.mean(axis=0)) * (second - second.mean(axis=0)), axis=0)
        / (len(center) - 1)
        / np.mean(center) ** 2
    )


class PoleDelayTests(unittest.TestCase):
    def test_matches_direct_wigner_smith_for_arbitrary_overlap(self):
        rng = np.random.default_rng(732)
        energies = np.array([-0.25, 0.0, 0.31])
        for complex_case in (False, True):
            a = rng.normal(size=(8, 8))
            if complex_case:
                a = a + 1j * rng.normal(size=(8, 8))
            h = (a + a.conj().T) / 2
            baseline = rng.normal(size=(8, 3))
            for scale in (0.1, 1.0, 4.0):
                v = scale * baseline
                effective = h - 0.5j * (v @ v.conj().T)
                poles = np.linalg.eigvals(effective)
                expected = []
                for energy in energies:
                    psi = np.linalg.solve(energy * np.eye(8) - effective, v)
                    expected.append(np.trace(psi.conj().T @ psi).real / 3)
                actual = pointwise_wigner_time_delay(
                    energies, poles.real, -2 * poles.imag, num_open_channels=3
                )
                np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-13)

    def test_extreme_widths_zero_widths_chunks_and_integral(self):
        energies = np.array([0.0, 1.0, 2.0])
        with patch(
            "rmtpy.simulations.resonance_statistics.wigner_time_delay.wigner_time_delay_data.DELAY_CHUNK_ELEMENTS",
            2,
        ):
            result = pointwise_wigner_time_delay(
                energies,
                np.array([0.0, 3.0]),
                np.array([1e-200, 0.0]),
                num_open_channels=2,
            )
        np.testing.assert_allclose(result, [2e200, 5e-201, 1.25e-201], rtol=1e-14, atol=0)
        for widths in (np.array([-0.1]), np.array([1e-320])):
            with self.assertRaises(ValueError):
                pointwise_wigner_time_delay(
                    energies, np.array([0.0]), widths, num_open_channels=1
                )
        centers, widths = np.array([-0.2, 0.5]), np.array([0.1, 2.0])

        def delay(e):
            return pointwise_wigner_time_delay(
                np.array([e]), centers, widths, num_open_channels=2
            )[0]

        self.assertAlmostEqual(quad(delay, -np.inf, np.inf)[0], 2 * np.pi)
        self.assertLess(quad(delay, -1, 1)[0], 2 * np.pi)
        for e, c, w, m in (
            ([np.nan], [0.0], [1.0], 1),
            ([0.0], [0.0, 1.0], [1.0], 1),
            ([0.0], [0.0], [1.0], 0),
        ):
            with self.assertRaises(ValueError):
                pointwise_wigner_time_delay(
                    np.array(e), np.array(c), np.array(w), num_open_channels=m
                )

    def test_pointwise_moments_reference_merge_and_archive(self):
        ensemble = build_compound().ensemble

        def build():
            return WignerTimeDelayData.create_raw(ensemble=ensemble, num_open_channels=2)

        data, merged = build(), build()
        expected = []
        for shift in (-0.2, 0.0, 0.1):
            centers, widths = np.array([-0.3, 0.6]) + shift, np.array([0.1, 0.7])
            part = build()
            part.add_resonance_contribution(centers, widths)
            merged.add_data_contribution(part)
            data.add_resonance_contribution(centers, widths)
            expected.append(
                pointwise_wigner_time_delay(
                    data.energies, centers, widths, num_open_channels=2
                )
            )
        data.compute_statistics()
        merged.compute_statistics()
        np.testing.assert_allclose(data.mean_delay, np.mean(expected, axis=0))
        np.testing.assert_allclose(
            data.standard_error, np.std(expected, axis=0, ddof=1) / np.sqrt(3)
        )
        np.testing.assert_allclose(merged.mean_delay, data.mean_delay)
        np.testing.assert_allclose(merged.standard_error, data.standard_error)
        self.assertEqual(len(data.energies), 27)
        np.testing.assert_allclose(
            data.reference_mean_delay,
            2
            * np.pi
            * ensemble.dimension
            * ensemble.spectral_density.weight_pdf(data.reference_energies)
            / 2,
        )
        with tempfile.TemporaryDirectory() as root:
            data.save(directory=root)
            assert_data_equal(self, data, Data.load(Path(root) / data.to_path))


class DelayCorrelationStatisticsTests(unittest.TestCase):
    def test_direct_covariance_zero_separation_jackknife_and_merge(self):
        first, second, center = samples()
        data = correlation_data()
        for a, b, c in zip(first, second, center, strict=True):
            data.accumulate_delays(a, b, c)
        data.compute_statistics()
        expected = direct_correlation(first, second, center)
        np.testing.assert_allclose(data.connected_correlation, expected)
        self.assertAlmostEqual(
            data.connected_correlation[1], np.var(center, ddof=1) / np.mean(center) ** 2
        )
        self.assertEqual(data.connected_correlation[0], data.connected_correlation[-1])
        sizes = np.bincount(np.arange(len(center)) % data.jackknife_blocks)
        replicates = []
        for group in range(data.jackknife_blocks):
            mask = np.arange(len(center)) % data.jackknife_blocks != group
            replicates.append(direct_correlation(first[mask], second[mask], center[mask]))
        weights = sizes[:, None] / len(center)
        pseudo = (expected - (1 - weights) * replicates) / weights
        average = np.sum(weights * pseudo, axis=0)
        error = np.sqrt(
            np.sum(weights * (pseudo - average) ** 2, axis=0)
            / (data.jackknife_blocks - 1)
        )
        np.testing.assert_allclose(data.standard_error, error)
        merged = correlation_data()
        for lo, hi in ((0, 4), (4, 9), (9, len(center))):
            part = correlation_data()
            for a, b, c in zip(first[lo:hi], second[lo:hi], center[lo:hi], strict=True):
                part.accumulate_delays(a, b, c)
            merged.add_data_contribution(part)
        merged.compute_statistics()
        np.testing.assert_allclose(merged.group_mean, data.group_mean)
        np.testing.assert_allclose(merged.group_products, data.group_products, atol=2e-15)
        np.testing.assert_allclose(
            merged.connected_correlation, data.connected_correlation
        )
        np.testing.assert_allclose(merged.standard_error, data.standard_error)
        with tempfile.TemporaryDirectory() as root:
            data.save(directory=root)
            assert_data_equal(self, data, Data.load(Path(root) / data.to_path))

    def test_undefined_normalization_and_single_realization(self):
        data = correlation_data()
        for _ in range(4):
            data.accumulate_delays(np.zeros(3), np.zeros(3), 0)
        data.compute_statistics()
        self.assertTrue(np.isnan(data.connected_correlation).all())
        self.assertTrue(np.isnan(data.standard_error).all())
        single = correlation_data()
        single.accumulate_delays(np.ones(3), np.ones(3), 1.0)
        single.compute_statistics()
        self.assertTrue(np.isnan(single.connected_correlation).all())
        with self.assertRaisesRegex(ValueError, "cover"):
            correlation_data(theory_epsilon_over_d=np.array([-0.1, 0.1]))


class DelayTheoryTests(unittest.TestCase):
    def test_ideal_variances_and_gue_factor_of_two(self):
        for cls, beta in ((VWZ, 1), (GUECorrelation, 2)):
            result = cls(transmissions=np.ones(4)).wigner_delay_correlations(
                [0.0, -0.3, 0.3]
            )
            self.assertAlmostEqual(
                result.value[0, 0].real, 4 / ((4 + 1) * (beta * 4 - 2)), delta=2e-6
            )
            self.assertEqual(result.value[0, 1], result.value[0, 2])
            self.assertTrue(np.isreal(result.value).all())
        self.assertAlmostEqual(
            GUECorrelation(transmissions=np.ones(3))
            .wigner_delay_correlations([0.0])
            .value[0, 0]
            .real,
            0.25,
            places=10,
        )

    def test_unequal_gue_variance_and_quadrature_convergence(self):
        transmissions = np.array([0.2, 0.5, 0.8])
        first = quad(lambda u: np.prod(1 / (1 + transmissions * u)), 0, np.inf)[0]
        second = quad(lambda v: np.prod(1 - transmissions * v), 0, 1)[0]
        result = GUECorrelation(transmissions=transmissions).wigner_delay_correlations(
            [0.0]
        )
        self.assertAlmostEqual(result.value[0, 0].real, 2 * first * second, places=8)
        coarse = (
            VWZ(transmissions=transmissions, inner_order=32)
            .wigner_delay_correlations([0.0, 0.4])
            .value
        )
        fine = (
            VWZ(transmissions=transmissions, inner_order=64)
            .wigner_delay_correlations([0.0, 0.4])
            .value
        )
        np.testing.assert_allclose(coarse, fine, atol=3e-6, rtol=2e-5)

    def test_divergent_and_closed_references(self):
        for cls, transmissions in (
            (VWZ, [1.0]),
            (VWZ, [1.0, 1.0]),
            (GUECorrelation, [1.0]),
        ):
            result = cls(transmissions=transmissions).wigner_delay_correlations(
                [0.0, 0.3]
            )
            self.assertTrue(np.isnan(result.value[0, 0]))
            self.assertIn("diverges", result.messages[0][0][0])
            self.assertTrue(np.isfinite(result.value[0, 1]))
        result = GUECorrelation(transmissions=[0.0, 0.0]).wigner_delay_correlations(
            [0.0, 0.3]
        )
        self.assertTrue(np.isnan(result.value).all())

    def test_full_ericson_integral_and_many_weak_channel_limit(self):
        grid = np.array([-0.4, 0.0, 0.4])
        rate = 0.8
        z = rate + 2j * np.pi * grid
        result = EricsonCorrelation(
            transmissions=[rate], dyson_index=2
        ).wigner_delay_correlations(grid)
        np.testing.assert_allclose(
            result.value[0].real, 2 * np.real(-np.expm1(-z) / z**2), rtol=1e-13
        )
        for cls, beta in ((VWZ, 1), (GUECorrelation, 2)):
            transmissions = np.full(128, rate / 128)
            exact = cls(
                transmissions=transmissions, inner_order=32
            ).wigner_delay_correlations(grid)
            approximate = EricsonCorrelation(
                transmissions=transmissions, dyson_index=beta
            ).wigner_delay_correlations(grid)
            np.testing.assert_allclose(
                exact.value, approximate.value, rtol=0.03, atol=0.005
            )


class DelayIntegrationTests(unittest.TestCase):
    def test_aggregation_reuses_optional_theory_and_required_normalization(self):
        poles = [
            np.array([-0.2 + 0.03 * i - 0.08j, 0.3 + 0.02 * i - 0.2j]) for i in range(5)
        ]
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            reference = None
            for rank, (start, stop) in enumerate(((0, 2), (2, 5))):
                sim = build_resonance_simulation(
                    compound=build_compound(seed=rank + 1),
                    realizs=stop - start,
                    compute_theory=(rank == 0),
                )
                if reference is None:
                    reference = resonance_reference_for(sim.compound)
                sim.use_weisskopf_reference(reference)
                with inject_stream(
                    CompoundEnsemble,
                    "resonances_stream",
                    return_value=iter(poles[start:stop]),
                ):
                    sim.execute()
                sim.save(root / f"job_{rank}_outputs")
            with (
                no_sampling(),
                patch.object(
                    ResonanceStatisticsSimulation,
                    "_compute_theory",
                    side_effect=AssertionError("Repeated theory"),
                ),
            ):
                merged = ResonanceStatisticsSimulation.aggregate(
                    root, compute_theory=False
                )
            self.assertEqual(merged.realizs, 5)
            assert reference is not None
            self.assertTrue(merged.raw_transmission_theory.theory_computed)
            self.assertTrue(
                merged.raw_buffers.wigner_time_delay_correlations.theory_computed
            )
            direct = build_resonance_simulation(compound=build_compound(), realizs=5)
            direct.use_weisskopf_reference(reference)
            with inject_stream(
                CompoundEnsemble, "resonances_stream", return_value=iter(poles)
            ):
                direct.execute()
            for name in (
                "mean_first",
                "mean_second",
                "mean_delay_at_center",
                "connected_correlation",
                "standard_error",
            ):
                np.testing.assert_allclose(
                    getattr(merged.raw_buffers.wigner_time_delay_correlations, name),
                    getattr(direct.raw_buffers.wigner_time_delay_correlations, name),
                    atol=1e-14,
                )
            with tempfile.TemporaryDirectory() as destination:
                restored = ResonanceStatisticsSimulation.load(merged.save(destination))
                self.assertEqual(restored.manifest.execution["theory_status"], "complete")

    def test_failed_deferred_theory_leaves_saved_measurements_unchanged(self):
        sim = build_resonance_simulation(compound=build_compound(), realizs=3)
        sim.use_weisskopf_reference(resonance_reference_for(sim.compound))
        sim.execute()
        with tempfile.TemporaryDirectory() as root:
            directory = sim.save(root)
            before = {p: p.read_bytes() for p in directory.rglob("*") if p.is_file()}

            def fail(run):
                run.raw_buffers.wigner_time_delay_correlations.theory_correlation[:] = 42
                raise RuntimeError("Failed quadrature")

            with (
                patch.object(
                    ResonanceStatisticsSimulation,
                    "_compute_theory",
                    autospec=True,
                    side_effect=fail,
                ),
                self.assertRaisesRegex(RuntimeError, "Failed quadrature"),
            ):
                compute_simulation_theory(directory / "manifest.json", replot=False)
            for path, contents in before.items():
                self.assertEqual(path.read_bytes(), contents)
            self.assertEqual(
                ResonanceStatisticsSimulation.load(directory).manifest.execution[
                    "theory_status"
                ],
                "pending",
            )

    def test_poles_are_shared_and_unfolded_delay_is_removed(self):
        sim = build_resonance_simulation(compound=build_compound(max_degree=1), realizs=1)
        sim.use_weisskopf_reference(resonance_reference_for(sim.compound))
        poles = np.array([-0.15 - 0.4j, 0.3 - 0.07j])
        with inject_stream(
            CompoundEnsemble, "resonances_stream", return_value=iter((poles,))
        ) as stream:
            sim.execute()
        stream.assert_called_once()
        self.assertEqual(tuple(stream.call_args.kwargs["indices"]), (1,))
        self.assertFalse(hasattr(sim.wgt_unfolded_buffers, "resonance_spectrum"))
        self.assertTrue(
            all(
                not hasattr(buffers, "wigner_time_delay")
                for buffers in sim.var_unfolded_buffers
            )
        )
        data = sim.raw_buffers.wigner_time_delay
        np.testing.assert_allclose(
            data.mean_delay,
            pointwise_wigner_time_delay(
                data.energies,
                np.real(poles),
                -2 * np.imag(poles),
                num_open_channels=sim.compound.num_open_channels,
            ),
        )
        self.assertTrue(np.isnan(data.standard_error).all())
        self.assertEqual(sim.manifest.execution["theory_status"], "pending")
        self.assertTrue(sim.raw_transmission_theory.theory_computed)

    def test_deferred_inline_forced_and_archive_compatibility(self):
        inline = build_resonance_simulation(
            compound=build_compound(), realizs=4, compute_theory=True
        )
        deferred = attrs.evolve(
            inline, compound=deepcopy(inline.compound), compute_theory=False
        )
        for sim in (inline, deferred):
            sim.use_weisskopf_reference(resonance_reference_for(sim.compound))
            sim.execute()
        self.assertEqual(inline.manifest.rng, deferred.manifest.rng)
        with tempfile.TemporaryDirectory() as root:
            directory = deferred.save(root)
            normalizer = (
                directory / deferred.raw_transmission_theory.to_path
            ).read_bytes()
            data = deferred.raw_buffers.wigner_time_delay_correlations
            measured = {
                f.name: deepcopy(getattr(data, f.name))
                for f in attrs.fields(type(data))
                if f.name not in set(theory_fields(data)) | {"theory_computed"}
            }
            with no_sampling():
                completed = compute_simulation_theory(
                    directory / "manifest.json", replot=False
                )
                forced = compute_simulation_theory(
                    directory / "manifest.json", force=True, replot=False
                )
            for sim in (completed, forced):
                assert isinstance(sim, ResonanceStatisticsSimulation)
                for expected, actual in zip(inline, sim, strict=True):
                    assert_data_equal(self, expected, actual)
                for name, value in measured.items():
                    np.testing.assert_equal(
                        getattr(sim.raw_buffers.wigner_time_delay_correlations, name),
                        value,
                    )
            self.assertEqual(
                normalizer,
                (directory / deferred.raw_transmission_theory.to_path).read_bytes(),
            )
            restored = ResonanceStatisticsSimulation.load(directory)
            self.assertEqual(restored.manifest.execution["theory_status"], "complete")
            manifest = directory / "manifest.json"
            saved = json.loads(manifest.read_text())
            saved["configuration"]["parameters"].pop("epsilon_over_d")
            manifest.write_text(json.dumps(saved))
            with self.assertRaisesRegex(ValueError, "rerun"):
                ResonanceStatisticsSimulation.load(directory)

    def test_center_grids_validation_and_defaults(self):
        compound = CompoundEnsemble(
            ensemble=attrs.evolve(build_compound().ensemble, num_majoranas=10),
            num_open_channels=2,
            couplings=np.array([0.75, 1.25]),
        )
        sim = ResonanceStatisticsSimulation(compound=compound, realizs=1)
        np.testing.assert_array_equal(sim.epsilon_over_d, np.linspace(-10, 10, 41))
        assert sim.theory_epsilon_over_d is not None
        self.assertEqual(len(sim.theory_epsilon_over_d), 401)
        self.assertEqual(sim.center_energy, sum(compound.ensemble.spectral_support) / 2)
        invalid_settings: tuple[ResonanceSettings, ...] = (
            ResonanceSettings(center_energy=100.0),
            ResonanceSettings(epsilon_over_d=np.array([-0.1, 0.0, 1000.0])),
            ResonanceSettings(theory_epsilon_over_d=np.array([-0.1, 0.1])),
        )
        for options in invalid_settings:
            with self.assertRaises(ValueError):
                build_resonance_simulation(
                    compound=build_compound(), realizs=1, **options
                )


class DelayPlotTests(PlotTestCase):
    def test_zero_baseline_preserves_errors_signed_values_and_custom_limits(self):
        sim = build_resonance_simulation(compound=build_compound(), realizs=3)
        data = sim.raw_buffers.wigner_time_delay
        for negative in ("none", "measurement", "theory", "outside"):
            for show in (False, True):
                with self.subTest(negative=negative, uncertainty=show):
                    data.mean_delay.fill(10)
                    data.standard_error.fill(20)
                    data.reference_mean_delay.fill(50)
                    if negative in ("measurement", "outside"):
                        data.mean_delay[0] = -5
                    if negative in ("theory", "outside"):
                        data.reference_mean_delay[0] = -5
                    values, errors = data.mean_delay.copy(), data.standard_error.copy()
                    plot = WignerTimeDelayPlot(
                        data=data,
                        context=sim.manifest,
                        show_uncertainty=show,
                        xlim=(-0.1, 0.1) if negative == "outside" else (),
                    )
                    with (
                        tempfile.TemporaryDirectory() as root,
                        patch.object(
                            Figure,
                            "savefig",
                            new=lambda _fig, path, **_kw: Path(path).write_bytes(b"plot"),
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
                    self.assertGreaterEqual(limits[1], 50)
                    np.testing.assert_array_equal(data.mean_delay, values)
                    np.testing.assert_array_equal(data.standard_error, errors)
        for limits in ((-2.0, 60.0), (1.0, 60.0)):
            plot = WignerTimeDelayPlot(data=data, context=sim.manifest, ylim=limits)
            with (
                tempfile.TemporaryDirectory() as root,
                patch.object(
                    Figure,
                    "savefig",
                    new=lambda _fig, path, **_kw: Path(path).write_bytes(b"plot"),
                ),
            ):
                plot.plot(root)
            np.testing.assert_array_equal(plot.ax.get_ylim(), limits)

    def test_physical_units_reference_layering_and_uncertainty(self):
        sim = build_resonance_simulation(compound=build_compound(), realizs=3)
        data = sim.raw_buffers.wigner_time_delay
        for shift in (-0.1, 0.0, 0.1):
            data.add_resonance_contribution(
                np.array([-0.2, 0.4]) + shift, np.array([0.1, 0.7])
            )
        data.compute_statistics()
        for show in (True, False):
            plot = WignerTimeDelayPlot(
                data=data, context=sim.manifest, show_uncertainty=show
            )
            with patch.object(Plot, "finish_plot"):
                plot.plot("unused")
            measured = assert_errorbar(plot.ax.containers[0])
            self.assertEqual(
                len(np.asarray(assert_line(measured.lines[0]).get_xdata())), 27
            )
            self.assertEqual(assert_line(measured.lines[0]).get_linestyle(), "None")
            self.assertEqual(measured.has_yerr, show)
            np.testing.assert_array_equal(
                np.asarray(assert_line(measured.lines[0]).get_ydata()), data.mean_delay
            )
            reference = plot.ax.lines[0]
            self.assertLess(
                reference.get_zorder(), assert_line(measured.lines[0]).get_zorder()
            )
            np.testing.assert_array_equal(
                np.asarray(reference.get_ydata()), data.reference_mean_delay
            )
            self.assertGreaterEqual(plot.ylim[-1], np.max(data.reference_mean_delay))
            self.assertIn("Wigner", plot.axes.title)
        custom = WignerTimeDelayPlot(
            data=data, context=sim.manifest, xlim=(-0.3, 0.3), ylim=(0.0, 2.0)
        )
        custom.set_derived_attributes()
        np.testing.assert_allclose(
            custom.xlim, np.array([-0.3, 0.3]) * sim.compound.ensemble.spectral_radius
        )
        np.testing.assert_array_equal(custom.ylim, (0.0, 2.0))

    def test_two_correlations_preserve_negative_values(self):
        sim = build_resonance_simulation(compound=build_compound(), realizs=3)
        data = sim.raw_buffers.wigner_time_delay_correlations
        data.connected_correlation[:] = [-0.3, 0.6, -0.3]
        data.standard_error[:] = 0.02
        data.theory_correlation[:] = [-0.2, 0.5, -0.2]
        data.ericson_correlation[:] = [-0.1, 0.4, -0.1]
        object.__setattr__(data, "theory_computed", True)
        paths = []
        for comparison in ("universal", "ericson"):
            plot = WignerTimeDelayCorrelationsPlot(
                data=data, context=sim.manifest, comparison=comparison
            )
            with patch.object(Plot, "finish_plot"):
                plot.plot("unused")
            self.assertLess(plot.ylim[0], 0)
            self.assertEqual(
                len(
                    np.asarray(
                        assert_errorbar(plot.ax.containers[0]).lines[0].get_xdata()
                    )
                ),
                3,
            )
            self.assertEqual(len(plot.legend.handles), 3)
            self.assertEqual(plot.axes.xlabel, r"$\varepsilon/d$")
            paths.append(plot.file_name)
        self.assertNotEqual(*paths)
