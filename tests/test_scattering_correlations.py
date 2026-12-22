import ast
import json
import tempfile
import unittest
from pathlib import Path
from typing import cast
from unittest.mock import patch

import attrs
import numpy as np

from rmtpy.compounds import CompoundEnsemble
from rmtpy.compounds._scattering import ReactionMatrixWorkspace
from rmtpy.ensembles import GOE
from rmtpy.grids import refine_energy_grid_near_zero
from rmtpy.scattering import VWZ, ComplexSeries, GUECorrelation, RealSeries
from rmtpy.simulations import ScatteringCorrelationsSimulation
from rmtpy.simulations.scattering_correlations import (
    ScatteringCorrelationsData,
)
from tests.scattering_support import (
    add_pair_sample,
    build_scattering_simulation,
    mock_references,
)
from tests.support import assert_data_equal, no_references, no_sampling

type ComplexRealizations = np.ndarray[tuple[int, int], np.dtype[np.complexfloating]]
type ScatteringRealizations = np.ndarray[
    tuple[int, int, int, int], np.dtype[np.complexfloating]
]


def accumulate_pairs(
    first: ComplexRealizations, second: ComplexRealizations
) -> ScatteringCorrelationsData:
    data = ScatteringCorrelationsData(
        num_open_channels=2,
        epsilon_over_gamma_w=np.array([0.0, 0.5, 1.0]),
        theory_epsilon_over_gamma_w=np.linspace(0, 1, 5),
        correlation_indices=((0, 0, 1, 1),),
        center_energy=0,
        mean_level_spacing=0.1,
    )
    if len(first) != len(second):
        raise ValueError("Sample counts differ.")
    for index in range(len(first)):
        add_pair_sample(data, first[index, :], second[index, :])
    data.compute_statistics()
    return data


def _notebook_scattering_grids(name: str) -> tuple[RealSeries, RealSeries]:
    notebook = json.loads(
        (Path(__file__).parents[1] / "notebooks" / f"{name}.ipynb").read_text()
    )
    source = next(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if "EPSILON_OVER_GAMMA_W = " in "".join(cell["source"])
    )
    assignments: list[ast.stmt] = [
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name)
            and target.id in ("EPSILON_OVER_GAMMA_W", "THEORY_EPSILON_OVER_GAMMA_W")
            for target in node.targets
        )
    ]
    namespace: dict[str, object] = {
        "np": np,
        "refine_energy_grid_near_zero": refine_energy_grid_near_zero,
    }
    exec(
        compile(ast.Module(assignments, type_ignores=[]), "notebook grids", "exec"),
        namespace,
    )
    return (
        cast(RealSeries, namespace["EPSILON_OVER_GAMMA_W"]),
        cast(RealSeries, namespace["THEORY_EPSILON_OVER_GAMMA_W"]),
    )


class NotebookGridTests(unittest.TestCase):
    def test_all_scattering_notebooks_sample_the_full_interval(self):
        for name in (
            "scattering_correlations",
            "all_simulations",
        ):
            mc, theory = _notebook_scattering_grids(name)
            np.testing.assert_array_equal(mc, np.linspace(0, 5.5, 42))
            base = np.linspace(0.0, 5.5, 101)
            expected = refine_energy_grid_near_zero(
                base, half_width=base[10], scale=base[10] / 100, num_points=103
            )
            np.testing.assert_array_equal(theory, expected)
            self.assertEqual(len(theory), 151)
            self.assertTrue(np.all(np.isin(base, theory)))


class CorrelationStatisticsTests(unittest.TestCase):
    def test_covariance_and_errors_match_independent_jackknife(self) -> None:
        rng = np.random.default_rng(25)
        first: ComplexRealizations = (
            rng.normal(size=(17, 3)) + 1j * rng.normal(size=(17, 3)) + 2 + 3j
        )
        second: ComplexRealizations = (
            0.3 * first + rng.normal(size=(17, 3)) + 1j * rng.normal(size=(17, 3))
        )
        data = accumulate_pairs(first, second)
        centered_first = first - first.mean(axis=0)
        centered_second = second - second.mean(axis=0)
        expected = np.sum(centered_first * centered_second.conj(), axis=0) / 16
        np.testing.assert_allclose(data.connected_correlation[0, :], expected, atol=1e-14)
        leave_one_out: list[ComplexSeries] = []
        for index in range(17):
            left, right = (
                np.delete(first, index, axis=0),
                np.delete(second, index, axis=0),
            )
            centered_left = left - left.mean(axis=0)
            centered_right = right - right.mean(axis=0)
            leave_one_out.append(
                np.sum(centered_left * centered_right.conj(), axis=0) / 15
            )
        estimates: ComplexRealizations = np.array(leave_one_out)
        for part, errors in (
            (estimates.real, data.real_standard_error),
            (estimates.imag, data.imag_standard_error),
        ):
            centered = part - part.mean(axis=0)
            squared_changes = np.sum(centered**2, axis=0)
            jackknife = np.sqrt(16 / 17 * squared_changes)
            np.testing.assert_allclose(errors[0, :], jackknife, rtol=2e-12, atol=1e-14)

        merged = accumulate_pairs(first[:5], second[:5])
        merged.add_data_contribution(accumulate_pairs(first[5:], second[5:]))
        merged.compute_statistics()
        np.testing.assert_allclose(
            merged.connected_correlation, data.connected_correlation, atol=1e-14
        )
        np.testing.assert_allclose(
            merged.real_standard_error, data.real_standard_error, rtol=2e-12
        )
        np.testing.assert_allclose(
            merged.imag_standard_error, data.imag_standard_error, rtol=2e-12
        )

    def test_insufficient_samples_zero_variance_and_reset(self) -> None:
        for count in (0, 1, 2, 5):
            data = accumulate_pairs(
                np.full((count, 3), 1 + 2j), np.full((count, 3), 2 - 1j)
            )
            np.testing.assert_array_equal(data.connected_correlation, 0)
            if count < 3:
                self.assertTrue(np.all(np.isnan(data.real_standard_error)))
                self.assertTrue(np.all(np.isnan(data.imag_standard_error)))
            else:
                np.testing.assert_array_equal(data.real_standard_error, 0)
                np.testing.assert_array_equal(data.imag_standard_error, 0)
            with patch.object(
                type(data),
                "reset_statistics",
                autospec=True,
                side_effect=type(data).reset_statistics,
            ) as reset:
                for _ in range(2):
                    add_pair_sample(data, np.ones(3, complex), np.ones(3, complex))
            reset.assert_called_once()
            self.assertFalse(data.statistics_computed)
            self.assertTrue(np.all(np.isnan(data.theory_correlation)))

    def test_weak_signal_uses_centered_accumulators(self) -> None:
        fluctuations = np.arange(18).reshape(6, 3) * 1e-8
        first: ComplexRealizations = 1 + fluctuations + 1j * fluctuations
        data = accumulate_pairs(first, first)
        expected = np.var(first.real, axis=0, ddof=1) + np.var(first.imag, axis=0, ddof=1)
        np.testing.assert_allclose(
            data.connected_correlation[0, :].real, expected, rtol=2e-9
        )
        np.testing.assert_allclose(data.connected_correlation.imag, 0, atol=1e-28)


class ScatteringSimulationTests(unittest.TestCase):
    def test_shorter_interval_keeps_the_default_independent_theory_grid(self):
        for endpoint in (0.1, 1.0, 5.5):
            simulation = attrs.evolve(
                build_scattering_simulation(),
                epsilon_over_gamma_w=np.linspace(0.0, endpoint, 42),
                theory_epsilon_over_gamma_w=None,
            )
            grid = simulation.theory_epsilon_over_gamma_w
            base = np.linspace(0.0, endpoint, 101)
            self.assertEqual(len(grid), 151)
            self.assertTrue(np.all(np.isin(base, grid)))
            extra = grid[~np.isin(grid, base)]
            self.assertEqual(len(extra), 50)
            self.assertTrue(np.all((extra > 0) & (extra < base[10])))
            self.assertTrue(np.all(np.diff(grid) > 0))
            self.assertEqual((grid[0], grid[-1]), (0.0, endpoint))
            for data in simulation:
                np.testing.assert_array_equal(data.theory_epsilon_over_gamma_w, grid)
        for name in (
            "scattering_correlations",
            "all_simulations",
        ):
            _, notebook_grid = _notebook_scattering_grids(name)
            np.testing.assert_array_equal(notebook_grid, grid)

    def test_per_coupling_probes_use_theoretical_width_before_sampling(self):
        simulation = attrs.evolve(
            build_scattering_simulation(realizs=4),
            coupling_multipliers=(0.3, 1.0),
            compute_theory=False,
        )
        with patch.object(
            ReactionMatrixWorkspace,
            "evaluate",
            autospec=True,
            side_effect=ReactionMatrixWorkspace.evaluate,
        ) as evaluate:
            simulation.execute()
        self.assertEqual(evaluate.call_count, 4)
        widths = []
        for data, route in zip(simulation, simulation.energy_routes, strict=True):
            width = (
                data.mean_level_spacing
                * np.sum(data.theory_transmission_coefficients)
                / (2 * np.pi)
            )
            widths.append(width)
            local = simulation.energies[route]
            np.testing.assert_allclose(
                local[data.second_indices] - local[data.first_indices],
                data.epsilon_over_gamma_w * width,
            )
            np.testing.assert_array_equal(
                data.physical_separations, data.epsilon_over_gamma_w * width
            )
            self.assertTrue(data.transmission_theory_computed)
            self.assertFalse(data.theory_computed)
        self.assertNotEqual(*widths)
        np.testing.assert_array_equal(
            simulation.energies,
            np.unique(
                np.concatenate([simulation.energies[r] for r in simulation.energy_routes])
            ),
        )

    def test_ideal_and_closed_transmission_predictions_set_or_reject_the_scale(self):
        from rmtpy.simulations.scattering_theory import ScatteringTheoryInputs
        from rmtpy.simulations.transmission_coefficients.transmission_prediction import (
            TransmissionPrediction,
        )

        for transmission in (1.0, 0.0):
            simulation = build_scattering_simulation()
            count = simulation.compound.num_open_channels
            inputs = ScatteringTheoryInputs(
                prediction=TransmissionPrediction(
                    mean_scattering_amplitudes=np.full(
                        (count, 1), np.sqrt(1 - transmission), dtype=complex
                    ),
                    transmission_coefficients=np.full((count, 1), transmission),
                    diagnostics=np.zeros((1, 8)),
                    backend="diagonal",
                ),
                energy=0.0,
            )
            with patch(
                "rmtpy.simulations.scattering_correlations.scattering_correlations_simulation.predict_scattering_inputs",
                return_value=inputs,
            ):
                if transmission:
                    simulation._prepare_sampling()
                    data = next(iter(simulation))
                    self.assertEqual(data.theory_weisskopf_estimate, count / (2 * np.pi))
                    np.testing.assert_array_equal(
                        data.physical_separations,
                        data.epsilon_over_gamma_w * data.weisskopf_width,
                    )
                else:
                    with self.assertRaisesRegex(ValueError, "positive and finite"):
                        simulation._prepare_sampling()

    def test_absorption_does_not_change_escape_scale(self):
        base = attrs.evolve(build_scattering_simulation(realizs=3), compute_theory=False)
        absorbing = attrs.evolve(base, absorption=0.8)
        base.execute()
        absorbing.execute()
        np.testing.assert_array_equal(absorbing.energies.real, base.energies)
        np.testing.assert_allclose(
            absorbing.energies.imag, 0.8 * base.mean_level_spacing / (4 * np.pi)
        )
        for left, right in zip(base, absorbing, strict=True):
            self.assertEqual(
                left.theory_weisskopf_estimate, right.theory_weisskopf_estimate
            )

    def test_invalid_grids_and_unrepresentable_or_unsupported_probes(self):
        for grid in (
            [-1, 0, 1],
            [0.1, 1],
            [0, 0, 1],
            [0, np.nextafter(5.5, np.inf)],
            [0, np.nan],
            [0, np.inf],
        ):
            for field in ("epsilon_over_gamma_w", "theory_epsilon_over_gamma_w"):
                with self.subTest(grid=grid, field=field), self.assertRaises(ValueError):
                    attrs.evolve(build_scattering_simulation(), **{field: grid})
        with self.assertRaises(ValueError):
            attrs.evolve(
                build_scattering_simulation(), theory_epsilon_over_gamma_w=[0, 0.5]
            )
        ensemble = GOE(seed=123, num_majoranas=4)
        small = attrs.evolve(
            build_scattering_simulation(),
            compound=CompoundEnsemble(ensemble=ensemble, num_open_channels=2),
            center_energy=0.5 * ensemble.spectral_radius,
            epsilon_over_gamma_w=[0, 5.5],
            theory_epsilon_over_gamma_w=[0, 5.5],
        )
        with (
            patch.object(
                type(small.compound.ensemble),
                "eigsys_stream",
                side_effect=AssertionError("sampling started"),
            ),
            self.assertRaisesRegex(ValueError, "spectral support"),
        ):
            small.execute()
        zero = build_scattering_simulation()
        zero._prepare_sampling()
        object.__setattr__(next(iter(zero)), "theory_weisskopf_estimate", 0.0)
        with self.assertRaisesRegex(ValueError, "positive and finite"):
            zero._rebuild_energy_routes()

    def test_future_archives_omit_ratio_and_rotation_fields(self):
        simulation = build_scattering_simulation(realizs=4)
        with mock_references():
            simulation.execute()
        fields = attrs.fields_dict(type(next(iter(simulation))))
        self.assertFalse(
            any(
                name.startswith(("theory_zero_", "theory_normalization_"))
                for name in fields
            )
        )
        self.assertNotIn("normalization_reference", fields)
        self.assertNotIn("normalization_reference", attrs.fields_dict(type(simulation)))
        self.assertNotIn("real_imag_covariance", fields)
        with tempfile.TemporaryDirectory() as root:
            directory = simulation.save(root)
            with np.load(
                directory / next(iter(simulation)).to_path, allow_pickle=False
            ) as archive:
                self.assertEqual(
                    set(archive.files) - {"__module__", "__qualname__"}, set(fields)
                )

    def test_theory_grid_conversion_includes_zero_as_an_ordinary_point(self):
        simulation = build_scattering_simulation(realizs=4)
        with mock_references():
            simulation.execute()
        data = next(iter(simulation))
        eps = data.theory_epsilon_over_gamma_w * data.theory_weisskopf_estimate
        for t, cls in enumerate((VWZ, GUECorrelation)):
            from tests.scattering_support import diagnostic_reference

            model = cls(
                transmissions=data.theory_transmission_coefficients,
                mean_s=data.theory_mean_s,
            )
            expected = np.array([diagnostic_reference(model, e).value for e in eps])
            np.testing.assert_allclose(
                data.theory_correlation[t],
                np.broadcast_to(expected, data.theory_correlation[t].shape),
            )

    def test_future_archives_restore_without_prediction_and_detect_changed_scale(self):
        simulation = attrs.evolve(
            build_scattering_simulation(realizs=4),
            coupling_multipliers=(0.5, 1),
            compute_theory=False,
        )
        simulation.execute()
        with tempfile.TemporaryDirectory() as root:
            destination = simulation.save(root)
            with (
                no_sampling(),
                no_references(),
                patch(
                    "rmtpy.simulations.scattering_correlations.scattering_correlations_simulation.predict_scattering_inputs",
                    side_effect=AssertionError("recomputed scale"),
                ),
            ):
                restored = ScatteringCorrelationsSimulation.load(destination)
            np.testing.assert_array_equal(restored.energies, simulation.energies)
            for a, b in zip(simulation, restored, strict=True):
                assert_data_equal(self, a, b)
            data = next(iter(restored))
            data.physical_separations[-1] *= 1.01
            with self.assertRaisesRegex(ValueError, "sampling references"):
                next(iter(simulation)).validate_contribution(data)

    def test_aggregation_and_deferred_theory_use_saved_scale(self):
        from rmtpy.simulations import compute_simulation_theory

        with tempfile.TemporaryDirectory() as root:
            paths = []
            for i in range(2):
                simulation = attrs.evolve(
                    build_scattering_simulation(realizs=4, seed=123 + i),
                    compute_theory=False,
                )
                simulation.execute()
                paths.append(simulation.save(Path(root) / f"job_{i}_outputs"))
            with patch(
                "rmtpy.simulations.scattering_correlations.scattering_correlations_simulation.predict_scattering_inputs",
                side_effect=AssertionError("recomputed scale"),
            ):
                combined = ScatteringCorrelationsSimulation.aggregate(
                    root, compute_theory=False
                )
                self.assertEqual(next(iter(combined)).realizs, 8)
                with mock_references():
                    completed = compute_simulation_theory(
                        paths[0] / "manifest.json", replot=False
                    )
            self.assertTrue(next(iter(completed)).theory_computed)
            self.assertTrue(np.all(np.isfinite(next(iter(completed)).theory_correlation)))
