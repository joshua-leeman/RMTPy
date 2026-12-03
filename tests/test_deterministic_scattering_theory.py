import copy
import unittest
from unittest.mock import patch

import attrs
import numpy as np

from rmtpy.compounds import CompoundEnsemble
from rmtpy.ensembles import GOE
from rmtpy.scattering import (
    VWZ,
    CorrelationGridResult,
    GUECorrelation,
)
from rmtpy.simulations.elastic_enhancement_factor import (
    correlation_enhancement_reference,
    elastic_enhancement_reference,
)
from rmtpy.simulations.elastic_enhancement_factor.couplings import theory_coupling_grid
from rmtpy.simulations.scattering_theory import (
    ScatteringTheoryInputs,
    evaluate_scattering_correlations,
    predict_scattering_inputs,
)
from rmtpy.simulations.transmission_coefficients.self_consistent_transmission import (
    TransmissionPrediction,
    self_consistent_transmission,
)
from tests.scattering_support import build_scattering_simulation
from tests.support import no_sampling
from tests.test_elastic_enhancement_factor import build

ENHANCEMENT_THEORY = (
    "rmtpy.simulations.elastic_enhancement_factor.elastic_enhancement_factor_theory"
)


class DeterministicTheoryTests(unittest.TestCase):
    def test_0101_reference_order_matches_ideal_45_channel_limits(self):
        inputs = ScatteringTheoryInputs(
            prediction=TransmissionPrediction(
                mean_scattering_amplitudes=np.zeros((45, 1), complex),
                transmission_coefficients=np.ones((45, 1)),
                diagnostics=np.zeros((1, 8)),
                backend="diagonal",
            ),
            energy=0.0,
        )
        goe, gue = evaluate_scattering_correlations(
            inputs=inputs,
            epsilon_over_d=[-0.4, 0.0, 0.4],
            correlation_indices=[(0, 1, 0, 1)],
        )
        self.assertAlmostEqual(goe.value[0, 1].real, 1 / 46, delta=1e-8)
        self.assertAlmostEqual(gue.value[0, 1].real, 1 / 45, delta=1e-8)
        self.assertGreater(gue.value[0, 1].real, goe.value[0, 1].real)
        for reference in (goe, gue):
            self.assertEqual(reference.value[0, 1].imag, 0)
            np.testing.assert_allclose(
                reference.value[:, 0], reference.value[:, 2].conj(), atol=1e-14
            )

    def test_single_energy_matches_grid_and_theory_never_samples_or_advances_rng(self):
        compound = build_scattering_simulation().compound
        state = copy.deepcopy(compound.ensemble.rng_state)
        with no_sampling():
            inputs = predict_scattering_inputs(
                compound=compound,
                coupling_multiplier=3.0,
                center_energy=0.2,
            )
            energy = 0.2
            self.assertAlmostEqual(inputs.energy, energy)
            direct = self_consistent_transmission(
                compound=attrs.evolve(compound, couplings=3 * compound.couplings),
                energies=np.array([energy, energy + 0.1]),
            )
            np.testing.assert_allclose(
                inputs.transmissions,
                direct.transmission_coefficients[:, 0],
                atol=1e-12,
            )
            np.testing.assert_allclose(
                inputs.mean_s, direct.mean_scattering_amplitudes[:, 0], atol=1e-12
            )
            self.assertTrue(np.any(np.abs(inputs.mean_s.imag) > 1e-3))
            actual = evaluate_scattering_correlations(
                inputs=inputs,
                epsilon_over_d=[-0.2, 0.0, 0.2],
                correlation_indices=[(0, 0, 1, 1)],
                absorption=0.5,
                inner_order=16,
            )
            for index, cls in enumerate((VWZ, GUECorrelation)):
                model = cls(
                    transmissions=inputs.transmissions,
                    mean_s=inputs.mean_s,
                    absorption=0.5,
                    inner_order=16,
                )
                try:
                    direct_grid = model.correlations([-0.2, 0, 0.2], [(0, 0, 1, 1)])
                    np.testing.assert_array_equal(actual[index].value, direct_grid.value)
                finally:
                    model.clear_cache()
        self.assertEqual(state, compound.ensemble.rng_state)
        for invalid in ([], [np.nan], [np.inf]):
            with self.assertRaises(ValueError):
                self_consistent_transmission(
                    compound=compound, energies=np.array(invalid)
                )

    def test_scattering_and_gaussian_inputs_are_independent(
        self,
    ):
        first = build_scattering_simulation(realizs=4, seed=13)
        second = attrs.evolve(
            build_scattering_simulation(realizs=8, seed=91), jackknife_blocks=3
        )
        first.execute()
        second.execute()
        for a, b in zip(first, second, strict=True):
            for name in a._statistics:
                if name.startswith("theory_"):
                    np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
        data = first.results[1.0].data
        saved = data.theory_correlation.copy()
        data.mean_s[:] = 0
        data.transmission_coefficients[:] = 1
        first._finalize_result(data)
        np.testing.assert_array_equal(data.theory_correlation, saved)

    def test_enhancement_is_geometric_variance_ratio_and_independent_of_samples(self):
        first, second = build(realizs=4, seed=15), build(realizs=7, seed=62)
        first.execute()
        second.execute()
        for a, b in zip(first, second, strict=True):
            np.testing.assert_array_equal(a.theory_enhancement, b.theory_enhancement)
            np.testing.assert_allclose(
                a.theory_enhancement,
                np.sqrt(np.prod(a.theory_elastic_variance, axis=-1))
                / a.theory_inelastic_variance,
            )
            np.testing.assert_array_equal(
                a.theory_total_transmission,
                a.theory_transmission_coefficients.sum(axis=-1),
            )
        data = first.data
        for theory, cls in enumerate((VWZ, GUECorrelation)):
            model = cls(
                transmissions=data.theory_transmission_coefficients[0],
                mean_s=data.theory_mean_s[0],
                inner_order=8,
            )
            try:
                reference = model.correlations(
                    [0],
                    [(1, 1, 1, 1), (0, 0, 0, 0), (1, 0, 1, 0)],
                    atol=1e-9,
                    rtol=1e-8,
                )
                variances = np.real(reference.value[:, 0])
                np.testing.assert_allclose(
                    data.theory_elastic_variance[theory, 0, 2], variances[:2]
                )
                np.testing.assert_array_equal(
                    data.theory_elastic_outer_error[theory, 0, 2],
                    reference.outer_error[:2, 0],
                )
                self.assertAlmostEqual(
                    data.theory_enhancement[theory, 0, 2],
                    float(np.sqrt(variances[0] * variances[1]) / variances[2]),
                )
                self.assertNotAlmostEqual(
                    data.theory_enhancement[theory, 0, 2],
                    float(variances[0] / variances[2]),
                )
                self.assertAlmostEqual(
                    data.theory_enhancement[theory, 0, 0],
                    data.theory_enhancement[theory, 0, 2],
                )
            finally:
                model.clear_cache()
        compound = attrs.evolve(first.compound, couplings=[0, 1, 1, 1])
        with no_sampling():
            reference = correlation_enhancement_reference(
                compound=compound,
                coupling_multipliers=[1],
                channel_pairs=[(0, 1), (1, 0)],
                inner_order=16,
            )
        self.assertTrue(np.all(np.isnan(reference.enhancement)))

    def test_enhancement_deduplicates_components_and_keeps_both_elastic_diagnostics(self):
        compound = build().compound
        inputs = predict_scattering_inputs(compound=compound)
        components = (
            (0, 0, 0, 0),
            (1, 1, 1, 1),
            (0, 1, 0, 1),
            (1, 0, 1, 0),
            (2, 2, 2, 2),
            (2, 1, 2, 1),
        )
        grid = CorrelationGridResult(
            value=np.array([[4], [9], [2], [3], [16], [6]], complex),
            outer_error=np.arange(1, 7, dtype=float)[:, None] * 1e-8,
            inner_order=8,
            messages=tuple(((f"component {i}", "diagnostic"),) for i in range(6)),
        )
        with (
            no_sampling(),
            patch(ENHANCEMENT_THEORY + ".predict_scattering_inputs", return_value=inputs),
            patch(
                ENHANCEMENT_THEORY + ".evaluate_scattering_correlations",
                return_value=(grid, grid),
            ) as evaluate,
        ):
            reference = correlation_enhancement_reference(
                compound=compound,
                coupling_multipliers=[1],
                channel_pairs=[(0, 1), (1, 0), (2, 1)],
                inner_order=8,
            )
        self.assertEqual(evaluate.call_args.kwargs["correlation_indices"], components)
        self.assertEqual(evaluate.call_args.kwargs["epsilon_over_d"], (0.0,))
        self.assertEqual(evaluate.call_count, 1)
        for beta in range(2):
            np.testing.assert_allclose(reference.enhancement[beta, 0], [3, 2, 2])
            np.testing.assert_array_equal(
                reference.elastic_variance[beta, 0], [[4, 9], [9, 4], [16, 9]]
            )
            np.testing.assert_array_equal(
                reference.elastic_outer_error[beta, 0],
                grid.outer_error[[[0, 1], [1, 0], [4, 1]], 0],
            )
            self.assertEqual(
                reference.elastic_messages[beta][0],
                (
                    ("component 0\ndiagnostic", "component 1\ndiagnostic"),
                    ("component 1\ndiagnostic", "component 0\ndiagnostic"),
                    ("component 4\ndiagnostic", "component 1\ndiagnostic"),
                ),
            )
            self.assertEqual(
                reference.inelastic_messages[beta][0],
                tuple(f"component {i}\ndiagnostic" for i in (2, 3, 5)),
            )

    def test_enhancement_handles_zero_invalid_and_extreme_variances(self):
        compound = build().compound
        inputs = predict_scattering_inputs(compound=compound)
        for variances, expected in (
            ((4, 9, 2), 3),
            ((0, 9, 2), 0),
            ((4, 0, 2), 0),
            ((0, 0, 2), 0),
            ((4, 9, 0), np.nan),
            ((4, 9, -1), np.nan),
            ((-4, 9, 2), np.nan),
            ((4, -9, 2), np.nan),
            ((-4, -9, 2), np.nan),
            ((np.nan, 9, 2), np.nan),
            ((4, np.nan, 2), np.nan),
            ((4, 9, np.nan), np.nan),
            ((np.inf, 9, 2), np.nan),
            ((4, np.inf, 2), np.nan),
            ((4, 9, np.inf), np.nan),
            ((1e300, 1e300, 1e300), 1),
            ((1e-250, 1e-250, 1e-250), 1),
            ((1e300, 1e300, 1e-300), np.nan),
        ):
            grid = CorrelationGridResult(
                value=np.asarray(variances, complex)[:, None],
                outer_error=np.zeros((3, 1)),
                inner_order=8,
                messages=(((),),) * 3,
            )
            with (
                self.subTest(variances=variances),
                np.errstate(all="raise"),
                patch(
                    ENHANCEMENT_THEORY + ".predict_scattering_inputs", return_value=inputs
                ),
                patch(
                    ENHANCEMENT_THEORY + ".evaluate_scattering_correlations",
                    return_value=(grid, grid),
                ),
            ):
                reference = correlation_enhancement_reference(
                    compound=compound,
                    coupling_multipliers=[1],
                    channel_pairs=[(0, 1)],
                    inner_order=8,
                )
                np.testing.assert_allclose(reference.enhancement, expected)

    def test_ideal_and_many_weak_channel_limits_and_quadrature_convergence(self):
        compound = CompoundEnsemble(
            num_free_complex_fermions=1, ensemble=GOE(num_majoranas=8, seed=4)
        )
        for transmission, channels in ((1.0, 4), (0.002, 24)):
            prediction = TransmissionPrediction(
                mean_scattering_amplitudes=np.full(
                    (channels, 1), np.sqrt(1 - transmission), complex
                ),
                transmission_coefficients=np.full((channels, 1), transmission),
                diagnostics=np.zeros((1, 8)),
                backend="diagonal",
            )
            inputs = ScatteringTheoryInputs(prediction=prediction, energy=0.0)
            references = []
            with patch(
                "rmtpy.simulations.elastic_enhancement_factor.elastic_enhancement_factor_theory.predict_scattering_inputs",
                return_value=inputs,
            ):
                for order in (64, 128):
                    references.append(
                        correlation_enhancement_reference(
                            compound=compound,
                            coupling_multipliers=[1],
                            channel_pairs=[(0, 1)],
                            inner_order=order,
                        )
                    )
            np.testing.assert_allclose(
                references[0].enhancement, references[1].enhancement, atol=2e-6, rtol=2e-6
            )
            expected = (
                np.array([2.0, 1.0])
                if transmission == 1
                else np.array(
                    [
                        elastic_enhancement_reference(
                            [transmission * channels], dyson_index=beta
                        ).value[0]
                        for beta in (1, 2)
                    ]
                )
            )
            np.testing.assert_allclose(
                references[1].enhancement[:, 0, 0],
                expected,
                atol=1e-10 if transmission == 1 else 0.005,
            )

    def test_dense_grid_boundary_singleton_and_validation(self):
        default = attrs.evolve(build(), theory_coupling_multipliers=None)
        grid = default.theory_coupling_multipliers
        assert grid is not None
        self.assertGreaterEqual(len(grid), 121)
        self.assertTrue(np.all(np.isin(default.coupling_multipliers, grid)))
        self.assertEqual(np.count_nonzero(default.data.theory_coupling_alphas == 0), 1)
        np.testing.assert_array_equal(
            theory_coupling_grid(None, sampled=np.array([2.0]), baseline_alpha=0), [2.0]
        )
        for values in ([1, 2], [0.2, 3, 1], [0.2, np.nan, 3], [-1, 3], [0.2, 0.2, 3], []):
            with self.assertRaises((ValueError, TypeError)):
                theory_coupling_grid(
                    values, sampled=np.array([0.2, 1, 3]), baseline_alpha=0
                )
        with self.assertRaises(ValueError):
            attrs.evolve(build(), theory_inner_order=7)
        with self.assertRaises(TypeError):
            attrs.evolve(build(), theory_inner_order=True)
