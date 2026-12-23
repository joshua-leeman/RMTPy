import copy
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

import attrs
import numpy as np

from rmtpy import api
from rmtpy.compounds import CompoundEnsemble
from rmtpy.ensembles import GOE
from rmtpy.scattering import (
    VWZ,
    AccuracyStatus,
    CorrelationGridResult,
    GUECorrelation,
)
from rmtpy.simulations.scattering_theory import (
    ScatteringTheoryInputs,
    evaluate_scattering_correlations,
    predict_scattering_inputs,
)
from rmtpy.theory.bulk import elastic_enhancement_reference
from rmtpy.theory.sweep import dense_multipliers
from rmtpy.theory.transmission import (
    predict_transmission,
)
from rmtpy.theory.transmission_prediction import TransmissionPrediction
from tests.support import no_sampling


def compound_for(seed=123):
    return CompoundEnsemble(
        num_free_complex_fermions=1,
        ensemble=GOE(num_majoranas=8, seed=seed),
        couplings=[0.7, 1.2, 0.9, 1.5],
    )


def measured(root, *, seed=123, count=4, strengths=(1.0,), contacts=None):
    compound = compound_for(seed)
    plan = api.plan(
        compound.ensemble,
        "correlations",
        sequence=compound.ensemble.sequence,
        measurements=dict(
            fields=("amplitudes",),
            coordinate="raw",
            contacts=compound if contacts is None else contacts,
            multipliers=strengths,
            gaps=(0.0, 0.5, 1.0),
            pairs=((0, 0, 0, 0), (0, 1, 0, 1), (0, 0, 1, 1)),
            directions=((0, 1), (2, 3), (1, 0), (2, 1)),
        ),
    )
    return api.save(api.sample(plan, indices=range(1, count + 1), workers=1), store=root)


def comparison(run, branch="GOE", **options):
    with no_sampling():
        return api.predict(
            run,
            model=dict(
                law="self_consistent", branch=branch, **({"inner_order": 8} | options)
            ),
            reference=None,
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
        compound = compound_for()
        state = copy.deepcopy(compound.ensemble.sequence)
        with no_sampling():
            inputs = predict_scattering_inputs(
                compound=compound,
                coupling_multiplier=3.0,
                center_energy=0.2,
            )
            energy = 0.2
            self.assertAlmostEqual(inputs.energy, energy)
            direct = predict_transmission(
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
        self.assertEqual(state, compound.ensemble.sequence)
        for invalid in ([], [np.nan], [np.inf]):
            with self.assertRaises(ValueError):
                predict_transmission(compound=compound, energies=np.array(invalid))

    def test_scattering_and_gaussian_inputs_are_independent(
        self,
    ):
        with TemporaryDirectory() as root:
            first = measured(root, seed=13, count=4)
            second = measured(root, seed=91, count=8)
            for branch in ("GOE", "GUE"):
                a, b = (
                    comparison(run, branch, gaps=np.linspace(0, 1, 5))
                    for run in (first, second)
                )
                for field in a.values:
                    np.testing.assert_array_equal(a.values[field], b.values[field])
                before = a.values["normal"].copy()
                api.estimate(
                    first,
                    statistic=dict(kind="correlations", groups=3),
                    uncertainty="delete_group",
                )
                np.testing.assert_array_equal(a.values["normal"], before)

    def test_enhancement_is_geometric_variance_ratio_and_independent_of_samples(self):
        with TemporaryDirectory() as root:
            strengths = (0.2, 1.0, 3.0)
            first = measured(root, seed=15, count=4, strengths=strengths)
            second = measured(root, seed=62, count=7, strengths=strengths)
            for branch, cls in (("GOE", VWZ), ("GUE", GUECorrelation)):
                predictions = [
                    comparison(run, branch, kind="enhancement") for run in (first, second)
                ]
                a, b = [p.values for p in predictions]
                np.testing.assert_array_equal(a["F"], b["F"])
                route = np.asarray(predictions[0].details["variance_indices"])
                variances = a["variance"][:, route]
                np.testing.assert_allclose(
                    a["F"],
                    np.sqrt(np.prod(variances[..., :2], axis=-1)) / variances[..., 2],
                )
                np.testing.assert_array_equal(a["total"], a["T"].sum(axis=-1))
                model = cls(transmissions=a["T"][0], mean_s=a["mean_s"][0], inner_order=8)
                try:
                    reference = model.correlations(
                        [0],
                        [(1, 1, 1, 1), (0, 0, 0, 0), (1, 0, 1, 0)],
                        atol=1e-9,
                        rtol=1e-8,
                    )
                    direct = reference.value[:, 0].real
                    np.testing.assert_allclose(variances[0, 2], direct)
                    np.testing.assert_array_equal(
                        a["outer_error"][0, route[2]], reference.outer_error[:, 0]
                    )
                    self.assertAlmostEqual(
                        a["F"][0, 2], np.sqrt(direct[0] * direct[1]) / direct[2]
                    )
                    self.assertNotAlmostEqual(a["F"][0, 2], direct[0] / direct[2])
                    self.assertAlmostEqual(a["F"][0, 0], a["F"][0, 2])
                finally:
                    model.clear_cache()
            compound = attrs.evolve(compound_for(), couplings=[0, 1, 1, 1])
            run = measured(root, contacts=compound)
            for branch in ("GOE", "GUE"):
                result = comparison(
                    run,
                    branch,
                    kind="enhancement",
                    directions=[(0, 1), (1, 0)],
                    inner_order=16,
                )
                self.assertTrue(np.all(np.isnan(result.values["F"])))

    def test_enhancement_deduplicates_components_and_keeps_both_elastic_diagnostics(self):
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
            accuracy_status=np.full((6, 1), AccuracyStatus.CONVERGED),
            messages=tuple(((f"component {i}", "diagnostic"),) for i in range(6)),
        )
        with TemporaryDirectory() as root:
            run = measured(root)
            for branch, cls in (("GOE", VWZ), ("GUE", GUECorrelation)):
                with patch.object(cls, "correlations", return_value=grid) as evaluate:
                    result = comparison(
                        run,
                        branch,
                        kind="enhancement",
                        directions=[(0, 1), (1, 0), (2, 1)],
                    )
                self.assertEqual(
                    evaluate.call_args.kwargs["correlation_indices"], components
                )
                self.assertEqual(evaluate.call_args.kwargs["epsilon_over_d"], (0.0,))
                self.assertEqual(evaluate.call_count, 1)
                rows = np.asarray(result.details["variance_indices"])
                values = result.values
                np.testing.assert_allclose(values["F"][0], [3, 2, 2])
                np.testing.assert_array_equal(
                    values["variance"][0, rows[:, :2]], [[4, 9], [9, 4], [16, 9]]
                )
                np.testing.assert_array_equal(
                    values["outer_error"][0, rows[:, :2]],
                    grid.outer_error[[[0, 1], [1, 0], [4, 1]], 0],
                )
                notes = np.array(["\n".join(m) for m in result.details["messages"][0]])
                np.testing.assert_array_equal(
                    notes[rows],
                    [
                        [f"component {i}\ndiagnostic" for i in row]
                        for row in ((0, 1, 2), (1, 0, 3), (4, 1, 5))
                    ],
                )

    def test_enhancement_handles_zero_invalid_and_extreme_variances(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        run = measured(root.name)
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
                accuracy_status=np.full((3, 1), AccuracyStatus.CONVERGED),
            )
            with (
                self.subTest(variances=variances),
                np.errstate(all="raise"),
                patch.object(VWZ, "correlations", return_value=grid),
            ):
                result = comparison(run, kind="enhancement", directions=[(0, 1)])
                np.testing.assert_allclose(result.values["F"], expected)

    def test_ideal_and_many_weak_channel_limits_and_quadrature_convergence(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        run = measured(root.name)
        for transmission, channels in ((1.0, 4), (0.002, 24)):
            references = []
            with patch(
                "rmtpy.theory.placement.solve",
                return_value=(
                    np.full(channels, np.sqrt(1 - transmission), complex),
                    np.full(channels, transmission),
                    np.zeros(8),
                    {},
                ),
            ):
                for order in (64, 128):
                    references.append(
                        np.array(
                            [
                                comparison(
                                    run,
                                    branch,
                                    kind="enhancement",
                                    directions=[(0, 1)],
                                    inner_order=order,
                                ).values["F"][0, 0]
                                for branch in ("GOE", "GUE")
                            ]
                        )
                    )
            np.testing.assert_allclose(references[0], references[1], atol=2e-6, rtol=2e-6)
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
                references[1],
                expected,
                atol=1e-10 if transmission == 1 else 0.005,
            )

    def test_dense_grid_boundary_singleton_and_validation(self):
        sampled = np.array([0.2, 1.0, 3.0])
        grid = dense_multipliers(sampled, baseline_alpha=0)
        self.assertGreaterEqual(len(grid), 121)
        self.assertTrue(np.all(np.isin(sampled, grid)))
        self.assertEqual(np.count_nonzero(2 * np.log10(grid) == 0), 1)
        np.testing.assert_array_equal(dense_multipliers([2.0], baseline_alpha=0), [2.0])
        for values in ([1, 2], [0.2, 3, 1], [0.2, np.nan, 3], [-1, 3], [0.2, 0.2, 3], []):
            with self.assertRaises((ValueError, TypeError)):
                dense_multipliers(sampled, baseline_alpha=0, grid=values)
        with TemporaryDirectory() as root:
            run = measured(root)
            with self.assertRaises(ValueError):
                comparison(run, inner_order=7)
            with self.assertRaises(TypeError):
                comparison(run, inner_order=True)
