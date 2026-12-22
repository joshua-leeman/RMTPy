"""Precision controls for CDO evolution and saved runs."""

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import attrs
import numpy as np

from rmtpy.ensembles import GOE, GSE, GUE
from rmtpy.serialization import unwrap_json_value
from rmtpy.simulations import (
    CDOEstimateSimulation,
    Simulation,
    SpectralStatisticsSimulation,
    run_cdo_estimate_simulation,
)
from rmtpy.simulations.cdo_estimate import CDOEstimateData
from rmtpy.simulations.cdo_estimate.cdo_estimate.cdo_estimate_data import (
    EvolutionWorkspace,
)
from rmtpy.simulations.cdo_estimate.density_statistics import plotted_loss
from rmtpy.simulations.form_factors import FormFactorsData
from tests.cdo_support import reference_for
from tests.support import assert_data_equal, inject_stream, no_sampling


class CDOEvolutionPrecisionTests(unittest.TestCase):
    def test_defaults_matching_grids_and_dtype_validation(self):
        ensemble = GUE(num_majoranas=6, max_spectral_polynomial_degree=2, seed=17)
        spectral = SpectralStatisticsSimulation(ensemble=ensemble, realizs=1)
        cdo = CDOEstimateSimulation(
            ensemble=ensemble, realizs=1, spectral_reference=reference_for(ensemble)
        )
        self.assertEqual(cdo.evolution_dtype, np.dtype("complex64"))
        ordinary = {
            (item.unfolding, item.polynomial_degree): item
            for item in spectral
            if isinstance(item, FormFactorsData) and item.gaussian_window_width is None
        }
        for item in spectral:
            if isinstance(item, FormFactorsData):
                self.assertEqual(item.num_times, 3072)
        for data in cdo:
            self.assertEqual(data.num_times, 3072)
            self.assertEqual(data.times.dtype, np.float64)
            np.testing.assert_array_equal(
                data.times, ordinary[(data.unfolding, data.polynomial_degree)].times
            )
        for value in ("complex64", "complex128", np.complex64, np.dtype("complex128")):
            with self.subTest(value=value):
                changed = attrs.evolve(cdo, evolution_dtype=value)
                self.assertEqual(changed.evolution_dtype, np.dtype(value))
                parameters = changed.manifest.configuration["parameters"]
                self.assertEqual(
                    unwrap_json_value(parameters["evolution_dtype"]), np.dtype(value)
                )
        for value in ("float32", "float64", "int64", "object", "bad", None):
            with self.subTest(value=value), self.assertRaises((TypeError, ValueError)):
                attrs.evolve(cdo, evolution_dtype=value)

    def test_converted_vectors_and_workspace_are_reused_across_unfoldings(self):
        accumulate = CDOEstimateData.accumulate_eigensystem
        matmul = np.matmul
        for ensemble_type in (GOE, GUE, GSE):
            ensemble = ensemble_type(
                num_majoranas=6, max_spectral_polynomial_degree=2, seed=29
            )
            reference = reference_for(ensemble)
            records = [
                (e.copy(), v.copy())
                for e, v in deepcopy(ensemble).eigsys_stream(indices=(1, 2))
            ]
            originals = [(e.copy(), v.copy()) for e, v in records]
            for precision in ("complex64", "complex128"):
                with self.subTest(ensemble=ensemble_type.__name__, precision=precision):
                    simulation = CDOEstimateSimulation(
                        ensemble=ensemble,
                        realizs=2,
                        spectral_reference=reference,
                        evolution_dtype=precision,
                        coherence_indices=((0, 1),),
                    )
                    expected_dtype = np.dtype(
                        precision
                        if np.iscomplexobj(records[0][1])
                        else np.dtype(precision).char.lower()
                    )
                    calls = []
                    products = []

                    def record_accumulation(
                        data,
                        levels,
                        vectors,
                        expected_dtype=expected_dtype,
                        calls=calls,
                        **kwargs,
                    ):
                        workspace = kwargs["workspace"]
                        self.assertEqual(vectors.dtype, expected_dtype)
                        self.assertTrue(vectors.flags.f_contiguous)
                        self.assertEqual(workspace.dtype, expected_dtype)
                        self.assertEqual(workspace.weighted.dtype, expected_dtype)
                        self.assertEqual(workspace.amplitudes.dtype, expected_dtype)
                        self.assertEqual(
                            workspace.phases.dtype,
                            np.complex128 if np.iscomplexobj(vectors) else np.float64,
                        )
                        self.assertEqual(workspace.populations.dtype, np.float64)
                        self.assertEqual(workspace.survival_scratch.dtype, np.float64)
                        self.assertEqual(workspace.coherence.dtype, np.complex128)
                        calls.append((levels, vectors, workspace))
                        return accumulate(data, levels, vectors, **kwargs)

                    def record_matmul(
                        first,
                        second,
                        expected_dtype=expected_dtype,
                        products=products,
                        **kwargs,
                    ):
                        self.assertEqual(first.dtype, expected_dtype)
                        self.assertEqual(second.dtype, expected_dtype)
                        self.assertEqual(kwargs["out"].dtype, expected_dtype)
                        products.append(first)
                        return matmul(first, second, **kwargs)

                    with (
                        inject_stream(
                            ensemble_type, "eigsys_stream", return_value=iter(records)
                        ),
                        patch.object(
                            CDOEstimateData, "accumulate_eigensystem", record_accumulation
                        ),
                        patch(
                            "rmtpy.simulations.cdo_estimate.cdo_estimate.cdo_estimate_data.np.matmul",
                            side_effect=record_matmul,
                        ),
                        patch(
                            "rmtpy.simulations.cdo_estimate.cdo_estimate_simulation.EvolutionWorkspace",
                            wraps=EvolutionWorkspace,
                        ) as allocate,
                    ):
                        simulation.execute()
                    self.assertEqual(allocate.call_count, 1)
                    self.assertTrue(products)
                    variants = len(tuple(simulation))
                    self.assertEqual(len(calls), 2 * variants)
                    for draw in range(2):
                        group = calls[draw * variants : (draw + 1) * variants]
                        self.assertIs(group[0][0], records[draw][0])
                        self.assertTrue(all(call[1] is group[0][1] for call in group))
                    for (e, v), (original_e, original_v) in zip(
                        records, originals, strict=True
                    ):
                        np.testing.assert_array_equal(e, original_e)
                        np.testing.assert_array_equal(v, original_v)
                    for data in simulation:
                        for name in (
                            "populations",
                            "survival_cross_products",
                            "population_cross_products",
                            "batch_variance_constants",
                            "purity",
                            "von_neumann_entropy",
                        ):
                            self.assertEqual(getattr(data, name).dtype, np.float64)
                        self.assertEqual(data.coherences.dtype, np.complex128)

    def test_mixed_precision_diagnostics_match_double_precision(self):
        for ensemble_type in (GOE, GUE, GSE):
            ensemble = ensemble_type(
                num_majoranas=6, max_spectral_polynomial_degree=1, seed=37
            )
            reference = reference_for(ensemble)
            records = [
                (e.copy(), v.copy())
                for e, v in deepcopy(ensemble).eigsys_stream(indices=range(1, 17))
            ]
            simulations = []
            for precision in ("complex64", "complex128"):
                simulation = CDOEstimateSimulation(
                    ensemble=ensemble,
                    realizs=16,
                    spectral_reference=reference,
                    coherence_indices=((0, 1), (1, 0)),
                    evolution_dtype=precision,
                )
                with inject_stream(
                    ensemble_type, "eigsys_stream", return_value=iter(records)
                ):
                    simulation.execute()
                simulations.append(simulation)
            for mixed, double in zip(*simulations, strict=True):
                with self.subTest(
                    ensemble=ensemble_type.__name__, unfolding=mixed.unfolding
                ):
                    for name in (
                        "populations",
                        "coherences",
                        "survival_probability",
                        "survival_probability_standard_error",
                        "purity",
                        "von_neumann_entropy",
                        "mean_state_trace_distance",
                    ):
                        np.testing.assert_allclose(
                            getattr(mixed, name),
                            getattr(double, name),
                            rtol=2e-6,
                            atol=2e-6,
                            equal_nan=True,
                        )
                    np.testing.assert_allclose(
                        mixed.populations.sum(axis=0), 1, atol=2e-6
                    )
                    same_regime = (
                        mixed.quadratic_excess_mask[0] == double.quadratic_excess_mask[0]
                    )
                    self.assertGreater(np.mean(same_regime), 0.999)
                    for quantity in (
                        "hilbert_schmidt_divergence",
                        "kullback_leibler_divergence",
                    ):
                        for mode in ("absolute", "scaled_excess", "ratio"):
                            values, errors = plotted_loss(mixed, quantity, mode, 1)
                            expected, expected_errors = plotted_loss(
                                double, quantity, mode, 1
                            )
                            np.testing.assert_allclose(
                                values, expected, rtol=2e-5, atol=2e-5, equal_nan=True
                            )
                            # Excess and ratio errors switch estimators at a noise
                            # threshold. Rounding can move a boundary point into
                            # the other regime even when the losses agree.
                            comparable = (
                                slice(None) if mode == "absolute" else same_regime
                            )
                            np.testing.assert_allclose(
                                errors[comparable],
                                expected_errors[comparable],
                                rtol=2e-5,
                                atol=2e-5,
                                equal_nan=True,
                            )

    def test_runner_manifest_round_trip_and_strict_legacy_rejection(self):
        ensemble = GUE(num_majoranas=6, seed=13, max_spectral_polynomial_degree=0)
        reference = reference_for(ensemble)
        with tempfile.TemporaryDirectory() as root:
            for job, precision in enumerate(("complex64", "complex128")):
                output = Path(root) / f"job_{job}_outputs"
                simulation = run_cdo_estimate_simulation(
                    ensemble=attrs.evolve(ensemble),
                    realizs=2,
                    spectral_reference=reference,
                    evolution_dtype=np.dtype(precision),
                    directory=output,
                )
                manifest = next(output.rglob("manifest.json"))
                with no_sampling():
                    restored = Simulation.load(manifest.parent)
                self.assertEqual(restored.evolution_dtype, np.dtype(precision))
                self.assertEqual(simulation.manifest, restored.manifest)
                for first, second in zip(simulation, restored, strict=True):
                    assert_data_equal(self, first, second)
            with self.assertRaisesRegex(ValueError, "incompatible configuration"):
                CDOEstimateSimulation.aggregate(root)
            document = json.loads(manifest.read_text())
            del document["configuration"]["parameters"]["evolution_dtype"]
            manifest.write_text(json.dumps(document))
            with self.assertRaisesRegex(
                ValueError, "Missing parameters.*evolution_dtype"
            ):
                CDOEstimateSimulation.load(manifest.parent)

    def test_old_reference_grid_remains_incompatible(self):
        ensemble = GUE(num_majoranas=6, seed=23, max_spectral_polynomial_degree=0)
        reference = reference_for(ensemble)
        original = reference.form_factors[("raw", None)]
        old_grid = FormFactorsData(
            dimension=ensemble.dimension,
            num_times=6144,
            scale=original.scale,
            logD_time_support=original.logD_time_support,
        )
        old_grid.compute_moment_contributions(np.linspace(-1, 1, ensemble.dimension))
        old_grid.compute_statistics()
        reference.form_factors[("raw", None)] = old_grid
        with self.assertRaisesRegex(ValueError, "time grid.*does not match"):
            CDOEstimateSimulation(
                ensemble=ensemble, realizs=1, spectral_reference=reference
            )
