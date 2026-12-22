import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from typing import cast
from unittest.mock import patch

import attrs
import numpy as np

from rmtpy.ensembles import GOE, GSE, GUE, Poisson
from rmtpy.serialization import unwrap_json_value
from rmtpy.simulations import (
    CDOEstimateSimulation,
    Simulation,
    SpectralStatisticsSimulation,
)
from rmtpy.simulations.base_data import Data
from rmtpy.simulations.cdo_estimate import CDOEstimateData
from rmtpy.simulations.cdo_estimate.cdo_estimate.cdo_estimate_data import (
    EvolutionWorkspace,
)
from rmtpy.simulations.cdo_estimate.cdo_estimate_statistics import (
    CDO_FUNCTIONS,
)
from rmtpy.simulations.cdo_estimate.spectral_form_factors_references import (
    load_spectral_reference,
    prepare_cdo_form_factors,
)
from rmtpy.simulations.enums import ExecutionState
from rmtpy.simulations.form_factors import FormFactorsData
from rmtpy.simulations.unfolding import TruncatedPolynomialCDFFactory, unfold_values
from rmtpy.universal import cdo_depolarization_parameter, wigner_dyson_sff
from tests.cdo_support import (
    chosen_ensemble,
    prepared_data,
    reference_for,
    save_spectral,
)
from tests.support import (
    assert_data_equal,
    assert_observed_draws,
    build_ensemble,
    json_mapping,
    manifest_section,
    no_sampling,
)


class CDOStateTests(unittest.TestCase):
    def test_defaults_indices_and_input_ownership(self) -> None:
        ensemble = build_ensemble()
        pairs = [[np.int64(0), 1], [1, 0], [0, 1]]
        simulation = CDOEstimateSimulation(
            ensemble=ensemble,
            realizs=1,
            spectral_reference=reference_for(ensemble),
            initial_state_index=np.int64(1),
            coherence_indices=pairs,
        )
        pairs[0][0] = 1
        self.assertEqual(simulation.initial_state_index, 1)
        self.assertIs(type(simulation.initial_state_index), int)
        self.assertEqual(simulation.coherence_indices, ((0, 1), (1, 0), (0, 1)))
        self.assertFalse(hasattr(simulation, "initial_state"))
        saved = cast(dict[str, object], simulation.manifest.configuration["parameters"])
        self.assertEqual(saved["initial_state_index"], 1)
        self.assertEqual(
            unwrap_json_value(saved["coherence_indices"]), simulation.coherence_indices
        )
        for data in simulation:
            self.assertFalse(data.times.flags.writeable)
            self.assertEqual(data.populations.dtype, np.float64)
            self.assertEqual(data.coherences.dtype, np.complex128)
            self.assertIsInstance(data, Data)
            self.assertTrue(np.shares_memory(data.survival_probability, data.populations))
            self.assertEqual(data.survival_cross_products.shape, (data.num_times,))
        default = CDOEstimateSimulation(
            ensemble=ensemble, realizs=1, spectral_reference=reference_for(ensemble)
        )
        self.assertEqual(default.initial_state_index, 0)
        self.assertEqual(default.raw_data.coherences.shape, (0, 3072))

    def test_invalid_inputs_and_incompatible_data(self) -> None:
        for index in (True, np.bool_(False), 0.0, 1.5, -1, 2, np.array([1]), None, "0"):
            with self.subTest(index=index), self.assertRaises((TypeError, ValueError)):
                CDOEstimateData(dimension=2, num_times=3, initial_state_index=index)
        for pairs in (
            None,
            "01",
            [(0, 0)],
            [(0, 2)],
            [(-1, 1)],
            [(0, 1, 2)],
            [(0,)],
            [(False, 1)],
            [(0.0, 1)],
            [0],
        ):
            with self.subTest(pairs=pairs), self.assertRaises((TypeError, ValueError)):
                CDOEstimateData(dimension=2, num_times=3, coherence_indices=pairs)
        data = CDOEstimateData(dimension=2, num_times=3)
        with self.assertRaises(ValueError):
            data.validate_contribution(attrs.evolve(data, initial_state_index=1))
        for pairs in ((), np.empty((0, 2), dtype=int), np.array([[0, 1]])):
            accepted = CDOEstimateData(dimension=2, num_times=3, coherence_indices=pairs)
            self.assertEqual(len(accepted.coherence_indices), len(pairs))

    def test_invalid_eigensystems_fail_execution(self) -> None:
        ensemble = build_ensemble()
        reference = reference_for(ensemble)
        for eigensystem in (
            (np.ones(3), np.eye(2)),
            (np.ones(2), np.zeros((2, 2))),
            (np.ones(2), np.ones((2, 2))),
            (np.ones(2), np.eye(3)),
        ):
            failed = CDOEstimateSimulation(
                ensemble=ensemble, realizs=1, spectral_reference=reference
            )
            with (
                patch.object(GOE, "eigsys_stream", return_value=iter((eigensystem,))),
                self.assertRaises(ValueError),
            ):
                failed.execute()
            self.assertEqual(failed.execution_state, ExecutionState.FAILED)
            with self.assertRaises(RuntimeError):
                failed.execute()


class CDOSamplingTests(unittest.TestCase):
    def test_all_native_dtypes_match_dense_evolution_and_preserve_inputs(self) -> None:
        rng = np.random.default_rng(8492)
        for dtype in (np.float32, np.float64, np.complex64, np.complex128):
            for initial in (0, 2):
                with self.subTest(dtype=dtype, initial=initial):
                    data = CDOEstimateData(
                        dimension=4,
                        num_times=11,
                        time_chunk_size=3,
                        initial_state_index=initial,
                        coherence_indices=((0, 1), (1, 0), (2, 3), (0, 1)),
                    )
                    prepared_data(data)
                    targets = []
                    for _ in range(3):
                        matrix = rng.normal(size=(4, 4))
                        if np.issubdtype(dtype, np.complexfloating):
                            matrix = matrix + 1j * rng.normal(size=(4, 4))
                        vectors = np.asfortranarray(np.linalg.qr(matrix)[0], dtype=dtype)
                        levels = rng.normal(size=4).astype(vectors.real.dtype)
                        original = vectors.copy()
                        data.accumulate_eigensystem(levels, vectors)
                        targets.append(
                            np.stack(
                                [
                                    (
                                        vectors.astype(complex)
                                        * np.exp(-1j * levels.astype(float) * time)
                                    )
                                    @ vectors.astype(complex).conj().T
                                    for time in data.times
                                ]
                            )[:, :, initial].T
                        )
                        np.testing.assert_array_equal(vectors, original)
                    expected = np.stack(targets)
                    tolerance = 2e-6 if dtype in (np.float32, np.complex64) else 2e-13
                    np.testing.assert_allclose(
                        data.populations,
                        (abs(expected) ** 2).mean(axis=0),
                        atol=tolerance,
                        rtol=tolerance,
                    )
                    for row, (first, second) in enumerate(data.coherence_indices):
                        np.testing.assert_allclose(
                            data.coherences[row],
                            (expected[:, first] * expected[:, second].conj()).mean(
                                axis=0
                            ),
                            atol=tolerance,
                            rtol=tolerance,
                        )
                    np.testing.assert_allclose(
                        data.coherences[0], data.coherences[1].conj(), atol=1e-15
                    )
                    data.compute_statistics()
                    probabilities = abs(expected[:, initial]) ** 2
                    np.testing.assert_allclose(
                        data.survival_probability,
                        probabilities.mean(axis=0),
                        atol=tolerance,
                    )
                    np.testing.assert_allclose(
                        data.survival_probability_standard_error,
                        probabilities.std(axis=0, ddof=1) / np.sqrt(3),
                        atol=tolerance,
                    )
                    np.testing.assert_allclose(
                        data.populations.sum(axis=0), 1, atol=tolerance
                    )
                    self.assertEqual(data.realizs, 3)

    def test_zero_time_diagonal_evolution_and_degenerate_basis_invariance(self) -> None:
        rng = np.random.default_rng(774)
        for identity in (False, True):
            data = CDOEstimateData(
                dimension=4,
                num_times=5,
                initial_state_index=2,
                coherence_indices=((0, 2), (2, 1)),
            )
            times = np.array([0.0, 0.1, 0.3, 0.7, 1.0])
            times.flags.writeable = False
            object.__setattr__(data, "times", times)
            prepared_data(data)
            vectors = (
                np.eye(4)
                if identity
                else np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))[
                    0
                ]
            )
            levels = np.arange(4, dtype=float) if identity else np.ones(4)
            data.accumulate_eigensystem(levels, vectors)
            np.testing.assert_array_equal(data.populations[:, 0], [0, 0, 1, 0])
            np.testing.assert_array_equal(data.coherences[:, 0], 0)
            np.testing.assert_allclose(data.populations[2], 1, atol=2e-15)
            np.testing.assert_allclose(data.coherences, 0, atol=2e-15)
            data.compute_statistics()
            self.assertTrue(np.isnan(data.survival_probability_standard_error).all())

    def test_single_precision_eigenvectors_keep_double_precision_phases(self) -> None:
        rng = np.random.default_rng(622)
        for dtype in (np.float32, np.complex64):
            data = CDOEstimateData(dimension=4, num_times=3, initial_state_index=1)
            times = np.array([0.0, 1e5, 3e6])
            times.flags.writeable = False
            object.__setattr__(data, "times", times)
            prepared_data(data)
            matrix = rng.normal(size=(4, 4)) + (
                1j * rng.normal(size=(4, 4)) if dtype == np.complex64 else 0
            )
            vectors = np.asfortranarray(np.linalg.qr(matrix)[0], dtype=dtype)
            levels = np.array([-1.3, -0.2, 0.7, 1.1], dtype=np.float32)
            data.accumulate_eigensystem(levels, vectors)
            expected = vectors.astype(complex) @ (
                vectors[1, :, None].conj().astype(complex)
                * np.exp(-1j * np.outer(levels.astype(float), times))
            )
            np.testing.assert_allclose(data.populations, abs(expected) ** 2, atol=3e-7)

    def test_unfoldings_and_gse_phases_use_same_eigenvectors(self) -> None:
        for ensemble_type in (GOE, GUE, GSE):
            ensemble = ensemble_type(
                num_majoranas=6, max_spectral_polynomial_degree=2, seed=692
            )
            control = attrs.evolve(ensemble)
            observed = []
            samples = [
                (levels.copy(), vectors.copy())
                for levels, vectors in control.eigsys_stream(
                    indices=(1, 2), observe=observed.append
                )
            ]
            simulation = CDOEstimateSimulation(
                ensemble=ensemble,
                realizs=2,
                spectral_reference=reference_for(ensemble),
                initial_state_index=1,
                coherence_indices=((0, 1),),
                evolution_dtype="complex128",
            )
            with patch(
                "rmtpy.simulations.cdo_estimate.cdo_estimate_simulation.EvolutionWorkspace",
                wraps=EvolutionWorkspace,
            ) as allocate:
                simulation.execute()
            self.assertEqual(allocate.call_count, 1)
            cdfs = TruncatedPolynomialCDFFactory(
                density=ensemble.spectral_density, degrees=(1, 2)
            )
            expected = [[] for _ in tuple(simulation)]
            for levels, vectors in samples:
                coefficients = ensemble.spectral_density.compute_variate_coeffs(levels)
                variants = [
                    levels,
                    unfold_values(
                        levels, cdf=ensemble.spectral_density.weight_cdf, dimension=4
                    ),
                ]
                variants.extend(
                    unfold_values(levels, cdf=cdf, dimension=4)
                    for cdf in cdfs.build_interpolators_from_coeffs(coefficients)
                )
                for index, (values, data) in enumerate(
                    zip(variants, tuple(simulation), strict=True)
                ):
                    amplitudes = vectors @ (
                        vectors[1, :, None].conj()
                        * np.exp(
                            -1j
                            * np.outer(
                                values,
                                data.times / ensemble.eigval_degeneracy,
                            )
                        )
                    )
                    expected[index].append(amplitudes)
            for samples_for_variant, data in zip(
                expected, tuple(simulation), strict=True
            ):
                values = np.asarray(samples_for_variant)
                np.testing.assert_allclose(
                    data.populations,
                    (abs(values) ** 2).mean(axis=0),
                    atol=2e-14,
                )
                np.testing.assert_allclose(
                    data.coherences[0],
                    (values[:, 0] * values[:, 1].conj()).mean(axis=0),
                    atol=2e-14,
                )
                np.testing.assert_allclose(
                    data.survival_probability,
                    data.populations[1],
                    atol=2e-15,
                )
            assert_observed_draws(self, simulation, observed)

    def test_workspace_is_bounded_and_blas_inputs_keep_native_dtype(self) -> None:
        rng = np.random.default_rng(531)
        for dtype in (np.float32, np.float64, np.complex64, np.complex128):
            data = CDOEstimateData(dimension=8, num_times=13, time_chunk_size=13)
            prepared_data(data)
            vectors = rng.normal(size=(8, 8))
            if np.issubdtype(dtype, np.complexfloating):
                vectors = vectors + 1j * rng.normal(size=(8, 8))
            vectors = np.asfortranarray(np.linalg.qr(vectors)[0], dtype=dtype)
            allocated = []
            products = []
            empty, matmul = np.empty, np.matmul

            def record_empty(*args, empty=empty, allocated=allocated, **kwargs):
                array = empty(*args, **kwargs)
                allocated.append(array)
                return array

            def record_matmul(
                first, second, vectors=vectors, products=products, matmul=matmul, **kwargs
            ):
                self.assertIs(first, vectors)
                self.assertEqual(first.dtype, second.dtype)
                products.append(second.shape)
                return matmul(first, second, **kwargs)

            with (
                patch(
                    "rmtpy.simulations.cdo_estimate.cdo_estimate.cdo_estimate_data.EVOLUTION_WORKSPACE_BYTES",
                    4096,
                ),
                patch(
                    "rmtpy.simulations.cdo_estimate.cdo_estimate.cdo_estimate_data.np.empty",
                    side_effect=record_empty,
                ),
                patch(
                    "rmtpy.simulations.cdo_estimate.cdo_estimate.cdo_estimate_data.np.matmul",
                    side_effect=record_matmul,
                ),
            ):
                data.accumulate_eigensystem(np.linspace(-1, 1, 8), vectors)
            self.assertLessEqual(sum(array.nbytes for array in allocated), 4096)
            self.assertTrue(all(shape[1] < data.num_times for shape in products))
            self.assertGreater(len(products), 1)


class CDOPersistenceTests(unittest.TestCase):
    def test_round_trip_without_reference_or_sampling_and_empty_coherences(self) -> None:
        for pairs in ((), ((0, 1), (1, 0), (0, 1))):
            ensemble = build_ensemble(max_degree=1)
            simulation = CDOEstimateSimulation(
                ensemble=ensemble,
                realizs=3,
                spectral_reference=reference_for(ensemble),
                initial_state_index=1,
                coherence_indices=pairs,
            )
            simulation.execute()
            with tempfile.TemporaryDirectory() as root:
                directory = simulation.save(root)
                with (
                    no_sampling(),
                    patch(
                        "rmtpy.simulations.cdo_estimate.cdo_estimate_simulation.load_spectral_reference",
                        side_effect=AssertionError("reference read"),
                    ),
                ):
                    restored = CDOEstimateSimulation.load(directory)
                    generic = Simulation.load(directory)
                self.assertIsInstance(generic, CDOEstimateSimulation)
                self.assertEqual(restored.coherence_indices, pairs)
                for first, second in zip(simulation, restored, strict=True):
                    assert_data_equal(self, first, second)
                self.assertFalse(restored.raw_data.form_factors.flags.writeable)

    def test_unequal_aggregation_matches_pooled_samples(self) -> None:
        ensemble = attrs.evolve(build_ensemble(), seed=912)
        reference = reference_for(ensemble)
        with tempfile.TemporaryDirectory() as root:
            for job, indices in enumerate(((1, 2), (3, 4, 5))):
                simulation = CDOEstimateSimulation(
                    ensemble=ensemble,
                    realizs=len(indices),
                    indices=indices,
                    spectral_reference=reference,
                    initial_state_index=1,
                    coherence_indices=((0, 1), (1, 0)),
                )
                simulation.execute()
                simulation.save(Path(root) / f"job_{job}_outputs")
            with no_sampling():
                aggregate = CDOEstimateSimulation.aggregate(root)
            pooled = CDOEstimateSimulation(
                ensemble=attrs.evolve(ensemble, seed=912),
                realizs=5,
                spectral_reference=reference,
                initial_state_index=1,
                coherence_indices=((0, 1), (1, 0)),
            )
            pooled.execute()
            self.assertEqual(aggregate.realizs, 5)
            for first, second in zip(aggregate, pooled, strict=True):
                for name in (
                    "populations",
                    "coherences",
                    "survival_probability",
                    "survival_cross_products",
                    "survival_probability_standard_error",
                    "population_cross_products",
                    "purity",
                    "von_neumann_entropy",
                    "mean_state_trace_distance",
                ):
                    np.testing.assert_allclose(
                        getattr(first, name),
                        getattr(second, name),
                        atol=2e-12,
                        equal_nan=True,
                    )

    def test_incompatible_contributions_are_rejected(self) -> None:
        data = CDOEstimateData(dimension=2, num_times=3, coherence_indices=((0, 1),))
        for change in (
            {"initial_state_index": 1},
            {"coherence_indices": ((1, 0),)},
            {"scale": 1.0},
        ):
            with self.assertRaises(ValueError):
                data.validate_contribution(attrs.evolve(data, **change))
        prepared_data(data)
        other = deepcopy(data)
        factors = other.form_factors.copy()
        factors[0, 0] += 0.1
        object.__setattr__(other, "form_factors", factors)
        with self.assertRaises(ValueError):
            data.validate_contribution(other)


class CDOReferenceTests(unittest.TestCase):
    def test_identity_evolution_is_normalized_for_every_spectral_source(self) -> None:
        for ensemble_type in (GOE, GUE, GSE, Poisson):
            ensemble = ensemble_type(
                seed=123, num_majoranas=6, max_spectral_polynomial_degree=0
            )
            data = FormFactorsData(
                dimension=ensemble.dimension,
                degeneracy=ensemble.eigval_degeneracy,
                num_times=3,
                file_name="identity",
            )
            # H=0 gives U=I at every sampled time, including the t=0 limit.
            for _ in range(2):
                data.compute_moment_contributions(np.zeros(ensemble.dimension))
            data.compute_statistics()
            original = data.form_factor.copy()
            reference = reference_for(ensemble)
            reference.form_factors[("raw", None)] = data
            state = CDOEstimateData(
                dimension=ensemble.dimension,
                degeneracy=ensemble.eigval_degeneracy,
                num_times=3,
            )
            curve = prepare_cdo_form_factors(
                state, reference, spectral_radius=ensemble.spectral_radius
            )[0]
            k, error = curve.form_factor, curve.standard_error
            np.testing.assert_allclose(original, 1 / ensemble.eigval_degeneracy)
            np.testing.assert_allclose(k, 1.0, atol=3e-16)
            np.testing.assert_array_equal(error, np.zeros(3))
            alpha = cdo_depolarization_parameter(
                dimension=ensemble.dimension,
                dyson_index=ensemble.dyson_index,
                cdo_form_factor=k,
            )
            np.testing.assert_allclose(alpha, 0.0, atol=3e-16)
            for function in CDO_FUNCTIONS.values():
                values = function(
                    dimension=ensemble.dimension,
                    dyson_index=ensemble.dyson_index,
                    survival_prob=np.ones(3),
                    cdo_form_factor=k,
                )
                np.testing.assert_allclose(values, 0.0, atol=3e-16)
            np.testing.assert_array_equal(data.form_factor, original)

    def test_only_input_reference_is_needed_for_every_variant(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            ensemble = chosen_ensemble()
            directory = save_spectral(Path(root), ensemble)
            with no_sampling():
                reference = load_spectral_reference(directory=root, ensemble=ensemble)
            self.assertEqual(reference.directory, directory.resolve())
            self.assertEqual(reference.label, r"$\mathrm{SYK}_{q=4}$")
            self.assertEqual(
                set(reference.form_factors),
                {("raw", None), ("weight", None), ("variate", 1), ("variate", 2)},
            )
            with (
                patch(
                    "rmtpy.simulations.cdo_estimate.spectral_form_factors_references.load_spectral_reference",
                    wraps=load_spectral_reference,
                ) as discover,
                patch.object(
                    SpectralStatisticsSimulation,
                    "load",
                    wraps=SpectralStatisticsSimulation.load,
                ) as load,
            ):
                simulation = CDOEstimateSimulation(
                    spectral_reference=root, ensemble=ensemble, realizs=1
                )
            discover.assert_called_once_with(directory=root, ensemble=ensemble)
            load.assert_called_once()
            for data in tuple(simulation):
                measured = reference.form_factors[
                    (data.unfolding, data.polynomial_degree)
                ]
                before = measured.form_factor.copy()
                curves = prepare_cdo_form_factors(
                    data, reference, spectral_radius=ensemble.spectral_radius
                )
                self.assertEqual(
                    tuple(curve.role for curve in curves),
                    ("ensemble", "GOE", "GUE", "GSE"),
                )
                self.assertEqual(
                    tuple(curve.dyson_index for curve in curves), (1, 1, 2, 4)
                )
                np.testing.assert_array_equal(
                    curves[0].form_factor, measured.degeneracy * measured.form_factor
                )
                np.testing.assert_array_equal(
                    curves[0].standard_error,
                    measured.degeneracy * measured.form_factor_standard_error,
                )
                for curve in curves[1:]:
                    self.assertIn("analytic", curve.label)
                    np.testing.assert_array_equal(curve.standard_error, 0)
                    np.testing.assert_allclose(
                        curve.form_factor,
                        wigner_dyson_sff(
                            data.times,
                            dimension=data.dimension,
                            dyson_index=curve.dyson_index,
                            spectral_radius=ensemble.spectral_radius
                            if data.unfolding == "raw"
                            else None,
                        ),
                    )
                np.testing.assert_array_equal(measured.form_factor, before)

    def test_selection_prioritizes_realizations_then_time_then_directory(self) -> None:
        source = attrs.evolve(chosen_ensemble(degree=0), dtype="complex64")
        with tempfile.TemporaryDirectory() as root:
            save_spectral(Path(root), chosen_ensemble())
            winner = None
            for seed, (name, count, day) in enumerate(
                (("a", 4, 1), ("b", 4, 2), ("z", 4, 2), ("latest", 3, 3)), start=51
            ):
                directory = save_spectral(
                    Path(root) / name,
                    attrs.evolve(source, seed=seed),
                    realizs=count,
                    completion_time=f"2026-10-0{day}T00:00:00.000000Z",
                )
                if name == "z":
                    winner = directory.resolve()
            assert winner is not None
            with (
                no_sampling(),
                self.assertLogs(
                    "rmtpy.simulations.cdo_estimate.spectral_form_factors_references",
                    level="INFO",
                ) as messages,
            ):
                reference = load_spectral_reference(
                    directory=root, ensemble=chosen_ensemble()
                )
            self.assertEqual(reference.directory, winner)
            self.assertEqual(reference.form_factors[("raw", None)].realizs, 4)
            self.assertEqual(
                set(reference.form_factors), {("raw", None), ("weight", None)}
            )
            self.assertTrue(any(str(winner) in message for message in messages.output))

    def test_unrelated_archives_are_not_loaded_or_used_to_limit_degrees(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            own_directory = save_spectral(Path(root), chosen_ensemble())
            for ensemble_type in (GOE, GUE, GSE, Poisson):
                unused_directory = save_spectral(
                    Path(root),
                    ensemble_type(
                        num_majoranas=8, seed=28, max_spectral_polynomial_degree=0
                    ),
                )
                (
                    unused_directory
                    / "spectral_form_factors"
                    / "spectral_form_factors_data.npz"
                ).unlink()
            with (
                no_sampling(),
                patch.object(
                    SpectralStatisticsSimulation,
                    "load",
                    wraps=SpectralStatisticsSimulation.load,
                ) as loading,
            ):
                reference = load_spectral_reference(
                    directory=root, ensemble=chosen_ensemble()
                )
            loading.assert_called_once_with(own_directory.resolve())
            self.assertEqual(
                set(reference.form_factors),
                {("raw", None), ("weight", None), ("variate", 1), ("variate", 2)},
            )

    def test_rejects_mismatched_and_incomplete_sources(self) -> None:
        for mismatch, value in (
            ("num_majoranas", 10),
            ("interaction_strength", 2.0),
            ("is_even_parity", False),
            ("incomplete", None),
            ("archive", None),
            ("manifest", None),
        ):
            with self.subTest(mismatch=mismatch), tempfile.TemporaryDirectory() as root:
                directory = save_spectral(Path(root), chosen_ensemble())
                path = directory / "manifest.json"
                manifest = json_mapping(path.read_text())
                parameters = manifest_section(manifest, "configuration", "parameters")
                if mismatch == "archive":
                    (
                        directory / "spectral_form_factors/spectral_form_factors_data.npz"
                    ).unlink()
                else:
                    if mismatch == "manifest":
                        del parameters["ensemble"]
                    elif mismatch == "incomplete":
                        manifest_section(manifest, "execution")["execution_state"] = (
                            "running"
                        )
                    else:
                        manifest_section(parameters, "ensemble", "parameters")[
                            mismatch
                        ] = value
                    path.write_text(json.dumps(manifest))
                with no_sampling(), self.assertRaises(ValueError):
                    load_spectral_reference(directory=root, ensemble=chosen_ensemble())
        with tempfile.TemporaryDirectory() as root, self.assertRaises(ValueError):
            load_spectral_reference(directory=root, ensemble=chosen_ensemble())

    def test_matching_classes_and_poisson_basis_flags(self) -> None:
        for kind in (GOE, GUE, GSE, Poisson):
            ensemble = kind(seed=123, num_majoranas=4, max_spectral_polynomial_degree=0)
            source = (
                attrs.evolve(ensemble, eigvec_ensemble_flag="GUE")
                if isinstance(ensemble, Poisson)
                else ensemble
            )
            with (
                self.subTest(ensemble=kind.__name__),
                tempfile.TemporaryDirectory() as root,
            ):
                directory = save_spectral(Path(root), source)
                with no_sampling():
                    reference = load_spectral_reference(directory=root, ensemble=ensemble)
                self.assertEqual(
                    (reference.label, reference.directory),
                    (kind.initialism, directory.resolve()),
                )
                simulation = CDOEstimateSimulation(
                    spectral_reference=root, ensemble=ensemble, realizs=1
                )
                curves = prepare_cdo_form_factors(
                    simulation.raw_data,
                    reference,
                    spectral_radius=ensemble.spectral_radius,
                )
                self.assertEqual(
                    tuple(curve.label for curve in curves),
                    (
                        kind.initialism,
                        "GOE (analytic)",
                        "GUE (analytic)",
                        "GSE (analytic)",
                    ),
                )
                self.assertEqual(curves[0].dyson_index, ensemble.dyson_index)

    def test_rejects_incompatible_spectral_variants(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            _ = save_spectral(Path(root), chosen_ensemble(degree=1))
            reference = load_spectral_reference(
                directory=root, ensemble=chosen_ensemble()
            )
            simulation = CDOEstimateSimulation(
                spectral_reference=root, ensemble=chosen_ensemble(), realizs=1
            )
            with self.assertRaisesRegex(ValueError, "missing"):
                _ = prepare_cdo_form_factors(
                    CDOEstimateData.create_unfolded(
                        ensemble=chosen_ensemble(),
                        unfolding="variate",
                        polynomial_degree=2,
                    ),
                    reference,
                    spectral_radius=simulation.ensemble.spectral_radius,
                )
            for data in (
                simulation.raw_data,
                simulation.wgt_unfolded_data,
            ):
                source = reference.form_factors[(data.unfolding, data.polynomial_degree)]
                for field, value in (
                    ("dimension", source.dimension + 1),
                    ("degeneracy", 2),
                    ("gaussian_window_width", 1.0),
                    ("statistics_computed", False),
                    ("form_factor", np.full(data.num_times, np.nan)),
                    ("form_factor_standard_error", np.full(data.num_times, -0.1)),
                ):
                    with self.subTest(unfolding=data.unfolding, field=field):
                        before = cast(object, getattr(source, field))
                        object.__setattr__(source, field, value)
                        try:
                            with self.assertRaises(ValueError):
                                _ = prepare_cdo_form_factors(
                                    data,
                                    reference,
                                    spectral_radius=simulation.ensemble.spectral_radius,
                                )
                        finally:
                            object.__setattr__(source, field, before)
                shifted = source.times.copy()
                shifted[100] *= 1.01
                before = source.times
                object.__setattr__(source, "times", shifted)
                with self.assertRaisesRegex(ValueError, "time grid"):
                    _ = prepare_cdo_form_factors(
                        data,
                        reference,
                        spectral_radius=simulation.ensemble.spectral_radius,
                    )
                object.__setattr__(source, "times", before)
