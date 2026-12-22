"""Physical-Hamiltonian scattering controls independent of reaction-matrix evaluation."""

import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import attrs
import numpy as np

from rmtpy.compounds import CompoundEnsemble, PoissonCompoundEnsemble, SYKCompoundEnsemble
from rmtpy.compounds._scattering import ReactionMatrixWorkspace
from rmtpy.density import DensityModel
from rmtpy.ensembles import GOE, GSE, GUE, SYK, ManyBodyEnsemble, Poisson
from rmtpy.simulations import (
    ScatteringCorrelationsSimulation,
    TransmissionCoefficientsSimulation,
)
from rmtpy.simulations.transmission_coefficients.weisskopf_estimate import (
    WeisskopfEstimateData,
)
from rmtpy.simulations.unfolding import TruncatedPolynomialCDFFactory
from tests.support import (
    assert_data_equal,
    assert_observed_draws,
    no_references,
    no_sampling,
)
from tests.test_elastic_enhancement_factor import build as build_enhancement


def build_transmission(
    kind: type[ManyBodyEnsemble] = GUE,
    *,
    realizs: int = 5,
    degree: int = 2,
    factors: tuple[float, ...] = (0.4, 1.0),
    seed: int = 431,
) -> TransmissionCoefficientsSimulation:
    ensemble = (
        SYK(
            num_majoranas=8,
            seed=seed,
            max_spectral_polynomial_degree=degree,
            q=4,
            is_even_parity=False,
        )
        if kind is SYK
        else kind(num_majoranas=8, seed=seed, max_spectral_polynomial_degree=degree)
    )
    cls = (
        SYKCompoundEnsemble
        if kind is SYK
        else PoissonCompoundEnsemble
        if kind is Poisson
        else CompoundEnsemble
    )
    compound = cls(
        ensemble=ensemble, num_free_complex_fermions=1, couplings=[0.7, 0.7, 1.1, 1.1]
    )
    return TransmissionCoefficientsSimulation(
        correlation_indices=((0, 0, 0, 0),),
        compound=compound,
        channel_indices=(3, 0),
        realizs=realizs,
        coupling_multipliers=factors,
    )


def build_correlation(
    *,
    kind: type[ManyBodyEnsemble] = GOE,
    degree: int = 2,
    realizs: int = 7,
    seed: int = 25,
    absorption: float = 0.35,
    factors: tuple[float, ...] = (0.4, 1.0),
) -> ScatteringCorrelationsSimulation:
    couplings = np.array([0.7, 1.2, 0.9, 1.5])
    if kind is SYK:
        ensemble = SYK(
            num_majoranas=8,
            seed=seed,
            max_spectral_polynomial_degree=degree,
            q=4,
            is_even_parity=False,
        )
        compound = SYKCompoundEnsemble(
            num_free_complex_fermions=1, ensemble=ensemble, couplings=couplings
        )
    else:
        ensemble = kind(num_majoranas=8, seed=seed, max_spectral_polynomial_degree=degree)
        cls = PoissonCompoundEnsemble if kind is Poisson else CompoundEnsemble
        compound = cls(
            ensemble=ensemble,
            num_free_complex_fermions=1,
            couplings=couplings,
            symmetry_preserving_contacts=False,
        )
    return ScatteringCorrelationsSimulation(
        compound=compound,
        coupling_multipliers=factors,
        realizs=realizs,
        correlation_indices=((0, 0, 0, 0), (0, 1, 0, 1), (0, 0, 1, 1)),
        inelastic_indices=((0, 1), (0, 2)),
        epsilon_over_gamma_w=np.array([0.0, 0.23, 0.47, 0.8, 1.0]),
        theory_epsilon_over_gamma_w=np.linspace(0, 1, 7),
        center_energy=0.1 * ensemble.spectral_radius,
        absorption=absorption,
        jackknife_blocks=3,
        theory_inner_order=8,
    )


def dense_scattering(compound, levels, vectors, energies, multiplier):
    # Recover the physical channel matrix before the production rotation can overwrite vectors.
    rotated, _ = compound._rotate_coupling_matrix_by_eigvecs(vectors.copy())
    coupling = multiplier * (vectors @ rotated)
    hamiltonian = (vectors * levels) @ vectors.conj().T
    identity = np.eye(len(levels))
    return np.array(
        [
            np.eye(compound.num_open_channels)
            - 1j
            * coupling.conj().T
            @ np.linalg.solve(
                energy * identity - hamiltonian + 0.5j * coupling @ coupling.conj().T,
                coupling,
            )
            for energy in energies
        ]
    )


class PhysicalScatteringTests(unittest.TestCase):
    def test_dense_resolvents_observables_and_shared_sampling(self):
        sampled = (
            "mean_s",
            "transmission_coefficients",
            "connected_correlation",
            "real_standard_error",
            "imag_standard_error",
            "inelastic_correlation",
            "anomalous_correlation",
            "cross_section_correlation",
            "gaussian_cross_section",
            "non_gaussian_residual",
            "cross_section_standard_error",
            "non_gaussian_standard_error",
        )
        for family in ("transmission", "correlation"):
            for kind in (GOE, GUE, GSE, SYK, Poisson):
                absorptions = (0.0, 0.35) if family == "correlation" else (None,)
                for absorption in absorptions:
                    with self.subTest(
                        family=family, kind=kind.__name__, absorption=absorption
                    ):
                        baseline = (
                            build_transmission(kind=kind, realizs=5)
                            if absorption is None
                            else build_correlation(
                                kind=kind, realizs=5, absorption=absorption
                            )
                        )
                        actual = attrs.evolve(baseline, compute_theory=False)
                        control = copy.deepcopy(actual)
                        if isinstance(control, ScatteringCorrelationsSimulation):
                            control._prepare_sampling()
                        ensemble = actual.compound.ensemble
                        original = ReactionMatrixWorkspace.evaluate
                        records = []

                        def evaluate(
                            workspace,
                            energies,
                            levels,
                            *couplings,
                            records=records,
                            original=original,
                        ):
                            records.append(
                                (
                                    energies.copy(),
                                    levels.copy(),
                                    workspace.resolvent.dtype,
                                )
                            )
                            return original(workspace, energies, levels, *couplings)

                        rotation_cls = type(actual.compound)
                        rotate = rotation_cls._rotate_coupling_matrix_by_eigvecs
                        with (
                            patch.object(
                                type(ensemble),
                                "eigsys_stream",
                                autospec=True,
                                side_effect=type(ensemble).eigsys_stream,
                            ) as stream,
                            patch.object(
                                rotation_cls,
                                "_rotate_coupling_matrix_by_eigvecs",
                                autospec=True,
                                side_effect=rotate,
                            ) as rotations,
                            patch.object(
                                ReactionMatrixWorkspace,
                                "evaluate",
                                autospec=True,
                                side_effect=evaluate,
                            ),
                        ):
                            actual.execute()
                        self.assertEqual(stream.call_count, 1)
                        self.assertEqual(rotations.call_count, actual.realizs)
                        self.assertEqual(len(records), actual.realizs)
                        observed = []
                        for realization, (levels, vectors) in enumerate(
                            control.compound.ensemble.eigsys_stream(
                                control.indices, observe=observed.append
                            )
                        ):
                            np.testing.assert_array_equal(
                                records[realization][0], control.energies
                            )
                            np.testing.assert_array_equal(records[realization][1], levels)
                            self.assertEqual(
                                records[realization][2],
                                ensemble.complex_dtype
                                if absorption
                                else ensemble.real_dtype,
                            )
                            for multiplier in control.results:
                                matrices = dense_scattering(
                                    control.compound,
                                    levels,
                                    vectors,
                                    control.energies,
                                    multiplier,
                                )
                                if isinstance(control, ScatteringCorrelationsSimulation):
                                    control._accumulate_scattering(
                                        matrices[
                                            control.energy_routes[
                                                tuple(control.results).index(multiplier)
                                            ]
                                        ],
                                        control.results[multiplier].data,
                                    )
                                else:
                                    control._accumulate_scattering(
                                        matrices, control.results[multiplier]
                                    )
                        assert_observed_draws(self, actual, observed)
                        for measured, independent in zip(actual, control, strict=True):
                            independent.compute_statistics()
                            names = (
                                sampled
                                if family == "correlation"
                                else (
                                    "average_scattering_diagonal",
                                    "transmission_coefficients",
                                    "weisskopf_estimate",
                                    "weisskopf_estimate_standard_error",
                                )
                                if isinstance(measured, WeisskopfEstimateData)
                                else (
                                    "connected_correlation",
                                    "real_standard_error",
                                    "imag_standard_error",
                                )
                                if hasattr(measured, "connected_correlation")
                                else (
                                    "average_scattering_diagonal",
                                    "transmission_coefficients",
                                    "transmission_coefficients_standard_error",
                                )
                            )
                            for name in names:
                                # Exactly-real covariance projections can retain a sqrt(roundoff) floor.
                                atol = 5e-8 if name == "imag_standard_error" else 2e-11
                                np.testing.assert_allclose(
                                    getattr(measured, name),
                                    getattr(independent, name),
                                    atol=atol,
                                    rtol=2e-9,
                                    err_msg=name,
                                )

    def test_no_density_fits_or_cdfs_and_degree_independence(self):
        for builder in (build_transmission, build_correlation, build_enhancement):
            with (
                self.subTest(builder=builder.__name__),
                patch.object(
                    DensityModel,
                    "compute_variate_coeffs",
                    side_effect=AssertionError("Unexpected density fit"),
                ),
                patch.object(
                    DensityModel,
                    "weight_cdf",
                    side_effect=AssertionError("Unexpected CDF"),
                ),
                patch.object(
                    TruncatedPolynomialCDFFactory,
                    "build_interpolators_from_coeffs",
                    side_effect=AssertionError("Unexpected interpolator"),
                ),
            ):
                runs = [
                    attrs.evolve(builder(degree=degree), compute_theory=False)
                    for degree in (0, 4)
                ]
                for run in runs:
                    run.execute()
                    self.assertNotIn("unfolding_seconds", run.manifest.execution)
                    self.assertTrue(
                        all(
                            data.unfolding == "raw" and data.polynomial_degree is None
                            for data in run
                        )
                    )
                self.assertEqual(
                    runs[0].manifest.rng["sequences"], runs[1].manifest.rng["sequences"]
                )
                self.assertEqual(len(tuple(runs[0])), len(tuple(runs[1])))
                for left, right in zip(*runs, strict=True):
                    assert_data_equal(self, left, right)
                    for metadata in (
                        dict(unfolding="weight"),
                        dict(unfolding="variate", polynomial_degree=1),
                        dict(polynomial_degree=1),
                    ):
                        with self.assertRaises(ValueError):
                            attrs.evolve(left, **metadata)

    def test_physical_results_agree_with_compound_stream_and_precision(self):
        for dtype in ("complex64", "complex128"):
            for kind in (GUE, Poisson):
                actual = build_transmission(kind, degree=4, factors=(1.0,))
                actual = attrs.evolve(
                    actual,
                    compute_theory=False,
                    compound=attrs.evolve(
                        actual.compound,
                        ensemble=attrs.evolve(actual.compound.ensemble, dtype=dtype),
                    ),
                )
                control = copy.deepcopy(actual)
                observed = []
                diagonals = [
                    np.diagonal(s, axis1=1, axis2=2).copy()
                    for s, _ in control.compound.scattering_matrix_stream(
                        energies=control.energies,
                        indices=control.indices,
                        observe=observed.append,
                    )
                ]
                actual.execute()
                np.testing.assert_allclose(
                    actual.results[1.0].weisskopf_data.average_scattering_diagonal,
                    np.mean(diagonals, axis=0),
                    atol=2e-6 if dtype == "complex64" else 2e-12,
                )
                assert_observed_draws(self, actual, observed)

    def test_save_load_and_unequal_job_aggregation(self):
        with tempfile.TemporaryDirectory() as root:
            source, paths = [], []
            for count in (3, 5):
                run = attrs.evolve(
                    build_transmission(realizs=count, seed=count, factors=(1.0,)),
                    compute_theory=False,
                )
                run.execute()
                source.append(run)
                paths.append(run.save(Path(root) / f"job_{count}_outputs"))
            with no_sampling(), no_references():
                restored = TransmissionCoefficientsSimulation.load(paths[0])
                merged = TransmissionCoefficientsSimulation.aggregate(root)
            for original, loaded in zip(source[0], restored, strict=True):
                assert_data_equal(self, original, loaded)
            expected = copy.deepcopy(source[0].results[1.0].weisskopf_data)
            expected.add_data_contribution(source[1].results[1.0].weisskopf_data)
            expected.compute_statistics()
            measured = merged.results[1.0].weisskopf_data
            self.assertEqual(measured.realizs, 8)
            np.testing.assert_allclose(
                measured.weisskopf_estimate, expected.weisskopf_estimate
            )
            np.testing.assert_allclose(
                measured.weisskopf_estimate_standard_error,
                expected.weisskopf_estimate_standard_error,
            )
            aggregation = merged.manifest.execution["aggregation"]
            assert isinstance(aggregation, dict)
            self.assertEqual(aggregation["unfolding_policy"], "raw_only")
