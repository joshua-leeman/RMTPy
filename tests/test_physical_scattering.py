"""Physical-Hamiltonian scattering controls independent of reaction-matrix evaluation."""

import copy
import tempfile
import unittest
from unittest.mock import patch

import attrs
import numpy as np

from rmtpy import api, contacts, solves
from rmtpy.compounds import CompoundEnsemble, PoissonCompoundEnsemble, SYKCompoundEnsemble
from rmtpy.density import DensityModel
from rmtpy.draws import component_digest
from rmtpy.ensembles import GOE, GSE, GUE, SYK, ManyBodyEnsemble, Poisson
from rmtpy.simulations import (
    ScatteringCorrelationsSimulation,
)
from rmtpy.simulations.unfolding import TruncatedPolynomialCDFFactory
from tests.support import (
    assert_data_equal,
    assert_observed_draws,
    no_references,
    no_sampling,
)
from tests.test_elastic_enhancement_factor import build as build_enhancement
from tests.test_transmission_measurement import experiment


def physical_compound(
    kind: type[ManyBodyEnsemble] = GUE,
    *,
    degree: int = 2,
    seed: int = 431,
):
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
    return compound


def transmission_plan(compound, factors=(0.4, 1.0)):
    return experiment(
        compound.ensemble,
        compound,
        energies=(-0.5, 0.0, 0.5),
        multipliers=factors,
        pairs=((0, 0, 0, 0),),
        columns=(3, 0),
    )


def physical_estimate(sample):
    with tempfile.TemporaryDirectory() as root:
        run = api.save(sample, store=root)
        result = api.estimate(
            run, statistic=dict(kind="transmission"), uncertainty="delete_draw"
        )
        return result.values


def direct_statistics(s):
    n = len(s)
    mean = s.mean(axis=0)
    variance = np.sum(abs(s - mean) ** 2, axis=0) / (n - 1)
    corrected = 1 - abs(mean) ** 2 + variance / n
    return dict(
        mean=mean,
        T=corrected,
        cov=variance[..., 0:1],
        escape=corrected.sum(axis=-1) / (2 * np.pi),
    )


def check_direct(sample, expected):
    actual = physical_estimate(sample)
    full = direct_statistics(expected)
    deletions = [
        direct_statistics(np.delete(expected, i, axis=0)) for i in range(len(expected))
    ]
    for name, value in full.items():
        if name == "mean":
            np.testing.assert_allclose(
                actual[name][..., :4], value, atol=2e-11, rtol=2e-9
            )
            continue
        np.testing.assert_allclose(actual[name][0], value, atol=2e-11, rtol=2e-9)
        error = np.std([row[name] for row in deletions], axis=0) * np.sqrt(
            len(expected) - 1
        )
        measured = actual[name + "_se"][0]
        if name == "cov":
            np.testing.assert_array_equal(measured[..., 1], 0)
            measured = measured[..., 0]
        np.testing.assert_allclose(measured, error, atol=2e-11, rtol=2e-9)


def check_draws(rows, observed):
    for row, source in zip(rows, observed, strict=True):
        assert row.index == source.index
        assert row.key_digest == component_digest(source.key)
        assert row.fingerprint == source.fingerprint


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
    coupling = multiplier * compound.contacts.matrix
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
        for kind in (GOE, GUE, GSE, SYK, Poisson):
            with self.subTest(family="transmission", kind=kind.__name__):
                compound = physical_compound(kind)
                plan = transmission_plan(compound)
                indices = range(1, 6)
                with (
                    patch.object(solves, "reactions", wraps=solves.reactions) as calls,
                    patch.object(
                        contacts, "project", wraps=contacts.project
                    ) as projected,
                    patch.object(
                        solves, "eigensystem", wraps=solves.eigensystem
                    ) as systems,
                ):
                    sample = api.sample(plan, indices=indices, workers=1)
                self.assertEqual(
                    (calls.call_count, projected.call_count, systems.call_count),
                    (5, 5, 5),
                )
                observed = []
                expected = []
                for call, (levels, vectors) in zip(
                    calls.call_args_list,
                    compound.ensemble.eigsys_stream(indices, observe=observed.append),
                    strict=True,
                ):
                    np.testing.assert_array_equal(call.args[0], levels)
                    np.testing.assert_array_equal(call.kwargs["energies"], plan.energies)
                    self.assertEqual(
                        call.kwargs["workspace"].resolvent.dtype,
                        compound.ensemble.real_dtype,
                    )
                    expected.append(
                        [
                            dense_scattering(
                                compound, levels, vectors, plan.energies, m
                            ).diagonal(axis1=1, axis2=2)
                            for m in plan.multipliers
                        ]
                    )
                check_draws(sample.rows, observed)
                check_direct(sample, np.asarray(expected))
            for absorption in (0.0, 0.35):
                with self.subTest(
                    family="correlation", kind=kind.__name__, absorption=absorption
                ):
                    baseline = build_correlation(
                        kind=kind, realizs=5, absorption=absorption
                    )
                    actual = attrs.evolve(baseline, compute_theory=False)
                    control = copy.deepcopy(actual)
                    control._prepare_sampling()
                    ensemble = actual.compound.ensemble
                    original = solves.reactions
                    records = []

                    def evaluate(
                        levels,
                        projected,
                        *,
                        energies,
                        workspace,
                        derivative,
                        records=records,
                        original=original,
                    ):
                        result = original(
                            levels,
                            projected,
                            energies=energies,
                            workspace=workspace,
                            derivative=derivative,
                        )
                        records.append(
                            (
                                energies.copy(),
                                levels.copy(),
                                workspace.resolvent.dtype,
                            )
                        )
                        return result

                    rotate = contacts.project
                    with (
                        patch.object(
                            type(ensemble),
                            "eigsys_stream",
                            autospec=True,
                            side_effect=type(ensemble).eigsys_stream,
                        ) as stream,
                        patch.object(
                            contacts,
                            "project",
                            autospec=True,
                            side_effect=rotate,
                        ) as rotations,
                        patch.object(
                            solves,
                            "reactions",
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
                            ensemble.complex_dtype if absorption else ensemble.real_dtype,
                        )
                        for multiplier in control.results:
                            matrices = dense_scattering(
                                control.compound,
                                levels,
                                vectors,
                                control.energies,
                                multiplier,
                            )
                            control._accumulate_scattering(
                                matrices[
                                    control.energy_routes[
                                        tuple(control.results).index(multiplier)
                                    ]
                                ],
                                control.results[multiplier].data,
                            )
                    assert_observed_draws(self, actual, observed)
                    for measured, independent in zip(actual, control, strict=True):
                        independent.compute_statistics()
                        for name in sampled:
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
        for builder in (physical_compound, build_correlation, build_enhancement):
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
                if builder is physical_compound:
                    plans = [
                        transmission_plan(builder(degree=degree)) for degree in (0, 4)
                    ]
                    self.assertEqual(plans[0], plans[1])
                    self.assertEqual(plans[0].coordinate, "raw")
                    a, b = [api.sample(p, indices=range(1, 6), workers=1) for p in plans]
                    np.testing.assert_array_equal(a.amplitudes, b.amplitudes)
                    second = physical_estimate(b)
                    for field, x in physical_estimate(a).items():
                        np.testing.assert_array_equal(x, second[field])
                    continue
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
                base = physical_compound(kind, degree=4)
                compound = attrs.evolve(
                    base, ensemble=attrs.evolve(base.ensemble, dtype=dtype)
                )
                plan = transmission_plan(compound, (1.0,))
                observed = []
                indices = range(1, 6)
                diagonals = [
                    s.diagonal(axis1=1, axis2=2).copy()
                    for s, _ in compound.scattering_matrix_stream(
                        energies=np.array(plan.energies),
                        indices=indices,
                        observe=observed.append,
                    )
                ]
                sample = api.sample(plan, indices=indices, workers=1)
                np.testing.assert_allclose(
                    physical_estimate(sample)["mean"][0, :, :4],
                    np.mean(diagonals, axis=0),
                    atol=2e-6 if dtype == "complex64" else 2e-12,
                )
                check_draws(sample.rows, observed)

    def test_save_load_and_unequal_job_aggregation(self):
        with tempfile.TemporaryDirectory() as root:
            source = []
            for count in (3, 5):
                plan = transmission_plan(physical_compound(seed=count), (1.0,))
                sample = api.sample(plan, indices=range(1, count + 1), workers=1)
                source.append(api.save(sample, store=root))
            with no_sampling(), no_references():
                restored = api.load(source[0].id, store=root)
                merged = api.save(api.pool(reversed(source)), store=root)
                np.testing.assert_array_equal(restored.amplitudes, source[0].amplitudes)
                expected = np.concatenate([r.amplitudes for r in source])
                self.assertEqual(len(merged.rows), 8)
                self.assertEqual(merged.plan.coordinate, "raw")
                np.testing.assert_array_equal(merged.amplitudes, expected)
                check_direct(merged, expected[..., :4])
