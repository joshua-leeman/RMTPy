import inspect
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import attrs
import numpy as np

from rmtpy.compounds import CompoundEnsemble, PoissonCompoundEnsemble, SYKCompoundEnsemble
from rmtpy.compounds._scattering import ReactionMatrixWorkspace
from rmtpy.ensembles import GOE, GSE, GUE, SYK, BdGC, BdGD, Poisson
from rmtpy.simulations import (
    ElasticEnhancementFactorSimulation,
    load_elastic_enhancement_factor_simulation,
    run_elastic_enhancement_factor_simulation,
)
from rmtpy.simulations.base_simulation import Simulation
from rmtpy.simulations.coupling_sweep import DEFAULT_COUPLING_MULTIPLIERS
from rmtpy.simulations.elastic_enhancement_factor import (
    DEFAULT_ELASTIC_ENHANCEMENT_COUPLING_MULTIPLIERS,
    ElasticEnhancementFactorData,
)
from slurm.configuration import ScientificSpec
from slurm.runtime import merge_production, prepare_workspace, run_production_rank
from tests.scattering_support import mock_references
from tests.support import assert_data_equal, assert_observed_draws, no_sampling
from tests.test_elastic_enhancement_factor_statistics import data_for

MODULE = (
    "rmtpy.simulations.elastic_enhancement_factor.elastic_enhancement_factor_simulation"
)


def build(
    *,
    degree: int = 1,
    realizs: int = 5,
    seed: int = 42,
    kind: type[GOE] | type[GUE] | type[GSE] = GOE,
) -> ElasticEnhancementFactorSimulation:
    return ElasticEnhancementFactorSimulation(
        compound=CompoundEnsemble(
            num_free_complex_fermions=1,
            ensemble=kind(
                num_majoranas=8, max_spectral_polynomial_degree=degree, seed=seed
            ),
            couplings=[0.7, 1.2, 0.9, 1.5],
            symmetry_preserving_contacts=False,
        ),
        realizs=realizs,
        coupling_multipliers=(0.2, 1.0, 3.0),
        channel_pairs=((0, 1), (2, 3), (1, 0)),
        jackknife_blocks=4,
        ericson_t=np.linspace(0, 4, 5),
        theory_coupling_multipliers=np.array([0.2, 1.0, 3.0]),
        theory_inner_order=8,
    )


class EnhancementSimulationTests(unittest.TestCase):
    def test_shared_sampling_and_direct_resolvents_at_zero(self):
        for kind in (GOE, GUE, GSE):
            with self.subTest(kind=kind):
                actual, expected = build(degree=2, kind=kind), build(degree=2, kind=kind)
                ensemble = actual.compound.ensemble
                stream = type(ensemble).eigsys_stream
                rotate = CompoundEnsemble._rotate_coupling_matrix_by_eigvecs
                evaluate = ReactionMatrixWorkspace.evaluate
                accumulate = ElasticEnhancementFactorData.accumulate_realization
                records, energies = {}, []

                def record(data, matrices, records=records, accumulate=accumulate):
                    sweep = np.array([matrix.copy() for matrix in matrices])
                    records.setdefault(
                        (data.unfolding, data.polynomial_degree), []
                    ).append(sweep)
                    accumulate(data, iter(sweep))

                def reaction(
                    workspace, coordinates, *args, energies=energies, evaluate=evaluate
                ):
                    energies.append(coordinates.copy())
                    return evaluate(workspace, coordinates, *args)

                with (
                    mock_references(),
                    patch.object(
                        type(ensemble), "eigsys_stream", autospec=True, side_effect=stream
                    ) as samples,
                    patch.object(
                        CompoundEnsemble,
                        "_rotate_coupling_matrix_by_eigvecs",
                        autospec=True,
                        side_effect=rotate,
                    ) as rotations,
                    patch.object(
                        ReactionMatrixWorkspace,
                        "evaluate",
                        autospec=True,
                        side_effect=reaction,
                    ) as reactions,
                    patch.object(
                        ElasticEnhancementFactorData,
                        "accumulate_realization",
                        autospec=True,
                        side_effect=record,
                    ),
                ):
                    actual.execute()
                self.assertEqual(samples.call_count, 1)
                self.assertEqual(rotations.call_count, actual.realizs)
                self.assertEqual(reactions.call_count, actual.realizs)
                np.testing.assert_array_equal(energies, np.zeros((actual.realizs, 1)))
                dimension = ensemble.dimension
                observed = []
                for realization, (levels, vectors) in enumerate(
                    expected.compound.ensemble.eigsys_stream(
                        expected.indices, observe=observed.append
                    )
                ):
                    hamiltonian = (vectors * levels[None, :]) @ vectors.conj().T
                    for index, multiplier in enumerate(expected.coupling_multipliers):
                        v = np.zeros((dimension, 4), complex)
                        v[:4] = np.diag(expected.compound.couplings * multiplier)
                        direct = np.eye(4) - 1j * v.conj().T @ np.linalg.solve(
                            -hamiltonian + 0.5j * v @ v.conj().T, v
                        )
                        np.testing.assert_allclose(
                            records[("raw", None)][realization][index],
                            direct,
                            atol=4e-12,
                            rtol=4e-12,
                        )
                for data in actual:
                    offline = data_for(
                        np.array(records[(data.unfolding, data.polynomial_degree)])
                    )
                    np.testing.assert_allclose(
                        data.enhancement_factor, offline.enhancement_factor, rtol=1e-13
                    )
                    np.testing.assert_allclose(
                        data.transmission_coefficients,
                        offline.transmission_coefficients,
                        atol=1e-15,
                    )
                    self.assertEqual(data.realizs, actual.realizs)
                assert_observed_draws(self, actual, observed)

    def test_normalization_is_local_preserves_profiles_and_is_idempotent(self):
        for profile in (
            0.7,
            [0, 1, 2, 4],
            [0.7, 1.2, 0.9, 1.5],
            [1e300, 2e300, 3e300, 4e300],
        ):
            compound = CompoundEnsemble(
                num_free_complex_fermions=1,
                ensemble=GOE(num_majoranas=8, seed=7, max_spectral_polynomial_degree=0),
                couplings=profile,
            )
            original = compound.couplings.copy()
            writable = compound.couplings.flags.writeable
            simulation = ElasticEnhancementFactorSimulation(compound=compound, realizs=1)
            target = np.sqrt(compound.ensemble.spectral_radius)
            self.assertAlmostEqual(np.mean(simulation.compound.couplings), target)
            np.testing.assert_array_equal(compound.couplings, original)
            self.assertEqual(compound.couplings.flags.writeable, writable)
            self.assertFalse(
                np.shares_memory(compound.couplings, simulation.compound.couplings)
            )
            np.testing.assert_allclose(
                simulation.compound.couplings / np.max(simulation.compound.couplings),
                original / np.max(original),
            )
            np.testing.assert_array_equal(
                simulation.compound.couplings == 0, original == 0
            )
            rebuilt = simulation.manifest.create_simulation()
            assert isinstance(rebuilt, ElasticEnhancementFactorSimulation)
            np.testing.assert_array_equal(
                rebuilt.compound.couplings, simulation.compound.couplings
            )
            self.assertEqual(
                rebuilt.manifest.configuration, simulation.manifest.configuration
            )
            np.testing.assert_allclose(
                simulation.coupling_alphas,
                np.log10(
                    np.mean(simulation.compound.couplings**2)
                    / compound.ensemble.spectral_radius
                )
                + 2 * np.log10(simulation.coupling_multipliers),
                atol=1e-15,
            )
        self.assertEqual(DEFAULT_COUPLING_MULTIPLIERS, (0.1, 1.0, 10.0))
        self.assertGreater(build().compound.coupling_alpha, 0)
        with self.assertRaisesRegex(ValueError, "all-zero"):
            attrs.evolve(
                build(), compound=attrs.evolve(build().compound, couplings=[0, 0, 0, 0])
            )

    def test_default_grid_factories_and_one_sweep_archive(self):
        simulation = ElasticEnhancementFactorSimulation(
            compound=build().compound, realizs=2
        )
        grid = simulation.coupling_multipliers
        self.assertEqual(len(grid), len(DEFAULT_ELASTIC_ENHANCEMENT_COUPLING_MULTIPLIERS))
        self.assertEqual((grid[0], grid[-1]), (0.1, 10.0))
        self.assertEqual(np.count_nonzero(grid == 1), 1)
        np.testing.assert_array_equal(
            grid, DEFAULT_ELASTIC_ENHANCEMENT_COUPLING_MULTIPLIERS
        )
        np.testing.assert_array_equal(
            inspect.signature(run_elastic_enhancement_factor_simulation)
            .parameters["coupling_multipliers"]
            .default,
            grid,
        )
        self.assertIs(type(simulation).__bases__[0], Simulation)
        self.assertFalse(hasattr(simulation, "results"))
        for points in ([1.0], [0.01, 0.1, 1, 5, 10]):
            with tempfile.TemporaryDirectory() as root:
                run = attrs.evolve(
                    build(degree=2, realizs=3),
                    coupling_multipliers=points,
                    theory_coupling_multipliers=np.array(points),
                )
                run.execute()
                destination = run.save(root)
                archives = tuple(destination.rglob("*_data.npz"))
                self.assertEqual(len(archives), 1)
                self.assertTrue(
                    (destination / "elastic_enhancement_factor/plot_theory.npz").is_file()
                )
                self.assertFalse(
                    any(
                        part.startswith("alpha_")
                        for path in archives
                        for part in path.relative_to(destination).parts
                    )
                )
                for data in run:
                    self.assertEqual(data.enhancement_factor.shape, (len(points), 3))
                    self.assertEqual(data.elastic_variance.shape, (len(points), 3, 2))
                    theory_shape = (2, len(data.theory_coupling_multipliers), 3, 2)
                    self.assertEqual(data.theory_elastic_variance.shape, theory_shape)
                    self.assertEqual(data.theory_elastic_outer_error.shape, theory_shape)
                    self.assertEqual(np.shape(data.theory_elastic_messages), theory_shape)
                    self.assertEqual(data.total_transmission.shape, (len(points),))
                    self.assertEqual(data.ericson_enhancement.shape, (2, 5))
                    self.assertEqual(data.realizs, 3)
                    self.assertFalse(hasattr(data, "energy"))
                    self.assertEqual(data.output_subdirectory, "")

    def test_supported_compounds_and_reference_selection(self):
        compounds = [
            *(
                CompoundEnsemble(
                    num_free_complex_fermions=1,
                    ensemble=kind(
                        num_majoranas=8, seed=1, max_spectral_polynomial_degree=0
                    ),
                )
                for kind in (GOE, GUE, GSE, BdGC, BdGD)
            ),
            PoissonCompoundEnsemble(
                num_free_complex_fermions=1,
                ensemble=Poisson(
                    num_majoranas=8, seed=1, max_spectral_polynomial_degree=0
                ),
            ),
            SYKCompoundEnsemble(
                num_free_complex_fermions=1,
                ensemble=SYK(
                    num_majoranas=12,
                    q=4,
                    is_even_parity=False,
                    seed=1,
                    max_spectral_polynomial_degree=0,
                ),
                couplings=0.7,
            ),
        ]
        for compound in compounds:
            with self.subTest(ensemble=type(compound.ensemble)), mock_references():
                simulation = ElasticEnhancementFactorSimulation(
                    compound=compound,
                    realizs=4,
                    coupling_multipliers=1.0,
                    ericson_t=np.array([0.0, 1.0]),
                )
                simulation.execute()
                self.assertAlmostEqual(
                    np.mean(simulation.compound.couplings),
                    np.sqrt(compound.ensemble.spectral_radius),
                )
                betas = (4,) if compound.ensemble.dyson_index == 4 else (1, 2)
                for data in simulation:
                    self.assertEqual(data.ericson_dyson_indices, betas)
                    self.assertEqual(data.ericson_enhancement.shape, (len(betas), 2))
                    self.assertTrue(np.all(np.isfinite(data.mean_s)))
                    self.assertEqual(data.realizs, 4)

    def test_storage_grid_independence_zero_channel_and_invalid_inputs(self):
        sizes = []
        for count in (2, 19):
            simulation = build(realizs=count)
            simulation.execute()
            sizes.append(
                sum(
                    getattr(data, field.name).nbytes
                    for data in simulation
                    for field in attrs.fields(type(data))
                    if isinstance(getattr(data, field.name), np.ndarray)
                )
            )
        self.assertEqual(*sizes)
        first, second = build(), attrs.evolve(build(), ericson_t=np.linspace(0, 4, 17))
        first.execute()
        second.execute()
        for a, b in zip(first, second, strict=True):
            np.testing.assert_array_equal(a.enhancement_factor, b.enhancement_factor)
            np.testing.assert_array_equal(a.mean_s, b.mean_s)
        zero = attrs.evolve(
            build(), compound=attrs.evolve(first.compound, couplings=[0, 1, 1, 1])
        )
        zero.execute()
        np.testing.assert_array_equal(zero.data.transmission_coefficients[:, 0], 0)
        self.assertTrue(np.all(np.isnan(zero.data.enhancement_factor[:, 0])))
        self.assertNotIn(
            "absorption", inspect.signature(ElasticEnhancementFactorSimulation).parameters
        )
        self.assertNotIn(
            "center_energy",
            inspect.signature(run_elastic_enhancement_factor_simulation).parameters,
        )
        for kwargs in (
            {"absorption": 0},
            {"center_energy": 0},
            {"channel_pairs": ()},
            {"channel_pairs": ((0, 99),)},
            {"jackknife_blocks": 2},
            {"ericson_t": [0, 0]},
            {"ericson_t": [-1, 1]},
            {"theory_atol": -1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises((ValueError, TypeError)):
                attrs.evolve(build(), **kwargs)
        with self.assertRaisesRegex(ValueError, "share parity"):
            ElasticEnhancementFactorSimulation(
                compound=SYKCompoundEnsemble(
                    ensemble=SYK(seed=123, num_majoranas=8, q=4),
                    num_free_complex_fermions=1,
                ),
                realizs=1,
            )
        canonical = ElasticEnhancementFactorSimulation(
            compound=SYKCompoundEnsemble(
                num_free_complex_fermions=1,
                ensemble=SYK(seed=123, num_majoranas=12, q=4, is_even_parity=False),
                couplings=[0.5, 1, 1, 1, 1, 1],
                symmetry_preserving_contacts=False,
            ),
            realizs=1,
        )
        np.testing.assert_allclose(
            canonical.compound.couplings / canonical.compound.couplings[1],
            [0.5, 1, 1, 1, 1, 1],
        )

    def test_run_load_and_unequal_job_aggregation(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            runs = []
            for job, count in enumerate((5, 9)):
                template = build(degree=1, realizs=count, seed=42 + job)
                simulation = run_elastic_enhancement_factor_simulation(
                    compound=template.compound,
                    realizs=count,
                    channel_pairs=template.channel_pairs,
                    coupling_multipliers=template.coupling_multipliers,
                    jackknife_blocks=4,
                    ericson_t=template.ericson_t,
                    theory_coupling_multipliers=template.theory_coupling_multipliers,
                    theory_inner_order=8,
                    directory=directory / f"job_{job}_outputs",
                )
                runs.append(simulation)
            with (
                no_sampling(),
                patch(
                    MODULE + ".elastic_enhancement_reference",
                    side_effect=AssertionError("Unexpected integration"),
                ),
            ):
                manifest = next((directory / "job_0_outputs").rglob("manifest.json"))
                loaded = load_elastic_enhancement_factor_simulation(
                    directory=manifest.parent
                )
            np.testing.assert_array_equal(
                loaded.compound.couplings, runs[0].compound.couplings
            )
            for a, b in zip(runs[0], loaded, strict=True):
                assert_data_equal(self, a, b)
            pooled = ElasticEnhancementFactorSimulation.aggregate(directory)
            self.assertEqual(pooled.realizs, 14)
            for index, combined in enumerate(pooled):
                first, second = tuple(runs[0])[index], tuple(runs[1])[index]
                mean = (5 * first.mean_s + 9 * second.mean_s) / 14
                np.testing.assert_allclose(combined.mean_s, mean, atol=3e-16)
                np.testing.assert_allclose(
                    combined.total_transmission_plugin,
                    np.sum(1 - np.abs(mean) ** 2, axis=-1),
                )
                explicit_data = attrs.evolve(first)
                explicit_data.add_data_contribution(second)
                explicit_data.compute_statistics()
                np.testing.assert_allclose(
                    combined.enhancement_factor, explicit_data.enhancement_factor
                )
            path = pooled.save(directory / "pooled")
            loaded_pool = ElasticEnhancementFactorSimulation.load(path)
            for a, b in zip(pooled, loaded_pool, strict=True):
                assert_data_equal(self, a, b)


class EnhancementSlurmTests(unittest.TestCase):
    def spec(self, directory, **arguments):
        return ScientificSpec.create(
            simulation="elastic-enhancement-factor",
            ensemble={"name": "GOE", "N": 8, "max_degree": 0, "seed": 123},
            compound={"Nf": 1, "v": 0.7},
            simulation_arguments={
                "coupling_multipliers": [0.2, 1],
                "channel_pairs": [[0, 1]],
                "ericson_t": [0, 1, 4],
                "theory_coupling_multipliers": [0.2, 1],
                "theory_inner_order": 8,
                **arguments,
            },
            realizs=6,
            tasks=2,
            directory=directory,
            plot=False,
        )

    def test_spec_round_trip_and_production_aggregation(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            spec = self.spec(directory / "results")
            restored = ScientificSpec.from_dict(
                json.loads(json.dumps(attrs.asdict(spec)))
            )
            instance = restored.create_simulation()
            self.assertIsInstance(instance, ElasticEnhancementFactorSimulation)
            assert isinstance(instance, ElasticEnhancementFactorSimulation)
            self.assertEqual(instance.data.enhancement_factor.shape, (2, 1))
            workspace = prepare_workspace(directory / "workspace", restored)
            for rank in (1, 0):
                with patch.dict(os.environ, SLURM_PROCID=str(rank), SLURM_NTASKS="2"):
                    run_production_rank(workspace)
            loaded = ElasticEnhancementFactorSimulation.load(merge_production(workspace))
            self.assertEqual(loaded.realizs, 6)
            self.assertEqual(len(tuple(loaded)), 1)
            self.assertEqual(loaded.data.enhancement_factor.shape, (2, 1))
            self.assertEqual(loaded.data.elastic_variance.shape, (2, 1, 2))
            self.assertEqual(loaded.data.theory_elastic_variance.shape[-2:], (1, 2))
            self.assertEqual(np.sum(loaded.data.group_counts), 6)

    def test_unsupported_energy_and_absorption_arguments_are_rejected(self):
        for arguments in ({"absorption": 0}, {"center_energy": 0}, {"energies": [0]}):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                self.spec("unused", **arguments)
