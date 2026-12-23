import math
import operator
import shutil
import tempfile
import unittest
import warnings
from typing import cast
from unittest.mock import patch

import attrs
import numpy as np

from rmtpy import api, solves
from rmtpy.compounds import CompoundEnsemble, PoissonCompoundEnsemble, SYKCompoundEnsemble
from rmtpy.ensembles import GOE, GUE, SYK, Poisson
from rmtpy.ensembles.many_body_ensemble import ManyBodyEnsemble
from rmtpy.simulations import (
    ScatteringCorrelationsSimulation,
    Simulation,
    TimeDelayStatisticsSimulation,
)
from rmtpy.simulations.coupling_sweep import CouplingResult
from rmtpy.simulations.time_delay_statistics.time_delay_histogram import (
    TimeDelayHistogram,
)
from tests.scattering_support import mock_references
from tests.test_transmission_measurement import experiment


def compound(seed: int = 42, scalar: bool = False) -> CompoundEnsemble:
    return CompoundEnsemble(
        num_free_complex_fermions=1,
        ensemble=GUE(num_majoranas=8, max_spectral_polynomial_degree=1, seed=seed),
        couplings=0.8 if scalar else [0.4, 0.8, 1.1, 1.5],
    )


type Sweep = ScatteringCorrelationsSimulation | TimeDelayStatisticsSimulation


def build(
    kind: str,
    *,
    factors: object = (0.1, 1.0, 10.0),
    realizs: int = 5,
    seed: int = 42,
    scalar: bool = False,
) -> Sweep:
    baseline = compound(seed, scalar)
    if kind == "correlation":
        return ScatteringCorrelationsSimulation(
            correlation_indices=((0, 0, 0, 0), (0, 1, 0, 1), (0, 0, 1, 1)),
            epsilon_over_gamma_w=np.array([0.0, 0.5, 1.0]),
            theory_epsilon_over_gamma_w=np.linspace(0, 1, 3),
            theory_inner_order=8,
            compound=baseline,
            realizs=realizs,
            coupling_multipliers=factors,
        )
    return TimeDelayStatisticsSimulation(
        energies=np.array([-0.1, 0.0]),
        compound=baseline,
        realizs=realizs,
        coupling_multipliers=factors,
    )


class SweepTests(unittest.TestCase):
    def test_defaults_validation_and_read_only_result_mapping(self):
        simulation = TimeDelayStatisticsSimulation(
            compound=compound(), energies=np.array([0.0]), realizs=1
        )
        self.assertEqual(tuple(simulation.results), (0.1, 1.0, 10.0))
        singleton = build("delay", factors=np.array(0.4))
        self.assertEqual(tuple(singleton.results), (0.4,))
        ordered = build("delay", factors=(10, 0.1, 1), realizs=simulation.realizs)
        self.assertEqual(tuple(ordered.results), (10.0, 0.1, 1.0))
        self.assertRaises(
            TypeError, operator.setitem, simulation.results, 2, simulation.results[1]
        )
        for invalid in (
            (),
            (0,),
            (-1,),
            (np.nan,),
            (np.inf,),
            (True,),
            (1, 1),
            [[1, 2]],
            (1j,),
            (1e200,),
            (1e-200,),
        ):
            with (
                self.subTest(invalid=invalid),
                self.assertRaises((TypeError, ValueError)),
            ):
                build("delay", factors=invalid)
        for kwargs in (
            dict(delay_num_bins=0),
            dict(delay_num_bins=True),
            dict(delay_num_bins=1.5),
            dict(raw_log_delay_range=(1, -1)),
            dict(unfolded_log_delay_range=(0, np.inf)),
            dict(raw_log_delay_range=(-1000, 1000)),
        ):
            with self.subTest(kwargs=kwargs), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                with self.assertRaises((TypeError, ValueError)):
                    attrs.evolve(build("delay"), **kwargs)
        self.assertEqual(simulation.to_path, ordered.to_path)
        self.assertNotEqual(
            simulation.manifest.configuration, ordered.manifest.configuration
        )

    def test_effective_alphas_replace_sweep_and_filename_coupling_labels(self) -> None:
        baseline = compound()
        factors = (0.1, 1.0, 10.0)
        bound = experiment(baseline.ensemble, baseline, multipliers=factors)
        self.assertEqual(bound.multipliers, factors)
        np.testing.assert_allclose(
            np.square(bound.multipliers), 10.0 ** np.array([-2, 0, 2])
        )
        self.assertNotEqual(
            bound.measurement_id,
            experiment(
                baseline.ensemble, baseline, multipliers=(math.sqrt(0.1),)
            ).measurement_id,
        )
        for kind in ("correlation", "delay"):
            with self.subTest(kind=kind):
                baseline = CompoundEnsemble(
                    num_free_complex_fermions=1,
                    ensemble=GUE(
                        seed=123, num_majoranas=8, max_spectral_polynomial_degree=1
                    ),
                )
                simulation = attrs.evolve(build(kind), compound=baseline)
                self.assertNotIn("alpha_", str(simulation.to_path))
                self.assertNotIn("ID_", str(simulation.to_path))
                expected = {0.1: "alpha_n2", 1.0: "alpha_p0", 10.0: "alpha_p2"}
                for data in simulation:
                    multiplier = cast(
                        CouplingResult, cast(object, data)
                    ).coupling_multiplier
                    self.assertEqual(data.output_subdirectory, expected[multiplier])
                    self.assertEqual(data.to_path.parts[0], data.output_subdirectory)
                    self.assertNotIn("coupling", data.file_name)
                    self.assertNotIn("alpha", data.file_name)
                scaled = attrs.evolve(simulation, coupling_multipliers=(math.sqrt(0.1),))
                self.assertTrue(
                    all(data.output_subdirectory == "alpha_n1" for data in scaled)
                )

    def test_alpha_folder_collisions_add_stable_ids_only_where_needed(self) -> None:
        simulation = build("delay", factors=(1.0, 1.000001, 10.0), scalar=True)
        assert isinstance(simulation, TimeDelayStatisticsSimulation)
        directories = [
            result.raw_buffers.time_delays[0].output_subdirectory
            for result in simulation.results.values()
        ]
        self.assertEqual(len(set(directories)), 3)
        for directory in directories[:2]:
            self.assertRegex(directory, r"^alpha_[np]\d+(?:d\d{1,5})?_ID_[0-9a-f]{16}$")
        reversed_simulation = attrs.evolve(
            simulation,
            coupling_multipliers=tuple(reversed(simulation.coupling_multipliers)),
        )
        self.assertEqual(
            [data.output_subdirectory for data in reversed_simulation],
            [
                data.output_subdirectory
                for result in reversed(simulation._results)
                for data in result
            ],
        )
        isolated = build("delay", factors=(10.0,), scalar=True)
        assert isinstance(isolated, TimeDelayStatisticsSimulation)
        self.assertEqual(
            directories[-1],
            isolated.results[10.0].raw_buffers.time_delays[0].output_subdirectory,
        )
        baseline = CompoundEnsemble(
            num_free_complex_fermions=1, ensemble=GUE(seed=123, num_majoranas=8)
        )
        with self.assertRaisesRegex(ValueError, "indistinguishable normalized alpha"):
            _ = attrs.evolve(
                simulation,
                compound=baseline,
                coupling_multipliers=(1.0, 1.0 + 1e-14),
            )
        zero = attrs.evolve(baseline, couplings=np.zeros(baseline.num_open_channels))
        singleton = attrs.evolve(simulation, compound=zero, coupling_multipliers=(1.0,))
        self.assertTrue(
            all(data.output_subdirectory == "alpha_ninf" for data in singleton)
        )
        with self.assertRaisesRegex(ValueError, "indistinguishable normalized alpha"):
            _ = attrs.evolve(singleton, coupling_multipliers=(0.1, 1.0))

    def test_loading_rejects_duplicate_and_misplaced_alpha_archives(self) -> None:
        with mock_references(), tempfile.TemporaryDirectory() as root:
            simulation = build("correlation")
            assert isinstance(simulation, ScatteringCorrelationsSimulation)
            simulation.execute()
            directory = simulation.save(root)
            self.assertRegex(directory.name, r"^\d{8}T\d{12}Z$")
            self.assertNotEqual(
                directory.name, simulation.manifest.execution["execution_time"]
            )
            self.assertEqual(len(tuple(directory.rglob("manifest.json"))), 1)
            data = simulation.results[1.0].data
            original = directory / data.to_path
            misplaced = directory / "wrong_alpha" / original.name
            misplaced.parent.mkdir()
            _ = original.rename(misplaced)
            with self.assertRaisesRegex(ValueError, "misplaced"):
                _ = Simulation.load(directory)
            _ = misplaced.rename(original)
            duplicate = directory / "zz_duplicate" / original.name
            duplicate.parent.mkdir()
            _ = shutil.copyfile(original, duplicate)
            with self.assertRaisesRegex(ValueError, "duplicated"):
                _ = Simulation.load(directory)
            duplicate.unlink()
            restored = Simulation.load(directory)
            self.assertEqual(len(tuple(restored)), len(tuple(simulation)))
            with self.assertRaises(FileExistsError):
                _ = simulation.save(root)

    def test_scaled_runs_match_all_three_sweeps_and_preserve_rng(self):
        original_stream = ManyBodyEnsemble.eigsys_stream
        for scalar in (False, True):
            source = compound(scalar=scalar)
            baseline = source.couplings.copy()
            plan = experiment(
                source.ensemble, source, multipliers=(0.01, 1.0, 100.0), columns=(1, 0)
            )
            with patch.object(solves, "eigensystem", wraps=solves.eigensystem) as systems:
                sample = api.sample(plan, indices=range(1, 6), workers=1)
            self.assertEqual(systems.call_count, 5)
            for i, m in enumerate(plan.multipliers):
                scaled = attrs.evolve(source, couplings=m * source.couplings)
                spec = experiment(
                    source.ensemble, scaled, multipliers=(1.0,), columns=(1, 0)
                )
                control = api.sample(spec, indices=range(1, 6), workers=1)
                self.assertEqual(
                    [r.fingerprint for r in sample.rows],
                    [r.fingerprint for r in control.rows],
                )
                np.testing.assert_allclose(
                    sample.amplitudes[:, i], control.amplitudes[:, 0], atol=3e-11
                )
            np.testing.assert_array_equal(source.couplings, baseline)
            for kind in ("correlation", "delay"):
                with self.subTest(kind=kind, scalar=scalar), mock_references():
                    sweep = build(kind, factors=(0.01, 1, 100), scalar=scalar)
                    with patch.object(
                        ManyBodyEnsemble,
                        "eigsys_stream",
                        autospec=True,
                        side_effect=original_stream,
                    ) as stream:
                        sweep.execute()
                    self.assertEqual(stream.call_count, 1)
                    baseline = sweep.compound.couplings.copy()
                    for multiplier, result in sweep.results.items():
                        control = build(kind, factors=(1,), scalar=scalar)
                        scaled = attrs.evolve(
                            control.compound,
                            couplings=multiplier * control.compound.couplings,
                        )
                        control = attrs.evolve(control, compound=scaled)
                        control.execute()
                        self.assertEqual(
                            sweep.manifest.rng["sequences"],
                            control.manifest.rng["sequences"],
                        )
                        for actual, expected in zip(
                            tuple(result), tuple(control), strict=True
                        ):
                            self.assertEqual(actual.realizs, sweep.realizs)
                            if isinstance(actual, TimeDelayHistogram):
                                assert isinstance(expected, TimeDelayHistogram)
                                np.testing.assert_array_equal(
                                    actual.counts, expected.counts
                                )
                                for name in (
                                    "sample_count",
                                    "underflow",
                                    "overflow",
                                    "rejected_count",
                                ):
                                    self.assertEqual(
                                        getattr(actual, name), getattr(expected, name)
                                    )
                            else:
                                for name in (
                                    "scattering_diagonal_sum",
                                    "realiz_feature_mean",
                                    "realiz_cross_products",
                                ):
                                    if hasattr(actual, name):
                                        np.testing.assert_allclose(
                                            getattr(actual, name),
                                            getattr(expected, name),
                                            atol=3e-11,
                                        )
                    np.testing.assert_array_equal(sweep.compound.couplings, baseline)

    def test_reordered_sweeps_and_workspace_do_not_change_samples(self):
        first, second = build("delay"), build("delay", factors=(10, 1, 0.1))
        first.execute()
        second.execute()
        self.assertEqual(
            first.manifest.rng["sequences"], second.manifest.rng["sequences"]
        )
        for factor in first.results:
            for left, right in zip(
                tuple(first.results[factor]),
                tuple(second.results[factor]),
                strict=True,
            ):
                assert isinstance(left, TimeDelayHistogram)
                assert isinstance(right, TimeDelayHistogram)
                np.testing.assert_array_equal(left.counts, right.counts)
        c = compound()
        k, k2, _ = next(
            c.reaction_matrix_pair_stream((1,), energies=np.array([0.0, 0.2]))
        )
        k_before, k2_before = k.copy(), k2.copy()
        workspace = solves.ChannelWorkspace(k.shape, k.dtype)
        for factor in (0.01, 100, 1):
            s = solves.amplitudes(k, workspace=workspace, multiplier=factor)
            np.testing.assert_allclose(
                s @ s.swapaxes(-1, -2).conj(),
                np.broadcast_to(np.eye(s.shape[-1]), s.shape),
                atol=3e-11,
            )
            np.linalg.eigvalsh(
                solves.wigner_smith(k, k2, workspace=workspace, multiplier=factor)
            )
        np.testing.assert_array_equal(k, k_before)
        np.testing.assert_array_equal(k2, k2_before)

    def test_specialized_compounds_keep_scaling_and_symmetries(self):
        factories = (
            lambda: CompoundEnsemble(
                num_free_complex_fermions=1,
                ensemble=GOE(num_majoranas=8, seed=7),
                couplings=[0, 0.3, 0.7, 1.0],
            ),
            lambda: PoissonCompoundEnsemble(
                num_free_complex_fermions=1,
                ensemble=Poisson(num_majoranas=8, seed=7),
                couplings=0.8,
            ),
            lambda: SYKCompoundEnsemble(
                num_free_complex_fermions=1,
                ensemble=SYK(num_majoranas=8, q=4, seed=7, is_even_parity=False),
                couplings=0.8,
            ),
        )
        for factory in factories:
            base = factory()
            energies = np.array([0.12])
            workspace = base.channel_workspace(energies)
            reaction = next(
                base.channel_stream(
                    (1,), energies=energies, workspace=workspace, derivative=True
                )
            )
            for factor in (0.01, 10, 100):
                control = factory()
                control = attrs.evolve(control, couplings=factor * control.couplings)
                expected, _ = next(
                    control.time_delays_stream((1,), energies=np.array([0.12]))
                )
                np.testing.assert_allclose(
                    np.linalg.eigvalsh(
                        solves.wigner_smith(
                            reaction, workspace=workspace, multiplier=factor
                        )
                    ),
                    expected,
                    atol=1e-10,
                    rtol=2e-8,
                )

    def test_one_workspace_and_fixed_accumulator_storage_as_realizations_grow(self):
        original = solves.ChannelWorkspace.__init__
        sizes = []
        for realizs in (2, 30):
            simulation = build("delay", realizs=realizs)
            with patch.object(
                solves.ChannelWorkspace, "__init__", autospec=True, side_effect=original
            ) as allocate:
                simulation.execute()
            self.assertEqual(allocate.call_count, 1)
            sizes.append(
                sum(
                    getattr(data, f.name).nbytes
                    for data in simulation
                    for f in attrs.fields(type(data))
                    if isinstance(getattr(data, f.name), np.ndarray)
                )
            )
        self.assertEqual(sizes[0], sizes[1])
