import math
import operator
import shutil
import tempfile
import unittest
from unittest.mock import patch

import attrs
import numpy as np

from rmtpy import api, solves
from rmtpy.compounds import CompoundEnsemble, PoissonCompoundEnsemble, SYKCompoundEnsemble
from rmtpy.ensembles import GOE, GUE, SYK, Poisson
from tests import delay_views as delay
from tests.test_transmission_measurement import experiment


def compound(seed: int = 42, scalar: bool = False) -> CompoundEnsemble:
    return CompoundEnsemble(
        num_free_complex_fermions=1,
        ensemble=GUE(num_majoranas=8, max_spectral_polynomial_degree=1, seed=seed),
        couplings=0.8 if scalar else [0.4, 0.8, 1.1, 1.5],
    )


class SweepTests(unittest.TestCase):
    def test_defaults_validation_and_read_only_result_mapping(self):
        factors = np.array([10.0, 0.0, 0.1, 1.0])
        bound = delay.plan(multipliers=factors)
        factors[:] = 0
        self.assertEqual(bound.multipliers, (10.0, 0.0, 0.1, 1.0))
        self.assertRaises(TypeError, operator.setitem, bound.multipliers, 0, 2)
        for invalid in ((), (np.nan,), (np.inf,), (True,), ("1",), (0.1j,)):
            with self.assertRaises((ValueError, TypeError)):
                delay.plan(multipliers=invalid)
        with tempfile.TemporaryDirectory() as root:
            run = delay.saved(root)
            for edges in (
                [1],
                [],
                [0, 1],
                [-1, 1],
                [1, 1],
                [1, np.inf],
                [1, 0.1],
                [np.nan, 1],
            ):
                with self.assertRaises(ValueError):
                    delay.estimate(run, edges=edges)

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
        spec = delay.plan(
            source=baseline.ensemble, contacts=baseline, multipliers=factors
        )
        self.assertEqual(spec.multipliers, factors)
        np.testing.assert_allclose(
            np.square(spec.multipliers), 10.0 ** np.array([-2, 0, 2])
        )
        self.assertNotEqual(spec.measurement_id, bound.measurement_id)

    def test_alpha_folder_collisions_add_stable_ids_only_where_needed(self) -> None:
        near = 1.0 + 1.0e-14
        factors = (1.0, near, 10.0)
        ids = {delay.plan(multipliers=[m]).measurement_id for m in factors}
        self.assertEqual(len(ids), 3)
        a = delay.plan(multipliers=factors)
        b = delay.plan(multipliers=factors[::-1])
        self.assertNotEqual(a.measurement_id, b.measurement_id)
        self.assertEqual(a.multipliers, b.multipliers[::-1])
        zero = delay.plan(multipliers=factors, contacts=np.zeros((8, 2)))
        np.testing.assert_array_equal(
            api.sample(zero, indices=[1], workers=1).packed, 0.0
        )

    def test_loading_rejects_duplicate_and_misplaced_alpha_archives(self) -> None:
        from pathlib import Path

        from tests.scattering_support import sweep

        with tempfile.TemporaryDirectory() as root:
            run = api.save(api.sample(sweep(), indices=[1, 2], workers=1), store=root)
            path = Path(root) / "objects" / run.id
            original = path / "amplitudes.npy"
            misplaced = path / "other.npy"
            original.rename(misplaced)
            with self.assertRaises(ValueError):
                api.load(run.id, store=root)
            shutil.copyfile(misplaced, original)
            with self.assertRaises(ValueError):
                api.load(run.id, store=root)
            misplaced.unlink()
            np.testing.assert_array_equal(
                api.load(run.id, store=root).amplitudes, run.amplitudes
            )

    def test_scaled_runs_match_all_three_sweeps_and_preserve_rng(self):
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
            with tempfile.TemporaryDirectory() as root:
                with patch.object(
                    solves, "eigensystem", wraps=solves.eigensystem
                ) as systems:
                    sweep = delay.saved(
                        root,
                        indices=range(1, 6),
                        source=source.ensemble,
                        contacts=source,
                        multipliers=plan.multipliers,
                    )
                self.assertEqual(systems.call_count, 5)
                for i, m in enumerate(plan.multipliers):
                    scaled = attrs.evolve(source, couplings=m * source.couplings)
                    control = delay.saved(
                        root, indices=range(1, 6), source=source.ensemble, contacts=scaled
                    )
                    self.assertEqual(
                        [row.fingerprint for row in sweep.rows],
                        [row.fingerprint for row in control.rows],
                    )
                    np.testing.assert_allclose(
                        sweep.packed[:, i], control.packed[:, 0], atol=3.0e-11
                    )
                    for obs, options in (
                        ("proper", {}),
                        ("adjusted", dict(transmission="semicircle")),
                    ):
                        a = delay.estimate(sweep, obs, **options).values
                        b = delay.estimate(control, obs, **options).values
                        for key in ("counts", "rejected", "retained"):
                            np.testing.assert_array_equal(a[key][i], b[key][0])
                np.testing.assert_array_equal(source.couplings, baseline)

    def test_reordered_sweeps_and_workspace_do_not_change_samples(self):
        with tempfile.TemporaryDirectory() as root:
            left = delay.saved(root, multipliers=[0.1, 1.0, 10.0])
            right = delay.saved(root, multipliers=[10.0, 1.0, 0.1])
            self.assertEqual(left.membership, right.membership)
            np.testing.assert_array_equal(left.packed, right.packed[:, ::-1])
            np.testing.assert_array_equal(
                delay.estimate(left).values["counts"],
                delay.estimate(right).values["counts"][::-1],
            )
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
                    control.wigner_smith_matrix_stream((1,), energies=np.array([0.12]))
                )
                expected = np.linalg.eigvalsh(expected)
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
            spec = delay.plan(multipliers=(0.1, 1.0, 10.0))
            with patch.object(
                solves.ChannelWorkspace, "__init__", autospec=True, side_effect=original
            ) as allocate:
                sample = api.sample(spec, indices=range(1, realizs + 1), workers=1)
            self.assertEqual(allocate.call_count, 1)
            self.assertEqual(sample.packed.nbytes, realizs * 3 * 4 * 8)
            sizes.append(sample.packed.nbytes // realizs)
        self.assertEqual(sizes[0], sizes[1])
