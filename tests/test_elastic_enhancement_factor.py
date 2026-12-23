import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from rmtpy import api, contacts, solves
from rmtpy.compounds import CompoundEnsemble
from rmtpy.ensembles import GOE, GSE, GUE, BdGC, BdGD, Poisson
from rmtpy.theory.sweep import dense_multipliers
from slurm.configuration import ScientificSpec
from tests.scattering_support import sweep
from tests.test_indexed_scheduler import fixture, generated_job


class EnhancementSimulationTests(unittest.TestCase):
    def setUp(self):
        self.root = self.enterContext(tempfile.TemporaryDirectory())

    def sample(self, plan, indices=(1, 2, 3, 4, 5, 6, 7, 8)):
        return api.save(api.sample(plan, indices=indices, workers=1), store=self.root)

    def test_shared_sampling_and_direct_resolvents_at_zero(self):
        plan = sweep("enhancement", multipliers=(0.2, 1.0, 3.0))
        with (
            patch.object(solves, "eigensystem", wraps=solves.eigensystem) as systems,
            patch.object(contacts, "project", wraps=contacts.project) as projects,
            patch.object(solves, "reactions", wraps=solves.reactions) as reactions,
        ):
            run = self.sample(plan)
        self.assertEqual(
            [systems.call_count, projects.call_count, reactions.call_count], [8, 8, 8]
        )
        for row in run.rows:
            h = api.draw(plan.sequence, index=row.index).matrix
            for j, m in enumerate(plan.multipliers):
                w = m * plan.contacts.matrix
                exact = np.eye(3) - 1j * w.T @ np.linalg.solve(-h + 0.5j * w @ w.T, w)
                np.testing.assert_allclose(
                    row.amplitudes[j, 0, 0], exact.ravel(), atol=3e-12
                )

    def test_normalization_is_local_preserves_profiles_and_is_idempotent(self):
        e = GOE(num_majoranas=8, seed=42)
        c = CompoundEnsemble(
            ensemble=e, num_free_complex_fermions=1, couplings=[0.7, 1.2, 0.9, 1.5]
        )
        original = c.couplings.copy()

        def plan(profile, normalize):
            return api.plan(
                e,
                "enhancement",
                sequence=e.sequence,
                measurements=dict(
                    fields=["amplitudes"],
                    contacts=profile,
                    coordinate="raw",
                    directions=[(0, 1)],
                    multipliers=[1.0],
                    normalize=normalize,
                ),
            )

        first = plan(c, True)
        second = plan(contacts.normalize_compound_profile(c), True)
        np.testing.assert_array_equal(c.couplings, original)
        self.assertEqual(first, second)
        np.testing.assert_allclose(
            first.contacts.norms, original / original.mean() * np.sqrt(8)
        )
        np.testing.assert_array_equal(first.contacts.record["normalized_from"], original)
        self.assertNotEqual(first.measurement_id, plan(c, False).measurement_id)
        with self.assertRaises(ValueError):
            plan(
                CompoundEnsemble(ensemble=e, num_open_channels=2, couplings=[0, 0]), True
            )

    def test_default_grid_factories_and_one_sweep_archive(self):
        run = self.sample(sweep("enhancement"))
        grid = dense_multipliers(run.plan.multipliers, baseline_alpha=0.0)
        self.assertGreaterEqual(len(grid), 121)
        self.assertTrue(np.isin(run.plan.multipliers, grid).all())
        self.assertEqual(len(list((Path(self.root) / "objects").iterdir())), 1)
        for bad in ([1.0, 0.1], [0.7, 1.0], [0.0, 1.0]):
            with self.assertRaises(ValueError):
                dense_multipliers(run.plan.multipliers, baseline_alpha=0.0, grid=bad)

    def test_supported_compounds_and_reference_selection(self):
        for kind in (GOE, GUE, GSE, BdGC, BdGD, Poisson):
            with self.subTest(kind=kind):
                e = kind(num_majoranas=8, seed=13, max_spectral_polynomial_degree=0)
                plan = api.plan(
                    e,
                    "enhancement",
                    sequence=e.sequence,
                    measurements=dict(
                        fields=["amplitudes"],
                        contacts=np.eye(8, 2),
                        coordinate="raw",
                        directions=[(0, 1), (1, 0)],
                        multipliers=[1.0],
                    ),
                )
                self.assertTrue(self.sample(plan).valid.all())
        run = self.sample(sweep("enhancement"))
        for beta in (1, 2, 4):
            p = api.predict(
                run,
                model=dict(law="optical", branch="bulk", dyson_index=beta),
                reference=None,
            )
            self.assertTrue(p.values["valid"].all())

    def test_storage_grid_independence_zero_channel_and_invalid_inputs(self):
        r = self.sample(sweep("enhancement", contacts=np.eye(4, 3) * [1, 0, 1]))
        a = api.estimate(
            r, statistic=dict(kind="enhancement"), uncertainty="delete_group"
        )
        self.assertTrue(np.isnan(a.values["plugin"]).all())
        for settings in (
            dict(directions=[(0, 0)]),
            dict(directions=[(0, 3)]),
            dict(gaps=[0.5]),
            dict(multipliers=[np.nan]),
        ):
            with self.assertRaises(ValueError):
                sweep("enhancement", **settings)

    def test_run_load_and_unequal_job_aggregation(self):
        p = sweep("enhancement")
        a, b = self.sample(p, range(1, 4)), self.sample(p, range(4, 9))
        run = api.save(api.pool([b, a]), store=self.root)
        merged = api.load(run.id, store=self.root)
        np.testing.assert_array_equal(merged.amplitudes, self.sample(p).amplitudes)
        with self.assertRaises(ValueError):
            api.pool([merged, a])


class EnhancementSlurmTests(unittest.TestCase):
    def test_spec_round_trip_and_production_aggregation(self):
        with tempfile.TemporaryDirectory() as root:
            spec = fixture(Path(root) / "out", "enhancement", realizs=7, tasks=3)
            self.assertEqual(
                ScientificSpec.from_json(spec.to_json()).manifest.plan(),
                spec.manifest.plan(),
            )
            run = api.load(generated_job(spec).name, store=spec.directory)
            self.assertEqual([len(r.indices) for r in run.receipts], [3, 2, 2])
            np.testing.assert_array_equal(
                run.amplitudes,
                api.sample(run.plan, indices=spec.indices, workers=1).amplitudes,
            )

    def test_unsupported_energy_and_absorption_arguments_are_rejected(self):
        for key in ("energies", "absorption"):
            with self.assertRaises(ValueError):
                sweep("enhancement", **{key: 1})
        self.assertGreater(sweep("enhancement", loss=0.2).binding["shift"], 0)
