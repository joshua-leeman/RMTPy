import inspect
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from rmtpy import api, serialization, simulations
from rmtpy.simulations.base_data import Data
from rmtpy.simulations.coupling_sweep import normalize_coupling_multipliers
from slurm.configuration import SIMULATION_ARGUMENTS, ScientificSpec
from slurm.runtime import prepare_workspace
from tests.resonance_support import compare_payload, estimate, saved, scale
from tests.support import no_sampling
from tests.test_indexed_scheduler import fixture


class SavedWorkflowTests(unittest.TestCase):
    def test_all_plans_have_one_worker_schema_and_no_class_reader(self):
        experiments = {
            "spectra",
            "states",
            "widths",
            "resonances",
            "transmission",
            "correlations",
            "enhancement",
            "delays",
        }
        self.assertEqual(set(api.EXPERIMENTS), experiments)
        self.assertEqual(set(SIMULATION_ARGUMENTS), experiments)
        for namespace, names in (
            (
                simulations,
                ("Simulation", "SimulationManifest", "compute_simulation_theory"),
            ),
            (serialization, ("import_rmtpy_object", "numpy_savez_serializer")),
            (Data, ("load", "save", "to_path", "_save_archive")),
        ):
            for name in names:
                self.assertFalse(hasattr(namespace, name), name)
        self.assertNotIn("compound", inspect.signature(ScientificSpec.create).parameters)
        with self.assertRaisesRegex(ValueError, "Unknown experiment"):
            api.plan(
                None,
                "transmission-coefficients",
                sequence=api.Sequence(1),
                measurements={},
            )

    def test_spectral_prefix_binds_next_indices_before_workers_start(self):
        with tempfile.TemporaryDirectory() as directory:
            store = Path(directory) / "results"
            plan = fixture(store, "spectra", tasks=1, realizs=2).manifest.plan()
            first = api.save(api.sample(plan, indices=[1, 2], workers=1), store=store)
            with no_sampling():
                spec = fixture(store, "spectra", tasks=2, prefix=first.id, realizs=3)
                job = ScientificSpec.from_json(spec.to_json())
                self.assertEqual(job.manifest.prefix, first.id)
                self.assertEqual(job.indices, (3, 4, 5))
                self.assertEqual(job.assigned_indices(0), (3, 4))
                self.assertEqual(job.assigned_indices(1), (5,))
                job.manifest.validate_prefix(store)
                altered = job.to_dict()
                altered["manifest"]["indices"] = [2, 3, 4]
                workspace = Path(directory) / "work"
                with self.assertRaisesRegex(ValueError, "prefix"):
                    prepare_workspace(
                        workspace, ScientificSpec.from_dict(altered), scheduler="local"
                    )
                self.assertFalse(workspace.exists())

    def test_reopened_pole_products_keep_their_numerical_payloads(self):
        with tempfile.TemporaryDirectory() as directory:
            run = saved(directory, indices=range(1, 7))
            with no_sampling():
                products = [
                    scale(run),
                    estimate(
                        run,
                        "resonance_histogram",
                        observable="widths",
                        edges=[0.0, 0.25, 3.0],
                    ),
                    estimate(run, "visible_delay", energies=[-0.5, 0.0, 0.5]),
                    estimate(run, "delay_correlation", separations=[-0.1, 0.0, 0.1]),
                ]
                keys = [api.attach(run, product) for product in products]
                with (
                    patch.object(api, "predict", side_effect=AssertionError),
                    patch.object(api, "estimate", side_effect=AssertionError),
                ):
                    for key, product in zip(keys, products, strict=True):
                        restored = api.load(key, store=directory)
                        compare_payload(self, product, restored)
                        self.assertEqual(restored.parent_id, run.id)
                        self.assertFalse(
                            any(a.flags.writeable for a in restored.payload.values())
                        )
                        self.assertEqual(api.attach(run, restored), key)
                    foreign = replace(
                        products[0], parent_id="0" * 64, calculation_digest=None
                    )
                    with self.assertRaises(ValueError):
                        api.attach(run, foreign)

    def test_scalar_and_vector_theory_strengths_have_representable_squares(self):
        for value in (0.5, np.array(0.5), [0.5]):
            self.assertEqual(normalize_coupling_multipliers(value), (0.5,))
        self.assertEqual(normalize_coupling_multipliers([2.0, 0.5]), (2.0, 0.5))
        for value in (True, 0, -1, 1j, [], [1.0, 1.0], np.nan, np.inf, 1e-300, 1e300):
            with self.subTest(value=value), self.assertRaises((ValueError, TypeError)):
                normalize_coupling_multipliers(value)
