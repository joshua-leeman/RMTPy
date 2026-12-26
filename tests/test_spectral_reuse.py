import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from rmtpy import api, sampling, store
from rmtpy.ensembles import GOE, GSE, Poisson
from rmtpy.records import POWER_METHOD


class SavedPowers(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def sample(self, model, *, opened=False):
        options = (
            dict(
                fields=("poles",),
                contacts=0.5 * np.eye(model.dimension),
                multipliers=[1.0],
            )
            if opened
            else dict(fields=("energies",))
        )
        plan = api.plan(
            model,
            "resonances" if opened else "spectra",
            sequence=model.sequence,
            measurements=dict(coordinate="raw", **options),
        )
        return api.sample(plan, indices=(1, 2, 3), workers=1)

    def power(self, run):
        kind = "open_powers" if run.plan.experiment == "resonances" else "power"
        return api.estimate(
            run,
            statistic=dict(kind=kind, times=[0.0, 1e-8], window=None),
            uncertainty="delete_draw",
        )

    def test_power_revision_required_even_when_calculation_digest_matches(self):
        for opened in (False, True):
            with self.subTest(opened=opened):
                data = self.sample(GOE(num_majoranas=4, seed=705191), opened=opened)
                run = api.save(data, store=self.root)
                current = self.power(run)
                self.assertEqual(current.details["algorithm"], POWER_METHOD)
                prior = current.details.copy()
                del prior["algorithm"]
                stale = replace(current, details=prior, calculation_digest=None)
                with self.assertRaisesRegex(ValueError, "Stale spectral power"):
                    api.attach(run, stale)
                with self.assertRaisesRegex(ValueError, "Stale spectral power"):
                    api.export(
                        stale, selection="all_series", destination=self.root / "old.csv"
                    )
                self.assertFalse((self.root / "old.csv").exists())

    def test_center_evidence_binds_the_worker_and_survives_reopening(self):
        model = GSE(num_majoranas=6, dtype="complex128", seed=705193)
        for opened in (False, True):
            with self.subTest(opened=opened):
                data = self.sample(model, opened=opened)
                (receipt,) = data.receipts
                first, *rest = receipt.observations
                broken = replace(first, evidence=None)
                changed = replace(receipt, observations=(broken, *rest))
                with self.assertRaisesRegex(ValueError, "Receipt checksum mismatch"):
                    api.save(replace(data, receipts=(changed,)), store=self.root)
                rebound = replace(changed, checksum=sampling._checksum(changed))
                with self.assertRaises(ValueError):
                    api.save(replace(data, receipts=(rebound,)), store=self.root)
                run = api.save(data, store=self.root)
                self.assertEqual(first.energies.tobytes(), run.rows[0].energies.tobytes())
                self.assertEqual(first.evidence.tobytes(), run.rows[0].evidence.tobytes())
                if opened:
                    self.assertEqual(first.poles.tobytes(), run.rows[0].poles.tobytes())
                else:
                    self.assertEqual(run.plan.row_bytes, 16 * model.dimension)

    def test_retry_from_direct_levels_does_not_draw(self):
        model = Poisson(num_majoranas=8, eigvec_ensemble_flag="GSE", seed=705192)
        run = api.save(self.sample(model), store=self.root)
        self.assertTrue(all(row.evidence is None for row in run.rows))
        with patch.object(sampling, "draw", side_effect=AssertionError):
            estimate = self.power(run)
            with (
                patch.object(store, "_commit", side_effect=InterruptedError),
                self.assertRaises(InterruptedError),
            ):
                api.attach(run, estimate)
            parent = api.load(run.id, store=self.root)
            key = api.attach(parent, self.power(parent))
            self.assertEqual(key, api.attach(run, estimate))
            recovered = api.load(key, store=self.root)
            self.assertEqual(recovered.parent_id, run.id)
            self.assertEqual(recovered.calculation_digest, estimate.calculation_digest)
