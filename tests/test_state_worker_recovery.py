import csv
import json
import logging
import os
import shutil
import subprocess
from dataclasses import replace
from functools import partial
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_array_equal

from rmtpy import api, store
from slurm import spectra
from slurm.configuration import ScientificSpec
from slurm.runtime import merge_production, prepare_workspace, run_production_rank
from tests import test_spectrum_store as recovery
from tests.test_indexed_scheduler import generated_job
from tests.test_resolution_views import offline

LOG = logging.getLogger(__name__)
TIMES = (0.0, 0.25, 1.0, -0.25, 1.0, 2.0, 0.75, 1e8)


def request(root, indices, *, plot=False):
    return ScientificSpec.create(
        simulation="states",
        ensemble=dict(name="GSE", N=6, seed=231, stream=0, dtype="complex128"),
        simulation_arguments=dict(
            fields=["energies", "populations"],
            coordinate="raw",
            initial=1,
            times=list(TIMES),
            tile=3,
            evolution="native",
        ),
        indices=indices,
        tasks=2,
        directory=root,
        plot=plot,
    )


def render_comparison(channel, root, pairs):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    for estimate_id, curve_id in pairs:
        estimate = api.load(estimate_id, store=root)
        curve = api.load(curve_id, store=root)
        figure = Figure()
        survival, difference = figure.subplots(2)
        observed, predicted = api.plot(estimate, predictions=[curve], axes=survival)
        (contrast,) = api.plot(
            estimate, predictions=[curve], axes=difference, quantity="contrast"
        )
        FigureCanvasAgg(figure).draw()
        for axis in (survival, difference):
            (warning,) = [
                line for line in axis.lines if line.get_label() == "phase unresolved"
            ]
            assert_array_equal(warning.get_xdata(), TIMES[-1:])
        for artist, result, name in (
            (observed, estimate, "survival"),
            (predicted, curve, "predicted_survival"),
            (contrast, curve, "contrast"),
        ):
            line, _, (bars,) = artist.lines
            y, se = result.values[name][:-1], result.values[name + "_se"][:-1]
            assert_array_equal(line.get_xdata(), TIMES[:-1])
            assert_array_equal(line.get_ydata(), y)
            assert_array_equal(
                bars.get_segments(),
                [
                    [(t, a - b), (t, a + b)]
                    for t, a, b in zip(TIMES[:-1], y, se, strict=True)
                ],
            )
    channel.send(len(pairs))


class StateWorkerRecovery(TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.root = self.folder / "scheduled states"
        self.work = self.folder / "worker contributions"

    def workers(self, *, plot=False):
        prepare_workspace(self.work, request(self.root, [1, 2, 3], plot=plot))
        for rank in (1, 0):
            with patch.dict(os.environ, SLURM_PROCID=str(rank), SLURM_NTASKS="2"):
                run_production_rank(self.work)

    def test_incomplete_save_and_failed_independent_reopen_preserve_workers(self):
        self.workers()
        contributions = {
            path: path.read_bytes() for path in self.work.rglob("*") if path.is_file()
        }
        launch = partial(subprocess.run, capture_output=True, text=True)

        def missing_populations(*args, **kwargs):
            self.assertFalse(self.work.exists())
            (path,) = (self.root / "objects").glob("*/populations.npy")
            path.rename(self.folder / "withheld.npy")
            return launch(*args, **kwargs)

        with offline("_worker", "measure", "estimate", "predict"):
            with (
                patch.object(store, "_commit", side_effect=OSError("no space")),
                self.assertRaisesRegex(OSError, "no space"),
            ):
                merge_production(self.work)
            self.assertFalse(recovery.inventory(self.root))
            with (
                patch.object(
                    subprocess, "run", side_effect=missing_populations
                ) as reader,
                self.assertRaises(subprocess.CalledProcessError) as failure,
            ):
                merge_production(self.work)
            reader.assert_called_once()
            self.assertIn("Incomplete or foreign files", failure.exception.stderr)
            LOG.info("missing populations: %s", failure.exception.stderr.splitlines()[-1])
            for path, data in contributions.items():
                self.assertEqual(path.read_bytes(), data)
            (published,) = (self.root / "objects").iterdir()
            with self.assertRaises(ValueError):
                api.load(published.name, store=self.root)
            (self.folder / "withheld.npy").rename(published / "populations.npy")
            with (
                patch.object(spectra, "_contributions", return_value="0" * 64),
                patch.object(subprocess, "run", launch),
                self.assertRaises(subprocess.CalledProcessError) as mismatch,
            ):
                merge_production(self.work)
            self.assertIn("differs from worker contributions", mismatch.exception.stderr)
            LOG.info(
                "wrong contributions: %s", mismatch.exception.stderr.splitlines()[-1]
            )
            self.assertTrue(self.work.exists())
            self.assertEqual(merge_production(self.work), published)
            self.assertFalse(self.work.exists())
            run = api.load(published.name, store=self.root)
            self.assertEqual(run.membership, tuple((231, 0, i) for i in (1, 2, 3)))
            LOG.info("repaired %s preserved %s files", run.id, len(contributions))

    def test_plot_failure_leaves_a_saved_parent(self):
        self.workers(plot=True)
        with (
            offline("_worker", "measure"),
            patch.object(api, "plot", side_effect=InterruptedError("render")),
            self.assertRaisesRegex(InterruptedError, "render"),
        ):
            merge_production(self.work)
        saved = [
            api.load(p.name, store=self.root) for p in (self.root / "objects").iterdir()
        ]
        (run,) = [item for item in saved if isinstance(item, api.Run)]
        self.assertEqual(len(run.rows), 3)
        with offline("_worker", "measure"):
            self.assertEqual(merge_production(self.work).name, run.id)
        self.assertFalse(self.work.exists())

    def check_table(self, result):
        with (self.root / f"{result.id}.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        cells = iter(rows)
        for name in sorted(result.values):
            if name.endswith(("_se", "_spread")):
                continue
            statuses = result.point_status(name)
            errors = result.values.get(name + "_se")
            reasons = result.point_status(name + "_se") if errors is not None else None
            for index in np.ndindex(result.values[name].shape):
                row = next(cells)
                self.assertEqual(row["id"], result.id)
                self.assertEqual(row["parent_id"], result.parent_id)
                self.assertEqual(
                    json.loads(row["reference_ids"]), list(result.reference_ids)
                )
                self.assertEqual(row["quantity"], name)
                self.assertEqual(row["basis"], str(index[0]) if len(index) == 2 else "")
                self.assertEqual(float(row["time"]), TIMES[index[-1]])
                self.assertEqual(row["status"], statuses[index])
                self.assertEqual(
                    row["se_status"],
                    "not_applicable" if reasons is None else reasons[index],
                )
                for column, series in (
                    ("value", name),
                    ("se", name + "_se"),
                    ("spread", name + "_spread"),
                ):
                    array = result.values.get(series)
                    if array is None or np.isnan(array[index]):
                        self.assertEqual(row[column], "")
                    else:
                        self.assertEqual(float(row[column]), array[index])
        self.assertIsNone(next(cells, None))
        LOG.info("verified %s rows for %s", len(rows), result.id)

    def check_theory_retry(self, run):
        original = recovery.inventory(self.root)
        before = {
            p.name: recovery.decoded(api.load(p.name, store=self.root))
            for p in (self.root / "objects").iterdir()
        }
        control = shutil.copytree(self.root, self.folder / run.id)
        key = recovery.fresh_process(recovery.recompute_prediction, control, run.id)
        expected = recovery.decoded(api.load(key, store=control))
        barrier = "partial_manifest"
        reached = recovery.fresh_process(
            recovery.interrupted_publication,
            self.root,
            run.id,
            barrier,
            "kill",
            kill=True,
        )
        self.assertEqual(reached, barrier)
        self.assertEqual(recovery.inventory(self.root), original)
        prior, retry, repeat, actual = recovery.fresh_process(
            recovery.reopen_and_retry, self.root, run.id, key, False
        )
        self.assertEqual(prior, before)
        self.assertEqual((retry, repeat), (key, key))
        self.assertEqual(actual, expected)
        self.assertEqual(recovery.inventory(self.root), recovery.inventory(control))
        LOG.info(
            "scheduled %s parents=%s retry=%s prior=%s",
            run.id,
            run.parents,
            retry,
            sorted(prior),
        )

    def test_generated_parents_offline_operations_and_interrupted_theory(self):
        def schedule(name, indices):
            destination = generated_job(request(self.root, indices), job_id=name)
            self.assertFalse((self.root / ".rmtpy-slurm" / name).exists())
            return api.load(destination.name, store=self.root)

        a = schedule("first", [1, 2, 3])
        b = schedule("second", [4, 5])
        with offline("_worker", "measure"):
            process = recovery.fresh_process
            self.assertEqual(
                process(recovery.read_only, self.root, a.id), recovery.decoded(a)
            )
            pooled_id = process(recovery.combine_jobs, self.root, [b.id, a.id])
            pooled = api.load(pooled_id, store=self.root)
            self.assertEqual(pooled.parents, (b.id, a.id))
            self.assertEqual(
                recovery.decoded(pooled.rows), recovery.decoded(a.rows + b.rows)
            )
            pairs = []
            for run in (a, pooled):
                estimate = process(recovery.recompute_estimate, self.root, run.id)
                measured = process(recovery.paired_prediction, self.root, run.id)
                pairs.append((estimate, measured))
                curve = api.load(measured, store=self.root)
                self.assertEqual(curve.reference_ids, ())
                self.assertEqual(curve.parent_id, run.id)
                for name in ("contrast", "contrast_se"):
                    assert_array_equal(
                        curve.point_status(name), ["ok"] * 7 + ["phase_unresolved"]
                    )
                for key, direct in (
                    (estimate, recovery.power(run)),
                    (
                        measured,
                        api.predict(run, model={"law": "measured"}, reference=None),
                    ),
                ):
                    reopened = api.load(key, store=self.root)
                    self.assertEqual(
                        recovery.decoded(reopened),
                        recovery.decoded(replace(direct, id=key)),
                    )
                self.check_theory_retry(run)
            self.assertEqual(process(render_comparison, self.root, pairs), 2)
            LOG.info(
                "matched survival, prediction and contrast at seven times with SE bars and late warning on both parents"
            )
            ids = [key for pair in pairs for key in pair]
            ids.append(self.check_references(a, b, pooled))
            self.assertEqual(process(recovery.write_tables, self.root, ids), len(ids))
            for key in ids:
                self.check_table(api.load(key, store=self.root))

    def check_references(self, first, second, pooled):
        model = {"law": "measured", "reference_id": second.id}
        with self.assertRaises(ValueError):
            api.predict(first, model=model, reference=pooled)
        curve = api.predict(first, model=model, reference=second)
        with self.assertRaises(ValueError):
            api.attach(second, curve)
        key = api.attach(first, curve)
        stored = api.load(key, store=self.root)
        self.assertEqual(stored.reference_ids, (second.id,))
        objects = self.root / "objects"
        source = objects / key
        for index in (0, 1):
            fields = json.loads((source / "manifest.json").read_bytes())
            fields["parents"][index] = pooled.id
            if index:
                fields["reference_ids"] = [pooled.id]
            encoded = json.dumps(
                fields, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ).encode()
            changed = sha256(encoded).hexdigest()
            copy = shutil.copytree(source, objects / changed)
            (copy / "manifest.json").write_bytes(encoded)
            with self.assertRaisesRegex(ValueError, "bound calculation"):
                api.load(changed, store=self.root)
            LOG.info(
                "rejected changed dependency %s with new manifest ID %s", index, changed
            )
        self.assertEqual(
            recovery.decoded(api.load(key, store=self.root)), recovery.decoded(stored)
        )
        return key
