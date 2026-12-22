import csv
import logging
import shutil
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from rmtpy import api, contacts, solves
from rmtpy.families import width_statistics, widths
from rmtpy.theory import widths as theory
from slurm.configuration import ScientificSpec
from tests import test_spectrum_store as recovery
from tests.test_partial_widths_statistics import estimate
from tests.test_resolution_views import offline
from tests.test_state_workers import generated

LOG = logging.getLogger(__name__)
VIEW = dict(
    strength=0,
    state=0,
    channel="total",
    scale="mean",
    edges=[0.0, 0.25, 0.5, 1.0, 2.0, 4.0],
)


@contextmanager
def guarded(*, render=False):
    routes = {
        contacts: ("project",),
        solves: ("amplitudes", "reactions", "wigner_smith", "open_response"),
        widths: ("measure", "intensities"),
    }
    if render:
        routes.update(
            {
                width_statistics: ("estimate", "predict", "_histogram", "_distribution"),
                theory: ("parameters", "density"),
            }
        )
    with (
        offline("_worker", "measure", *(("estimate", "predict") if render else ())),
        ExitStack() as stack,
    ):
        guards = [
            stack.enter_context(patch.object(module, name, side_effect=AssertionError))
            for module, names in routes.items()
            for name in names
        ]
        yield
        for guard in guards:
            guard.assert_not_called()


def prediction(run):
    return width_statistics.predict(
        run, model=dict(VIEW, law="finite_frame"), reference=None
    )


def interrupt(channel, root, key):
    with guarded(), patch.object(recovery, "prediction", prediction):
        recovery.interrupted_publication(channel, root, key, "partial_manifest", "kill")


def retry(channel, root, key, expected):
    with guarded(), patch.object(recovery, "prediction", prediction):
        recovery.reopen_and_retry(channel, root, key, expected, False)


class WidthRecovery(TestCase):
    def test_generated_parent_and_pool_recover_with_prior_attachments(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        root = folder / "saved"
        spec = ScientificSpec.create(
            simulation="widths",
            ensemble=dict(
                name="GUE", N=6, seed=231, stream=0, dtype="complex128", max_degree=0
            ),
            simulation_arguments=dict(
                fields=["energies", "intensity"],
                coordinate="raw",
                states=[0, 3],
                channels=[0, 1],
                multipliers=[1.0],
                totals=True,
                contacts=np.eye(4, 2),
            ),
            tasks=2,
            indices=[1, 2, 3],
            directory=root,
            plot=False,
        )
        first, ledger = generated(folder, "saved_widths", spec)
        LOG.info("job %s", ledger)
        second = api.save(api.sample(first.plan, indices=[4, 5], workers=1), store=root)
        with guarded():
            pooled = api.save(api.pool([second, first]), store=root)
            for run in (first, pooled):
                observed = api.attach(run, estimate(run, **VIEW))
                prior = api.attach(
                    run,
                    api.predict(
                        run, model=dict(VIEW, law="porter_thomas"), reference=None
                    ),
                )
                self.check_retry(folder, root, run, observed, prior)

    def check_retry(self, folder, root, run, observed, prior):
        original = recovery.inventory(root)
        before = {
            p.name: recovery.decoded(api.load(p.name, store=root))
            for p in (root / "objects").iterdir()
        }
        control = shutil.copytree(root, folder / run.id)
        parent = api.load(run.id, store=control)
        key = api.attach(
            parent,
            api.predict(parent, model=dict(VIEW, law="finite_frame"), reference=None),
        )
        expected = recovery.decoded(api.load(key, store=control))
        self.assertEqual(
            recovery.fresh_process(interrupt, root, run.id, kill=True), "partial_manifest"
        )
        self.assertEqual(recovery.inventory(root), original)
        saved, again, repeat, result = recovery.fresh_process(retry, root, run.id, key)
        self.assertEqual(saved, before)
        self.assertEqual((again, repeat), (key, key))
        self.assertEqual(expected, result)
        self.assertEqual(recovery.inventory(root), recovery.inventory(control))
        LOG.info(
            "parent=%s sources=%s estimate=%s prior=%s retry=%s",
            run.id,
            run.parents,
            observed,
            prior,
            key,
        )
        with guarded(render=True):
            view = api.load(observed, store=root)
            curves = [api.load(i, store=root) for i in (prior, key)]
            figure = Figure()
            axes = figure.subplots()
            bars, *lines = api.plot(view, predictions=curves, axes=axes)
            FigureCanvasAgg(figure).draw()
            for line, curve in zip(lines, curves, strict=True):
                np.testing.assert_array_equal(
                    line.get_data().values, curve.values["density"]
                )
                np.testing.assert_array_equal(line.get_data().edges, view.edges)
            np.testing.assert_array_equal(
                [b.get_height() for b in bars], view.values["density"]
            )
            for item in (view, *curves):
                path = root / f"{item.id}.csv"
                api.export(item, destination=path, selection="values_and_errors")
                with path.open() as stream:
                    rows = list(csv.DictReader(stream))
                for row in rows:
                    self.assertEqual(row["id"], item.id)
                    self.assertEqual(row["parent_id"], run.id)
                for name, array in item.values.items():
                    np.testing.assert_array_equal(
                        [float(r[name]) for r in rows],
                        np.broadcast_to(array, (len(rows),)),
                    )
