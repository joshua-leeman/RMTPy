import csv
import json
import logging
import multiprocessing
import os
import shutil
import signal
import subprocess
import sys
import unittest
from contextlib import ExitStack
from dataclasses import fields, is_dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from rmtpy import api, draws, presentation, sampling, solves, store
from rmtpy import power as statistics
from rmtpy.families import spectra, states
from rmtpy.theory import spectra as theory

TIMES = (0.0, 0.3, 1.0, 2.0, 4.0)
LOG = logging.getLogger(__name__)


def spectrum(stream=0, law="Poisson", **changes):
    ensemble = dict(
        law=law, num_majoranas=8, radius=2.0, energy_unit="E", precision="float64"
    )
    if law == "Poisson":
        ensemble["frame"] = "GSE"
    return api.plan(
        ensemble | changes,
        "spectra",
        sequence=api.Sequence(231, stream=stream),
        measurements=dict(fields=("energies",), coordinate="raw"),
    )


def state_plan(stream=0):
    return api.plan(
        spectrum(stream).generation,
        "states",
        sequence=api.Sequence(231, stream=stream),
        measurements=dict(
            fields=("energies", "populations"),
            coordinate="raw",
            initial=2,
            times=TIMES,
            tile=2,
        ),
    )


def power(run, times=TIMES):
    if run.plan.experiment == "states":
        return api.estimate(
            run, statistic={"kind": "populations"}, uncertainty="delete_draw"
        )
    return api.estimate(
        run,
        statistic=dict(kind="power", times=times, window=None),
        uncertainty="delete_draw",
    )


def prediction(run, times=TIMES):
    if run.plan.experiment == "states":
        return api.predict(
            run,
            model={"law": "analytical" if times == TIMES else "measured"},
            reference=None,
        )
    return api.predict(run, model=dict(law="paired_uniform", times=times), reference=None)


def decoded(value):
    if isinstance(value, np.ndarray):
        return value.dtype.str, value.shape, value.tobytes()
    if is_dataclass(value):
        return {
            field.name: decoded(getattr(value, field.name))
            for field in fields(value)
            if field.name not in ("store", "sources")
        }
    if isinstance(value, dict):
        return {k: decoded(v) for k, v in value.items()}
    if isinstance(value, tuple | list):
        return tuple(map(decoded, value))
    return value


def inventory(root):
    objects = root / "objects"
    return {
        path.relative_to(objects): path.read_bytes()
        for path in objects.rglob("*")
        if path.is_file()
    }


class SpectrumStoreTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def save(self, spec, indices):
        staged = api.sample(spec, indices=indices, workers=1)
        run = api.save(staged, store=self.root)
        reopened = api.load(run.id, store=self.root)
        self.assertEqual(staged.energies.tobytes(), reopened.energies.tobytes())
        self.assertFalse(reopened.energies.flags.writeable)
        return reopened

    def test_continuation_and_independent_pool(self):
        for law in ("Poisson", "GUE"):
            with self.subTest(law=law):
                spec = spectrum(law=law)
                first = self.save(spec, range(1, 6))
                tail = api.continue_sequence(first, sequence=spec.sequence, count=7)
                self.assertEqual([row.index for row in tail.rows], list(range(6, 13)))
                extended = api.save(api.pool([first, tail]), store=self.root)
                single = self.save(spec, range(1, 13))
                reopened = api.load(extended.id, store=self.root)
                self.assertEqual(reopened.membership, single.membership)
                self.assertEqual(decoded(reopened.rows), decoded(single.rows))
                self.assertEqual(reopened.energies.tobytes(), single.energies.tobytes())

                second = self.save(spectrum(stream=1, law=law), range(1, 8))
                union = api.save(api.pool([second, first]), store=self.root)
                pooled = api.load(union.id, store=self.root)
                expected = [
                    (231, stream, i)
                    for stream, n in enumerate((5, 7))
                    for i in range(1, n + 1)
                ]
                self.assertEqual(pooled.membership, tuple(expected))
                self.assertCountEqual(pooled.parents, (first.id, second.id))
                self.assertEqual(
                    pooled.energies.tobytes(),
                    first.energies.tobytes() + second.energies.tobytes(),
                )
                self.assertEqual(decoded(pooled.rows), decoded(first.rows + second.rows))
                saved = inventory(self.root)
                for times in (TIMES, TIMES[1:]):
                    result = power(pooled, times)
                    np.testing.assert_array_equal(result.times, times)
                    api.attach(pooled, result)
                self.assertEqual(
                    decoded(api.load(union.id, store=self.root)), decoded(pooled)
                )
                for path, payload in saved.items():
                    self.assertEqual((self.root / "objects" / path).read_bytes(), payload)

    def test_pool_and_continuation_require_compatible_members(self):
        spec = spectrum()
        first = self.save(spec, [1])
        second = self.save(spectrum(stream=1), [1])
        union = api.save(api.pool([first, second]), store=self.root)
        third = self.save(spec, [3])
        nested = api.save(api.pool([union, third]), store=self.root)
        for parts in ([first, first], [second, nested], [union, nested]):
            with self.assertRaises(ValueError):
                api.pool(parts)
        with self.assertRaises(ValueError):
            api.continue_sequence(nested, sequence=spec.sequence, count=1)
        with self.assertRaises(ValueError):
            api.continue_sequence(first, sequence=second.plan.sequence, count=1)
        for change in (dict(radius=3.0), dict(num_majoranas=10)):
            other = self.save(spectrum(stream=2, **change), [1])
            with self.subTest(change=change), self.assertRaises(ValueError):
                api.pool([first, other])
        for change in (dict(energy_unit="J"), dict(basis="other")):
            with self.subTest(change=change), self.assertRaises((TypeError, ValueError)):
                spectrum(**change)

    def test_named_sequence_requires_one_environment_before_publication(self):
        spec = spectrum()
        with patch.dict(os.environ, OMP_NUM_THREADS="1"):
            prefix = self.save(spec, [1, 2])
        with patch.dict(os.environ, OMP_NUM_THREADS="2"):
            tail = api.sample(spec, indices=[3, 4], workers=1)
            second = api.save(tail, store=self.root)
        combined = replace(
            tail,
            allocations=prefix.allocations + tail.allocations,
            receipts=prefix.receipts + tail.receipts,
        )
        saved = inventory(self.root)
        conflict = "Seed 231, stream 0.*numerical environment"
        with (
            patch.object(sampling, "draw", side_effect=AssertionError),
            patch.object(store, "_publish", side_effect=AssertionError),
        ):
            for pieces in ((prefix, tail), (tail, prefix), (prefix, second)):
                with self.assertRaisesRegex(ValueError, conflict):
                    api.pool(pieces)
            with self.assertRaisesRegex(ValueError, conflict):
                api.save(combined, store=self.root)
            for run in (prefix, second):
                reopened = api.load(run.id, store=self.root)
                self.assertEqual(decoded(reopened), decoded(run))
                self.assertEqual(power(reopened).retained, 2)
        self.assertEqual(inventory(self.root), saved)

    def test_distinct_streams_keep_their_own_environments(self):
        with patch.dict(os.environ, OMP_NUM_THREADS="1"):
            first = self.save(spectrum(), [1, 2])
        with patch.dict(os.environ, OMP_NUM_THREADS="2"):
            second = self.save(spectrum(stream=1), [1])
        with patch.dict(os.environ, OMP_NUM_THREADS="3"):
            union = api.save(api.pool([first, second]), store=self.root)
            self.assertEqual(power(union).retained, 3)
        for threads, run, index in (("1", first, 3), ("2", second, 2)):
            with patch.dict(os.environ, OMP_NUM_THREADS=threads):
                sequence = run.plan.sequence
                tail = api.continue_sequence(union, sequence=sequence, count=1)
                self.assertEqual(tail.membership, ((231, sequence.stream, index),))
                other = second if run is first else first
                with (
                    patch.object(sampling, "draw", side_effect=AssertionError),
                    self.assertRaisesRegex(ValueError, "original numerical environment"),
                ):
                    api.continue_sequence(union, sequence=other.plan.sequence, count=1)

    def test_finder_metadata_keeps_checked_objects_readable(self):
        first = self.save(spectrum(), [1, 2])
        extra = self.save(spectrum(stream=1), [1])
        child = api.save(api.pool([first, extra]), store=self.root)
        estimate = api.attach(first, power(first))
        curve = api.attach(first, prediction(first))
        ids = (first.id, estimate, curve, child.id)
        original = inventory(self.root)
        for key in ids:
            marker = self.root / "objects" / key / ".DS_Store"
            marker.write_bytes(b"Finder metadata")
            original[Path(key) / ".DS_Store"] = b"Finder metadata"
        with patch.object(sampling, "draw", side_effect=AssertionError) as guarded:
            for key in ids:
                self.assertEqual(api.load(key, store=self.root).id, key)
            self.assertEqual(api.attach(first, power(first)), estimate)
            self.assertEqual(api.attach(first, prediction(first)), curve)
            guarded.assert_not_called()
        self.assertEqual(inventory(self.root), original)
        (self.root / "objects" / first.id).rename(self.root / "absent")
        for key in (estimate, curve, child.id):
            with self.assertRaises(FileNotFoundError):
                api.load(key, store=self.root)

    def test_metadata_exception_does_not_hide_other_files_or_damage(self):
        run = self.save(spectrum(), [1, 2])
        folder = self.root / "objects" / run.id
        marker = folder / ".DS_Store"
        write_file = store._write_file

        def mark_stage(path, payload):
            write_file(path, payload)
            if path.name == "manifest.json":
                (path.parent / ".DS_Store").touch(exist_ok=False)

        saved = inventory(self.root)
        with (
            patch.object(store, "_write_file", mark_stage),
            patch.object(store, "_commit", side_effect=AssertionError),
            self.assertRaisesRegex(ValueError, "foreign files"),
        ):
            api.attach(run, power(run))
        self.assertEqual(inventory(self.root), saved)
        marker.mkdir()
        with self.assertRaises(ValueError):
            api.load(run.id, store=self.root)
        marker.rmdir()
        marker.symlink_to("manifest.json")
        with self.assertRaises(ValueError):
            api.load(run.id, store=self.root)
        marker.unlink()
        marker.touch(exist_ok=False)
        for name in (".unknown", "extra.npy", ".DS_Store.bak"):
            extra = folder / name
            extra.touch(exist_ok=False)
            with self.assertRaisesRegex(ValueError, "foreign files"):
                api.load(run.id, store=self.root)
            extra.unlink()
        self.assertEqual(api.load(run.id, store=self.root).id, run.id)
        levels = folder / "energies.npy"
        payload = bytearray(levels.read_bytes())
        payload[-1] ^= 1
        levels.write_bytes(payload)
        with self.assertRaisesRegex(ValueError, "Damaged energies"):
            api.load(run.id, store=self.root)

    def test_figures_report_retained_and_failed_draws(self):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        spec = spectrum(law="GUE")
        with patch.object(solves, "zheev", return_value=(np.full(8, 17.0), None, 1)):
            failed = self.save(spec, [1])
        clean = self.save(spec, [2, 3, 4])
        mixed = api.save(api.pool([failed, clean]), store=self.root)
        self.enterContext(patch.object(sampling, "draw", side_effect=AssertionError))
        for run, used in (
            (clean, "3/3"),
            (mixed, "3/4 (1 failed)"),
            (failed, "0/1 (1 failed)"),
        ):
            key = api.attach(run, power(run))
            estimate = api.load(key, store=self.root)
            self.assertEqual(estimate.id, key)
            figure = Figure()
            axis = figure.subplots()
            artists = api.plot(estimate, predictions=[], axes=axis)
            FigureCanvasAgg(figure).draw()
            title = axis.get_legend().get_title()
            self.assertTrue(title.get_visible())
            self.assertEqual(title.get_text(), f"Draws used {used}")
            for i, quantity in enumerate(("ordinary", "connected")):
                line, _, bars = artists[i].lines
                values = getattr(estimate, quantity)
                errors = getattr(estimate, quantity + "_se")
                mask = np.isfinite(values)
                np.testing.assert_array_equal(line.get_xdata(), estimate.times[mask])
                np.testing.assert_array_equal(line.get_ydata(), values[mask])
                if run is failed:
                    self.assertFalse(mask.any() or bars)
                else:
                    endpoints = np.stack((values - errors, values + errors), axis=1)
                    np.testing.assert_array_equal(
                        np.array(bars[0].get_segments())[:, :, 1], endpoints
                    )

    def test_prediction_connects_points_in_time_order_only_for_display(self):
        from matplotlib.figure import Figure

        run = self.save(spectrum(), [1, 2, 3])
        times = (0.0, 2.0, 0.3, 4.0, 1.0, 0.3)
        estimate = power(run, times)
        curve = prediction(run, times)
        ids = api.attach(run, estimate), api.attach(run, curve)
        artists = api.plot(estimate, predictions=[curve], axes=Figure().subplots())
        order = [0, 2, 5, 4, 1, 3]
        for i, quantity in enumerate(("ordinary", "connected")):
            np.testing.assert_array_equal(artists[i].lines[0].get_xdata(), times)
            np.testing.assert_array_equal(artists[i + 2].get_xdata(), curve.times[order])
            np.testing.assert_array_equal(
                artists[i + 2].get_ydata(), getattr(curve, quantity)[order]
            )
        for result, key in zip((estimate, curve), ids, strict=True):
            np.testing.assert_array_equal(result.times, times)
            reopened = api.load(key, store=self.root)
            self.assertEqual(decoded(reopened), decoded(replace(result, id=key)))
            table = self.root / f"{key}.csv"
            api.export(reopened, selection="values_and_errors", destination=table)
            with table.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([float(row["time"]) for row in rows], list(times) * 2)
        axis = Figure().subplots()
        with self.assertRaisesRegex(ValueError, "same run, draws and times"):
            api.plot(estimate, predictions=[prediction(run, sorted(times))], axes=axis)
        self.assertFalse(axis.has_data())

    def test_pool_owns_transitive_parents(self):
        with TemporaryDirectory() as source:
            left = api.save(api.sample(spectrum(), indices=[1], workers=1), store=source)
            right = api.sample(spectrum(), indices=[2], workers=1)
            middle = api.save(api.pool([left, right]), store=source)
            last = api.sample(spectrum(stream=1), indices=[1], workers=1)
            union = api.save(api.pool([middle, last]), store=self.root)
        for run in (union, middle, left):
            self.assertEqual(decoded(api.load(run.id, store=self.root)), decoded(run))

    def test_missing_and_foreign_rows_fail_even_with_new_receipt_checksums(self):
        for law in ("Poisson", "GUE"):
            spec = spectrum(law=law)
            first = self.save(spec, [1])
            tail = api.continue_sequence(first, sequence=spec.sequence, count=1)
            (receipt,) = tail.receipts
            wrong_index = self.save(spec, [3])
            foreign = self.save(spectrum(stream=1, law=law), [2])
            for observations in ((), wrong_index.rows, foreign.rows):
                changed = replace(receipt, observations=observations)
                changed = replace(changed, checksum=sampling._checksum(changed))
                damaged = replace(tail, receipts=(changed,))
                with self.assertRaises(ValueError):
                    api.pool([first, damaged])
                with self.assertRaises(ValueError):
                    api.save(damaged, store=self.root)

    def test_incompatible_comparisons(self):
        from matplotlib.figure import Figure

        run = self.save(spectrum(), [1, 2])
        other = self.save(spectrum(stream=1), [1, 2])
        with self.assertRaises(ValueError):
            prediction(self.save(spectrum(law="GUE"), [1]))
        with self.assertRaises(ValueError):
            prediction(self.save(spectrum(frame="GOE"), [1]))
        with self.assertRaises(ValueError):
            api.predict(
                run,
                model=dict(law="paired_uniform", times=TIMES, coordinate="unfolded"),
                reference=None,
            )
        with self.assertRaises(ValueError):
            api.attach(other, prediction(run))
        curve = prediction(run)
        for invalid in (
            prediction(other),
            prediction(run, TIMES[::-1]),
            replace(curve, coordinate="unfolded"),
            replace(curve, generation=replace(curve.generation, frame="GOE")),
            replace(curve, reference_ids=(other.id,)),
            replace(curve, membership=other.membership),
            replace(curve, time_unit="s"),
            replace(curve, unit="E"),
        ):
            axis = Figure().subplots()
            with self.assertRaises(ValueError):
                api.plot(power(run), predictions=[curve, invalid], axes=axis)
            self.assertFalse(axis.has_data())

    def test_export_unsaved_and_unavailable_values(self):
        run = self.save(spectrum(), [1])
        table = self.root / "summary.csv"
        estimate = power(run)
        for invalid in (
            replace(estimate, coordinate="unfolded"),
            replace(estimate, ordinary_se=np.zeros(len(TIMES))),
        ):
            with self.assertRaises(ValueError):
                api.export(invalid, selection="values_and_errors", destination=table)
            self.assertFalse(table.exists())
        api.export(estimate, selection="values_and_errors", destination=table)
        summary = table.read_text(encoding="utf-8")
        self.assertIn("unsaved", summary)
        self.assertIn(run.id, summary)
        self.assertIn("need_2_draws", summary)
        self.assertIn("need_3_draws", summary)

    def test_failed_attempt_retains_status_and_excludes_sentinel(self):
        spec = spectrum(law="GUE")
        with patch.object(solves, "zheev", return_value=(np.full(8, 17.0), None, 1)):
            failed = self.save(spec, [1])
        (row,) = failed.rows
        self.assertEqual((row.index, row.reason, row.status), (1, "solver_status", 1))
        self.assertTrue(np.isnan(row.energies).all())
        successful = self.save(spec, [2, 3, 4])
        pooled = api.save(api.pool([successful, failed]), store=self.root)
        np.testing.assert_array_equal(pooled.valid, [False, True, True, True])
        estimate_id = api.attach(pooled, power(pooled))
        estimate = api.load(estimate_id, store=self.root)
        self.assertEqual(
            (estimate.attempted, estimate.retained, estimate.failed), (4, 3, 1)
        )
        expected = power(successful)
        for name in expected.arrays:
            self.assertEqual(
                decoded(getattr(estimate, name)), decoded(getattr(expected, name))
            )

    def test_foreign_files_and_missing_dependencies(self):
        first = self.save(spectrum(), [1, 2])
        second = self.save(spectrum(stream=1), [1, 2])
        pool = api.save(api.pool([first, second]), store=self.root)
        curve = api.attach(first, prediction(first))
        other = api.attach(second, prediction(second, TIMES[1:] + (5.0,)))
        for name in ("ordinary.npy", "times.npy", "manifest.json", "energies.npy"):
            with self.subTest(name=name):
                trial = self.root / name
                objects = shutil.copytree(self.root / "objects", trial / "objects")
                source, target = (
                    (second.id, first.id) if name == "energies.npy" else (other, curve)
                )
                foreign, original = objects / source / name, objects / target / name
                if name.endswith(".npy"):
                    self.assertEqual(
                        np.load(original, allow_pickle=False).shape,
                        np.load(foreign, allow_pickle=False).shape,
                    )
                self.assertNotEqual(foreign.read_bytes(), original.read_bytes())
                shutil.copyfile(foreign, original)
                with self.assertRaises((OSError, ValueError)):
                    api.load(target, store=trial)
                if target == first.id:
                    for dependent in (curve, pool.id):
                        with self.assertRaises((OSError, ValueError)):
                            api.load(dependent, store=trial)
                else:
                    self.assertEqual(
                        decoded(api.load(first.id, store=trial)), decoded(first)
                    )
        (self.root / "objects" / first.id / "energies.npy").unlink()
        with self.assertRaises((OSError, ValueError)):
            api.load(pool.id, store=self.root)


BEFORE_COMMIT = (
    "before_write",
    "partial_array",
    "arrays_closed",
    "partial_manifest",
    "before_rename",
)
AFTER_COMMIT = ("after_rename", "directory_synced", "before_ack", "after_ack")


def interrupted_publication(channel, root, run_id, barrier, mode):
    run = api.load(run_id, store=root)
    curve = prediction(run)
    write, rename, commit, publish = (
        store._write_file,
        os.rename,
        store._commit,
        store._publish,
    )

    def stop(point):
        if point != barrier:
            return
        channel.send(point)
        if mode == "kill":
            channel.recv()
        raise InterruptedError(point)

    def write_file(path, payload):
        is_manifest = path.name == "manifest.json"
        if is_manifest:
            stop("arrays_closed")
        if barrier == "partial_array" and path.name == (
            "survival.npy" if run.plan.experiment == "states" else "ordinary.npy"
        ):
            with path.open("xb") as stream:
                stream.write(payload[: -curve.times.nbytes // 2])
                stream.flush()
                stop("partial_array")
        if barrier == "partial_manifest" and is_manifest:
            with path.open("xb") as stream:
                stream.write(payload[: len(payload) // 2])
                stream.flush()
                stop("partial_manifest")
        write(path, payload)

    def rename_stage(stage, destination):
        stop("before_rename")
        rename(stage, destination)
        stop("after_rename")

    def commit_stage(stage, destination):
        commit(stage, destination)
        stop("directory_synced")

    def publish_result(*args, **kwargs):
        stop("before_write")
        result = publish(*args, **kwargs)
        stop("before_ack")
        return result

    with (
        patch.object(store, "_write_file", write_file),
        patch.object(os, "rename", rename_stage),
        patch.object(store, "_commit", commit_stage),
        patch.object(store, "_publish", publish_result),
        unittest.TestCase().assertRaisesRegex(InterruptedError, barrier),
    ):
        api.attach(run, curve)
        stop("after_ack")


def reopen_and_retry(channel, root, run_id, curve_id, committed):
    run = api.load(run_id, store=root)
    prior = {
        path.name: decoded(api.load(path.name, store=root))
        for path in (root / "objects").iterdir()
    }
    if not committed:
        with unittest.TestCase().assertRaises((OSError, ValueError)):
            api.load(curve_id, store=root)
    retried = api.attach(run, prediction(run))
    repeated = api.attach(run, prediction(run))
    channel.send((prior, retried, repeated, decoded(api.load(retried, store=root))))


def guarded(channel, counter, operation, root, args):
    def forbidden(*args, **kwargs):
        with counter.open("a") as log:
            print(operation.__name__, file=log)
        raise AssertionError("Unexpected recomputation")

    blocked = {
        "sample",
        "continue_sequence",
        "draw",
        "_generator",
        "_worker",
        "measure",
        "eigensystem",
    }
    if operation not in (
        interrupted_publication,
        reopen_and_retry,
        recompute_prediction,
        paired_prediction,
    ):
        blocked.update(("predict", "poisson_power"))
        if operation != recompute_estimate:
            blocked.update(("joint_statistics", "_evaluate"))
    if operation != recompute_estimate:
        blocked.update(("estimate", "estimate_power", "map_levels"))
        if operation != paired_prediction:
            blocked.add("trace_amplitude")
    with ExitStack() as patches:
        patches.enter_context(patch.object(np.random, "PCG64DXSM", forbidden))
        for module in (
            api,
            sampling,
            draws,
            spectra,
            states,
            solves,
            statistics,
            theory,
            store,
            presentation,
        ):
            for name in blocked.intersection(vars(module)):
                patches.enter_context(patch.object(module, name, forbidden))
        operation(channel, root, *args)


def fresh_process(operation, root, *args, kill=False):
    spawn = multiprocessing.get_context("spawn")
    counter = root.parent / "forbidden-calls"
    parent, child = spawn.Pipe()
    worker = spawn.Process(target=guarded, args=(child, counter, operation, root, args))
    worker.start()
    child.close()
    try:
        if not parent.poll(60):
            raise TimeoutError(operation.__name__)
        message = parent.recv()
        if kill:
            worker.kill()
        worker.join(60)
        if worker.is_alive():
            raise TimeoutError(operation.__name__)
        LOG.info("%s pid=%s exit=%s", operation.__name__, worker.pid, worker.exitcode)
        if worker.exitcode != (-signal.SIGKILL if kill else 0):
            raise AssertionError(worker.exitcode)
        return message
    finally:
        parent.close()
        if worker.is_alive():
            worker.kill()
            worker.join()
        worker.close()
        if counter.exists():
            raise AssertionError(counter.read_text())


def read_only(channel, root, run_id):
    channel.send(decoded(api.load(run_id, store=root)))


def combine_jobs(channel, root, ids):
    runs = [api.load(key, store=root) for key in ids]
    channel.send(api.save(api.pool(runs), store=root).id)


def recompute_prediction(channel, root, run_id):
    run = api.load(run_id, store=root)
    channel.send(api.attach(run, prediction(run)))


def recompute_estimate(channel, root, run_id):
    run = api.load(run_id, store=root)
    channel.send(api.attach(run, power(run)))


def draw_figure(channel, root, pairs):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    check = unittest.TestCase()
    for estimate_id, curve_id in pairs:
        estimate = api.load(estimate_id, store=root)
        curve = api.load(curve_id, store=root)
        interrupted = Figure().subplots()
        with (
            patch.object(interrupted, "plot", side_effect=InterruptedError),
            check.assertRaises(InterruptedError),
        ):
            api.plot(estimate, predictions=[curve], axes=interrupted)
        figure = Figure(figsize=(5, 3))
        axis = figure.subplots()
        artists = api.plot(estimate, predictions=[curve], axes=axis)
        FigureCanvasAgg(figure).draw()
        check.assertIn("1/E", axis.get_xlabel())
        check.assertIn("1", axis.get_ylabel())
        check.assertEqual(len(artists), 4)
        for i, quantity in enumerate(("ordinary", "connected")):
            line, _, bars = artists[i].lines
            values = getattr(estimate, quantity)
            se = getattr(estimate, quantity + "_se")
            mask = np.isfinite(values)
            np.testing.assert_array_equal(line.get_xdata(), estimate.times[mask])
            np.testing.assert_array_equal(line.get_ydata(), values[mask])
            if np.all(np.isfinite(se)):
                expected = [
                    [[t, y - dy], [t, y + dy]]
                    for t, y, dy in zip(estimate.times, values, se, strict=True)
                ]
                np.testing.assert_array_equal(bars[0].get_segments(), expected)
            else:
                check.assertFalse(bars)
            np.testing.assert_array_equal(artists[i + 2].get_xdata(), curve.times)
            np.testing.assert_array_equal(
                artists[i + 2].get_ydata(), getattr(curve, quantity)
            )
    channel.send(len(pairs))


def write_tables(channel, root, ids):
    for key in ids:
        result = api.load(key, store=root)
        api.export(result, selection="values_and_errors", destination=root / f"{key}.csv")
    channel.send(len(ids))


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.root = self.folder / "original"
        self.first = api.save(
            api.sample(spectrum(), indices=[1], workers=1), store=self.root
        )
        self.second = api.save(
            api.sample(spectrum(stream=1), indices=[1, 2, 3], workers=1), store=self.root
        )

    def test_independent_operations(self):
        first, second = self.first, self.second
        self.assertEqual(fresh_process(read_only, self.root, first.id), decoded(first))
        union_id = fresh_process(combine_jobs, self.root, [second.id, first.id])
        union = api.load(union_id, store=self.root)
        self.assertEqual(union.membership, first.membership + second.membership)
        self.assertEqual(decoded(union.rows), decoded(first.rows + second.rows))
        pairs = []
        for run in (first, union):
            curve_id = fresh_process(recompute_prediction, self.root, run.id)
            estimate_id = fresh_process(recompute_estimate, self.root, run.id)
            pairs.append((estimate_id, curve_id))
            for key, expected in ((estimate_id, power(run)), (curve_id, prediction(run))):
                loaded = api.load(key, store=self.root)
                self.assertEqual(decoded(loaded), decoded(replace(expected, id=key)))
        self.assertEqual(fresh_process(draw_figure, self.root, pairs), len(pairs))
        ids = [key for pair in pairs for key in pair]
        self.assertEqual(fresh_process(write_tables, self.root, ids), len(ids))
        for key in ids:
            self.check_export(api.load(key, store=self.root))

    def check_export(self, result):
        table = self.root / f"{result.id}.csv"
        reader = "import csv, json, sys\nwith open(sys.argv[1]) as f: print(json.dumps(list(csv.DictReader(f))))"
        output = subprocess.check_output(
            [sys.executable, "-I", "-B", "-S", "-c", reader, table]
        )
        rows = json.loads(output)
        self.assertEqual(len(rows), 2 * len(TIMES))
        for quantity in ("ordinary", "connected"):
            selected = [row for row in rows if row["quantity"] == quantity]
            self.assertEqual([float(row["time"]) for row in selected], list(TIMES))
            for i, row in enumerate(selected):
                self.assertEqual(row["id"], result.id)
                self.assertEqual(row["parent_id"], result.parent_id)
                self.assertEqual(row["method"], result.method)
                self.assertEqual(row["table"], "summary")
                self.assertEqual(row["selection"], "values_and_errors")
                self.assertEqual(
                    json.loads(row["reference_ids"]), list(result.reference_ids)
                )
                self.assertEqual(row["coordinate"], "raw")
                self.assertEqual(row["uncertainty"], result.uncertainty or "")
                self.assertEqual((row["time_unit"], row["unit"]), ("1/E", "1"))
                self.assertEqual(row["status"], result.status(quantity))
                self.assertEqual(row["se_status"], result.se_status(quantity))
                for count in ("attempted", "retained", "failed"):
                    self.assertEqual(int(row[count]), getattr(result, count))
                if row["status"] == "ok":
                    self.assertEqual(float(row["value"]), getattr(result, quantity)[i])
                else:
                    self.assertEqual(row["value"], "")
                if row["se_status"] == "ok":
                    self.assertEqual(
                        float(row["se"]), getattr(result, quantity + "_se")[i]
                    )
                else:
                    self.assertEqual(row["se"], "")

    def test_prediction_publication(self):
        self.exercise_interruptions(self.first, "single")
        pooled = api.save(api.pool([self.first, self.second]), store=self.root)
        api.attach(pooled, prediction(pooled, TIMES[:2]))
        self.exercise_interruptions(pooled, "pool_with_prior")

    def test_state_publication(self):
        self.root = self.folder / "states"
        a = api.save(
            api.sample(state_plan(), indices=[1, 2, 3], workers=1), store=self.root
        )
        b = api.save(
            api.sample(state_plan(1), indices=[1, 2], workers=1), store=self.root
        )
        api.attach(a, prediction(a, TIMES[:2]))
        self.exercise_interruptions(a, "state_single")
        pooled = api.save(api.pool([b, a]), store=self.root)
        api.attach(pooled, prediction(pooled, TIMES[:2]))
        self.exercise_interruptions(pooled, "state_pool_with_prior")

    def exercise_interruptions(self, run, label):
        estimate_id = api.attach(run, power(run))
        original = inventory(self.root)
        previous_attempts = {p.name for p in (self.root / "attempts").iterdir()}
        baseline = {
            p.name: decoded(api.load(p.name, store=self.root))
            for p in (self.root / "objects").iterdir()
        }
        control = shutil.copytree(self.root, self.folder / label)
        uninterrupted = api.load(run.id, store=control)
        curve_id = api.attach(uninterrupted, prediction(uninterrupted))
        curve = decoded(api.load(curve_id, store=control))
        complete = inventory(control)
        self.assertNotIn(curve_id, baseline)
        self.assertEqual(decoded(run), baseline[run.id])
        LOG.info(
            "%s parent=%s estimate=%s prediction=%s intact=%s",
            label,
            run.id,
            estimate_id,
            curve_id,
            sorted(baseline),
        )

        for barrier in BEFORE_COMMIT + AFTER_COMMIT:
            committed = barrier in AFTER_COMMIT
            for mode in ("exception", "kill"):
                with self.subTest(label=label, barrier=barrier, mode=mode):
                    trial = shutil.copytree(
                        self.root, self.folder / f"{label}-{barrier}-{mode}"
                    )
                    LOG.info("request %s %s %s", label, barrier, mode)
                    reached = fresh_process(
                        interrupted_publication,
                        trial,
                        run.id,
                        barrier,
                        mode,
                        kill=mode == "kill",
                    )
                    self.assertEqual(reached, barrier)
                    logs = {}
                    for attempt in (trial / "attempts").iterdir():
                        if attempt.name not in previous_attempts:
                            logs[attempt.name] = (attempt / "publication.log").read_text()
                    self.assertEqual(len(logs), int(barrier != "before_write"))
                    LOG.info("barrier=%s publication=%r", reached, logs)
                    self.assertEqual(
                        inventory(trial), complete if committed else original
                    )
                    before, retry_id, repeated_id, recovered = fresh_process(
                        reopen_and_retry, trial, run.id, curve_id, committed
                    )
                    self.assertEqual(
                        before, baseline | {curve_id: curve} if committed else baseline
                    )
                    self.assertEqual((retry_id, repeated_id), (curve_id, curve_id))
                    self.assertEqual(recovered, curve)
                    self.assertEqual(inventory(trial), complete)
                    for name, recorded in logs.items():
                        log = trial / "attempts" / name / "publication.log"
                        self.assertEqual(log.read_text(), recorded)
                    LOG.info(
                        "reached=%s visible=%s retry=%s forbidden_calls=0",
                        reached,
                        committed,
                        retry_id,
                    )


class PublicationIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.sample = api.sample(spectrum(), indices=range(1, 5), workers=1)
        self.run = api.save(self.sample, store=self.root)

    def test_stale_results_and_invalid_analysis_requests(self):
        curve = prediction(self.run)
        estimate = power(self.run)
        before = inventory(self.root)
        for invalid in (
            replace(curve, times=curve.times[::-1]),
            replace(estimate, ordinary=curve.ordinary),
            replace(estimate, ordinary_se=estimate.connected_se),
            replace(curve, parent_id="a" * 64),
        ):
            with self.assertRaises(ValueError):
                api.attach(self.run, invalid)
        for times in ([], [np.inf], [np.nan], [1j], [[0.0]], [True]):
            with self.assertRaises(ValueError):
                power(self.run, times)
            with self.assertRaises(ValueError):
                prediction(self.run, times)
        with self.assertRaises(ValueError):
            api.predict(
                self.run,
                model=dict(law="paired_uniform", times=TIMES),
                reference=self.run.id,
            )
        with self.assertRaises(ValueError):
            api.estimate(
                self.run,
                statistic=dict(kind="power", times=TIMES, window="Gaussian"),
                uncertainty="delete_draw",
            )
        self.assertEqual(before, inventory(self.root))

    def test_incomplete_receipts_and_interrupted_stage(self):
        (receipt,) = self.sample.receipts
        for receipts in ((), (receipt, receipt), (replace(receipt, worker=1),)):
            with self.assertRaises(ValueError):
                api.save(replace(self.sample, receipts=receipts), store=self.root)
        before = inventory(self.root)
        with (
            patch.object(store, "_commit", side_effect=InterruptedError),
            self.assertRaises(InterruptedError),
        ):
            api.attach(self.run, power(self.run))
        self.assertEqual(before, inventory(self.root))
        self.assertEqual(api.save(self.sample, store=self.root).id, self.run.id)
        self.assertEqual(
            len(list((self.root / "attempts").glob("*/stage/manifest.json"))), 1
        )
        self.assertEqual(
            api.load(api.attach(self.run, power(self.run)), store=self.root).parent_id,
            self.run.id,
        )

    def test_continuation_checks_identity_before_drawing(self):
        sequence = self.run.plan.sequence
        with patch.object(sampling, "draw", side_effect=AssertionError) as guarded:
            for count in (True, 0, -1, 2**64 - 1):
                with self.assertRaises((TypeError, ValueError)):
                    api.continue_sequence(self.run, sequence=sequence, count=count)
            with (
                patch.object(sampling, "environment", return_value=()),
                self.assertRaises(ValueError),
            ):
                api.continue_sequence(self.run, sequence=sequence, count=1)
            with self.assertRaises((OSError, ValueError)):
                api.continue_sequence(
                    replace(self.run, id="1" * 64), sequence=sequence, count=1
                )
            guarded.assert_not_called()

    def test_named_tail_for_either_origin(self):
        second = api.sample(spectrum(stream=1), indices=[1, 2], workers=1)
        union = api.save(api.pool([self.run, second]), store=self.root)
        for stream, next_index in ((0, 5), (1, 3)):
            tail = api.continue_sequence(
                union, sequence=api.Sequence(231, stream=stream), count=1
            )
            self.assertEqual(tail.membership, ((231, stream, next_index),))

    def test_large_keys_survive_canonical_publication(self):
        spec = spectrum()
        sequence = api.Sequence(2**128 - 1, stream=2**127, generation=spec.generation)
        indices = (2**32 - 1, 2**32, 2**32 + 1, 2**64 - 1)
        staged = api.sample(replace(spec, sequence=sequence), indices=indices, workers=1)
        saved = api.save(staged, store=self.root)
        self.assertEqual(
            saved.membership, tuple((2**128 - 1, 2**127, i) for i in indices)
        )
        self.assertEqual(decoded(saved.rows), decoded(staged.rows))


def draw_states(channel, root, estimate_id, prediction_id):
    import matplotlib.pyplot as plt

    estimate = api.load(estimate_id, store=root)
    curve = api.load(prediction_id, store=root)
    figure, axes = plt.subplots()
    (points,) = api.plot(estimate, predictions=[curve], quantity="contrast", axes=axes)
    x, y = points.lines[0].get_data()
    se = curve.values["contrast_se"]
    bars = points.lines[2][0].get_segments()
    np.testing.assert_array_equal(
        bars, [[(t, v - e), (t, v + e)] for t, v, e in zip(x, y, se, strict=True)]
    )
    channel.send(
        (list(x), list(y), axes.get_xlabel(), axes.get_legend().get_title().get_text())
    )
    plt.close(figure)


def paired_prediction(channel, root, key):
    run = api.load(key, store=root)
    channel.send(
        api.attach(run, api.predict(run, model=dict(law="measured"), reference=None))
    )


class ExtendedMeasurements(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())) / "objects-root"

    def test_joint_prefix_stream_and_offline_uses(self):
        from tests.cdo_support import state_plan as gse_plan

        for experiment in ("states", "spectra"):
            with self.subTest(experiment=experiment):
                plan = gse_plan(seed=231)
                if experiment == "spectra":
                    plan = api.plan(
                        plan.generation,
                        experiment,
                        sequence=plan.sequence,
                        measurements=dict(coordinate="raw", fields=["energies"]),
                    )
                other = replace(plan, sequence=replace(plan.sequence, stream=4))

                def sample(spec, stop, workers=1):
                    return api.save(
                        api.sample(
                            spec,
                            indices=range(1, stop + 1),
                            workers=workers,
                            store=self.root,
                        ),
                        store=self.root,
                    )

                a = sample(plan, 2)
                b = api.save(
                    api.continue_sequence(a, sequence=plan.sequence, count=3),
                    store=self.root,
                )
                c = sample(other, 3, 2)
                prefix = api.save(api.pool([b, a]), store=self.root)
                with self.assertRaises(ValueError):
                    api.pool([prefix, api.pool([c, a])])
                pooled = fresh_process(combine_jobs, self.root, [c.id, prefix.id])
                run = api.load(pooled, store=self.root)
                self.assertEqual(
                    fresh_process(read_only, self.root, pooled), decoded(run)
                )
                direct = api.save(
                    api.pool([sample(plan, 5, 2), sample(other, 3)]), store=self.root
                )
                reverse = api.save(api.pool([a, b, c]), store=self.root)
                for expected in (direct, reverse):
                    self.assertEqual(run.membership, expected.membership)
                    self.assertEqual(decoded(run.rows), decoded(expected.rows))
                estimate_id = fresh_process(recompute_estimate, self.root, pooled)
                estimate = api.load(estimate_id, store=self.root)
                self.assertEqual(
                    decoded(estimate.payload), decoded(power(direct).payload)
                )
                if experiment == "spectra":
                    self.assertEqual(
                        decoded(estimate.payload), decoded(power(reverse).payload)
                    )
                    continue
                curve_id = fresh_process(paired_prediction, self.root, pooled)
                curve = api.load(curve_id, store=self.root)
                for expected in (direct, reverse):
                    comparison = api.predict(
                        expected, model=dict(law="measured"), reference=None
                    )
                    self.assertEqual(decoded(curve.payload), decoded(comparison.payload))
                F = (
                    abs(np.exp(-1j * run.energies[:, :, None] * curve.times).mean(axis=1))
                    ** 2
                )
                contrasts = run.populations[:, 0] - (1 + 4 * F) / 5
                np.testing.assert_allclose(
                    curve.values["contrast_se"],
                    contrasts.std(axis=0, ddof=1) / np.sqrt(8),
                    rtol=0,
                    atol=2e-14,
                )
                x, y, label, title = fresh_process(
                    draw_states, self.root, estimate_id, curve_id
                )
                np.testing.assert_array_equal(x, curve.times)
                np.testing.assert_array_equal(y, curve.values["contrast"])
                self.assertIn("1/E", label)
                self.assertIn("8/8", title)
                self.assertEqual(
                    fresh_process(write_tables, self.root, [estimate_id, curve_id]), 2
                )
                for result in (estimate, curve):
                    reader = "import csv,json,sys\nwith open(sys.argv[1]) as f:print(json.dumps(list(csv.DictReader(f))))"
                    rows = json.loads(
                        subprocess.check_output(
                            [
                                sys.executable,
                                "-I",
                                "-B",
                                "-S",
                                "-c",
                                reader,
                                self.root / f"{result.id}.csv",
                            ]
                        )
                    )
                    counts = {}
                    for row in rows:
                        key = row["quantity"]
                        pos = counts.get(key, 0)
                        counts[key] = pos + 1
                        self.assertEqual(row["id"], result.id)
                        self.assertEqual(row["parent_id"], run.id)
                        self.assertEqual(
                            (row["unit"], row["time_unit"], row["energy_unit"]),
                            ("1", "1/E", "E"),
                        )
                        self.assertEqual(
                            float(row["time"]), result.times[pos % len(result.times)]
                        )
                        value = result.values[key].flat[pos]
                        if np.isnan(value):
                            self.assertIn(
                                row["status"], ("unavailable", "unresolved_leakage")
                            )
                            self.assertFalse(row["value"])
                        else:
                            self.assertEqual(float(row["value"]), value)
                            self.assertEqual(
                                row["status"], "ok" if np.isfinite(value) else "divergent"
                            )
                        errors = result.values.get(key + "_se")
                        if errors is None:
                            self.assertEqual(row["se_status"], "not_applicable")
                        elif np.isfinite(errors.flat[pos]):
                            self.assertEqual(float(row["se"]), errors.flat[pos])
                        else:
                            self.assertEqual(row["se_status"], "unavailable")
                    self.assertEqual(
                        counts,
                        {
                            k: v.size
                            for k, v in result.values.items()
                            if not k.endswith(("_se", "_spread"))
                        },
                    )

    def test_diagnostics_storage_and_supplements(self):
        import matplotlib.pyplot as plt

        plan = state_plan()
        with (
            patch("rmtpy.plans.shutil.disk_usage") as usage,
            patch.object(sampling, "draw", side_effect=AssertionError),
        ):
            usage.return_value.free = 0
            with self.assertRaises(OSError):
                api.sample(plan, indices=[1], workers=1, store=self.root)
        run = api.save(api.sample(plan, indices=[1, 2, 3], workers=1), store=self.root)
        row = run.rows[0]
        for field in ("populations", "leakage", "norm_error"):
            values = getattr(row, field).copy()
            values.flat[-1] += 0.1
            with self.assertRaises(ValueError):
                sampling._validate_observation(plan, replace(row, **{field: values}))
        result = api.estimate(
            run,
            statistic=dict(kind="power", single=2, times=TIMES, window=None),
            uncertainty="delete_draw",
        )
        estimate = api.load(api.attach(run, result), store=self.root)
        figure, axis = plt.subplots()
        self.addCleanup(plt.close, figure)
        line = api.plot(estimate, predictions=[], axes=axis)[-1]
        np.testing.assert_array_equal(line.get_ydata(), estimate.extra["single"])
        path = self.root / "full.csv"
        api.export(estimate, selection="all_series", destination=path)
        with path.open() as f:
            rows = list(csv.DictReader(f))
        for key in ("ordinary", "connected", "plugin", "single"):
            np.testing.assert_array_equal(
                [float(r["value"]) for r in rows if r["quantity"] == key],
                estimate.payload[key],
            )
        with self.assertRaises(ValueError):
            api.predict(
                run, model=dict(law="measured", reference_id="a" * 64), reference=run
            )
