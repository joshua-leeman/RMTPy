import atexit
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from rmtpy import api, sampling
from rmtpy.families import states
from slurm.configuration import ScientificSpec

GRID = [0.0, 0.25, 1.0, -0.25, 1.0, 2.0, 0.75]
GSE = dict(name="GSE", N=6, seed=231, stream=0, dtype="complex128", max_degree=0)
MEASUREMENTS = dict(
    fields=["energies", "populations"],
    coordinate="raw",
    initial=1,
    times=GRID,
    tile=3,
    evolution="native",
)


def request(store, **changes):
    defaults = dict(
        simulation="states",
        ensemble=GSE,
        simulation_arguments=MEASUREMENTS,
        realizs=3,
        tasks=2,
        directory=store,
        plot=False,
    )
    return ScientificSpec.create(**(defaults | changes))


def size(path):
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def observe_process():
    arguments = sys.orig_argv
    stage = arguments[3] if "slurm.runtime" in arguments else "reopen"
    workspace = Path(os.environ["WORKSPACE"])
    rank = os.environ.get("SLURM_PROCID", "")
    events = []
    from rmtpy import solves
    from rmtpy.families import resonances

    draw, solve = sampling.draw, states.eigensystem

    def observe_draw(*args, **kwargs):
        events.append(["draw", kwargs["index"]])
        return draw(*args, **kwargs)

    def observe_solve(*args, **kwargs):
        events.append(["solve", kwargs["vectors"]])
        return solve(*args, **kwargs)

    pole_solve = resonances.solve

    def observe_poles(*args, **kwargs):
        events.append(["opening", kwargs["multiplier"]])
        return pole_solve(*args, **kwargs)

    resonances.solve = observe_poles
    sampling.draw = observe_draw
    states.eigensystem = solves.eigensystem = observe_solve
    if os.environ["SLURM_JOB_ID"] == "generated39":
        tiles = states._population_tiles

        def reverse_tiles(*args, **kwargs):
            for source, interval, block in reversed(list(tiles(*args, **kwargs))):
                events.append(["tile", interval.start, interval.stop])
                yield source, interval, block

        states._population_tiles = reverse_tiles
    record = dict(
        argv=arguments,
        executable=sys.executable,
        pid=os.getpid(),
        job=os.environ["SLURM_JOB_ID"],
        rank=rank,
        tasks=int(os.environ["SLURM_NTASKS"]),
        stage=stage,
        events=events,
        workspace_visible=workspace.exists(),
    )
    if stage == "merge":
        record["stage_bytes"] = size(workspace)

    @atexit.register
    def finish():
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        record["peak_bytes"] = peak if sys.platform == "darwin" else peak * 1024
        output = Path(os.environ["TRACE"]) / f"{stage}{rank}.json"
        output.write_text(json.dumps(record))


def local_launcher(folder, workspace, tasks):
    launcher = folder / "srun"
    launcher.write_text(
        "#!/bin/bash\nset -eu\n"
        'printf "%s\\n" "$0" "$$" "$@" > "$TRACE/launcher"\n'
        "for ((i=SLURM_NTASKS-1; i>=0; i--)); do\n"
        '    SLURM_PROCID="$i" "$@"\n'
        "done\n"
    )
    python = folder / "python"
    python.write_text(
        "#!/bin/bash\n"
        '"$INTERPRETER" "$@"\n'
        "status=$?\n"
        'echo "$3 ${SLURM_PROCID:-} $status" >> "$TRACE/status"\n'
        'exit "$status"\n'
    )
    for program in (python, launcher):
        program.chmod(0o700)
    for utility in ("uname", "file"):
        if path := shutil.which(utility):
            (folder / utility).symlink_to(path)
    (folder / "sitecustomize.py").write_text(
        "import sys\n"
        'if "slurm.runtime" in sys.orig_argv or "slurm.spectra" in sys.orig_argv:\n'
        "    from tests.test_state_workers import observe_process\n"
        "    observe_process()\n"
    )
    environment = {
        name: value
        for name, value in os.environ.items()
        if name not in ("BASH_ENV", "ENV", "RMTPY_SLURM_PROFILE_FILE")
        and not name.startswith(("BASH_FUNC_", "SLURM_"))
    }
    environment.update(
        PATH=str(folder),
        PYTHONPATH=os.pathsep.join(
            (str(folder), str(Path(__file__).resolve().parents[1]))
        ),
        INTERPRETER=sys.executable,
        SLURM_JOB_ID=workspace.name,
        SLURM_NTASKS=str(tasks),
        SLURM_SUBMIT_DIR=str(folder),
        WORKSPACE=str(workspace),
        TRACE=str(folder),
    )
    assert shutil.which("srun", path=environment["PATH"]) == str(launcher)
    assert shutil.which("python", path=environment["PATH"]) == str(python)
    return environment


def generated(root, label, spec):
    folder = root / label
    folder.mkdir()
    store = Path(spec.directory)
    workspace = store / ".rmtpy-slurm" / label
    environment = local_launcher(folder, workspace, spec.tasks)
    manifest = spec.manifest
    script = folder / "job.slurm"
    measurements = dict(manifest.measurements)
    measurements.pop("binding", None)
    if spec.plot_arguments:
        key = "power" if manifest.plan().experiment == "resonances" else "histogram"
        measurements[key] = spec.plot_arguments
    command = [
        sys.executable,
        "-B",
        "-m",
        "slurm",
        "--simulation",
        manifest.plan().experiment,
        "--ensemble",
        json.dumps(manifest.ensemble),
        "--simulation-args",
        json.dumps(measurements),
        "--directory",
        str(store),
        *([] if spec.plot else ["--no-plot"]),
        "--output",
        str(script),
        "--tasks-per-node",
        str(spec.tasks),
    ]
    if manifest.prefix:
        command.extend(
            ["--prefix", manifest.prefix, "--realizs", str(spec.total_realizs)]
        )
    else:
        command.extend(["--indices", *map(str, reversed(spec.indices))])
    processes = []
    for argv in (command, ["/bin/bash", str(script)]):
        with subprocess.Popen(
            argv,
            cwd=folder,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as process:
            stdout, stderr = process.communicate()
            if process.returncode:
                raise AssertionError(f"{argv}: {stderr}")
            processes.append(
                dict(
                    argv=argv,
                    pid=process.pid,
                    status=process.returncode,
                    stdout=stdout,
                    stderr=stderr,
                )
            )
    assert not workspace.exists()
    run = api.load(Path(stdout.splitlines()[-1]).name, store=store)
    assert run.plan == manifest.plan()
    assert len(run.receipts) == spec.tasks
    path, pid, *worker = (folder / "launcher").read_text().splitlines()
    assert path == str(folder / "srun")
    assert worker == [
        "python",
        "-m",
        "slurm.runtime",
        "worker",
        "--work-dir",
        str(workspace),
    ]
    reverse = list(reversed(range(spec.tasks)))
    actual = (folder / "status").read_text().splitlines()
    assert actual == ["prepare  0", *(f"worker {i} 0" for i in reverse), "merge  0"]
    records = []
    for name in ["prepare", *(f"worker{i}" for i in reverse), "merge", "reopen"]:
        record = json.loads((folder / f"{name}.json").read_text())
        assert record["job"] == label and record["tasks"] == spec.tasks
        assert Path(record["executable"]).samefile(sys.executable)
        expected = []
        if name.startswith("worker"):
            rank = int(record["rank"])
            receipt = run.receipts[rank]
            assert receipt.worker == rank and receipt.indices == spec.assigned_indices(
                rank
            )
            assert tuple(row.index for row in receipt.observations) == receipt.indices
            assert json.loads(receipt.attempt)["job_id"] == label
            assert json.loads(receipt.attempt).get("prefix") == manifest.prefix
            for index in receipt.indices:
                expected.append(["draw", index])
                if run.plan.experiment == "resonances":
                    if run.plan.generation.law == "Poisson":
                        expected.append(["solve", True])
                    expected.extend(["opening", m] for m in run.plan.multipliers)
                else:
                    expected.append(["solve", True])
                if label == "generated39":
                    expected.extend([["tile", 6, 7], ["tile", 3, 6], ["tile", 0, 3]])
        assert record["events"] == expected
        if name == "reopen":
            assert not record["workspace_visible"] and run.id in record["argv"]
        records.append(record)
    assert len({r["pid"] for r in records}) == len(records)
    return run, dict(
        processes=processes,
        launcher=dict(path=path, pid=int(pid), argv=worker),
        commands=records,
        statuses=actual,
        ranks=[r.indices for r in run.receipts],
        published_bytes=size(store / "objects" / run.id),
        capacity=api.capacity(run.plan, workers=1, count=len(run.rows)),
    )


def compare_rows(run, serial):
    assert run.membership == serial.membership
    assert run.plan == serial.plan
    for row, control in zip(run.rows, serial.rows, strict=True):
        for name, value in vars(row).items():
            target = getattr(control, name)
            if isinstance(value, np.ndarray):
                np.testing.assert_array_equal(value, target, strict=True)
            else:
                assert value == target


def layouts(root):
    from tests.test_state_worker_science import compare_statistics, dense_control

    store = root / "state runs"
    reports = {}

    def record(name, run):
        measured = api.predict(run, model={"law": "measured"}, reference=None)
        prediction = api.attach(run, measured)
        saved = api.load(prediction, store=store)
        assert saved.parent_id == run.id and saved.reference_ids == ()
        entry = reports.setdefault(name, {})
        entry.update(
            parent=run.id,
            prediction=prediction,
            indices=[r.index for r in run.rows],
            parents=run.parents,
            store_bytes=size(store),
        )
        if list(run.plan.times) == GRID:
            entry["dense"] = dense_control(run)
        else:
            entry["contrast_status"] = saved.point_status("contrast").tolist()
            assert entry["contrast_status"] == ["ok"] * len(GRID) + ["phase_unresolved"]

    def compare(name, run):
        serial = api.save(
            api.sample(run.plan, indices=[r.index for r in run.rows], workers=1),
            store=store,
        )
        compare_rows(run, serial)
        record(name, run)
        reports[name]["arrays"] = compare_statistics(run, serial)
        if name in ("generated39", "generated36", "three", "prefix14", "first16"):
            record(f"serial{len(run.rows)}", serial)
        (root / "jobs.json").write_text(json.dumps(reports, indent=2))
        return run

    def job(name, tasks, **settings):
        spec = request(store, tasks=tasks, **settings)
        run, reports[name] = generated(root, name, spec)
        return compare(name, run)

    def pool(name, first, second):
        result = api.save(api.pool([second, first]), store=store)
        assert result.parents == (second.id, first.id)
        return compare(name, api.load(result.id, store=store))

    prefix = job("prefix14", 2, realizs=14)
    tail = job("tail25", 3, realizs=25, prefix=prefix.id)
    assert [r.index for r in tail.rows] == list(range(15, 40))
    continued = pool("continued39", prefix, tail)
    complete = job("generated39", 4, realizs=39)
    compare_rows(complete, continued)
    assert [len(r.indices) for r in complete.receipts] == [10, 10, 10, 9]
    first = job("first16", 2, realizs=16)
    second = job("second20", 3, realizs=None, indices=range(17, 37))
    pooled = pool("pooled36", first, second)
    complete = job("generated36", 5, realizs=36)
    compare_rows(complete, pooled)
    assert [len(r.indices) for r in complete.receipts] == [8, 7, 7, 7, 7]
    three = job("three", 5)
    assert [len(r.indices) for r in three.receipts] == [1, 1, 1, 0, 0]
    eight = pool("extended8", three, job("next5", 2, realizs=5, prefix=three.id))
    fourteen = pool("extended14", eight, job("next6", 3, realizs=6, prefix=eight.id))
    compare_rows(fourteen, prefix)
    job(
        "late8",
        3,
        realizs=8,
        simulation_arguments=MEASUREMENTS | dict(times=[*GRID, 1e8]),
    )
    sparse = dict(realizs=None, indices=[2**63 + 3, 1, 7])
    for label, ensemble, settings in (
        ("single", dict(dtype="complex64"), dict(initial=2)),
        ("mixed", dict(dtype="complex64"), dict(evolution="mixed")),
        ("mixed64", {}, dict(evolution="mixed", tile=2)),
        ("poisson", dict(name="Poisson", eigvec_ensemble_flag="GSE"), {}),
        ("syk", dict(name="SYK", N=8, q=4, parity=False), {}),
    ):
        job(
            label,
            2,
            ensemble=GSE | ensemble,
            simulation_arguments=MEASUREMENTS | settings,
            **sparse,
        )
    return reports


class StateWorkers(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.store = self.root / "state results"
        self.stage = self.root / "workspace"

    def test_generated_layouts(self):
        layouts(self.root)
        recorded_failure(self.root)

    def test_local_plot_reopens_the_exact_run(self):
        from slurm.runtime import run_local

        spec = request(self.store, plot=True)
        result = run_local(spec, workspace=self.stage)
        self.assertFalse(self.stage.exists())
        run = api.load(result.name, store=self.store)
        self.assertEqual(run.plan, spec.manifest.plan())
        (figure,) = self.store.glob("*.png")
        self.assertTrue(figure.read_bytes().startswith(b"\x89PNG"))
        self.assertEqual(api.load(figure.stem, store=self.store).parent_id, run.id)

    def test_assignment_and_clock_roundtrip(self):
        spec = request(self.store, realizs=None, indices=[3, 2**63 + 1, 1])
        self.assertEqual(spec.indices, (1, 3, 2**63 + 1))
        self.assertEqual(ScientificSpec.from_json(spec.to_json()), spec)
        plan = spec.manifest.plan()
        self.assertEqual(plan.times, tuple(GRID))
        self.assertEqual(plan.id, request(self.store, tasks=5).manifest.plan_id)
        for field, value in (
            ("plan_id", "other"),
            ("basis", "other"),
            ("time_unit", "seconds"),
            ("precision", "float32"),
            ("realizs", 2),
            ("indices", [1, 1, 2]),
            ("indices", [1, 3, 2]),
            ("indices", [1, 2, False]),
        ):
            changed = spec.to_dict()
            changed["manifest"][field] = value
            with (
                self.subTest(field=field, value=value),
                self.assertRaises((TypeError, ValueError)),
            ):
                ScientificSpec.from_dict(changed)
        for settings in (
            dict(fields=["energies"]),
            dict(coordinate="fit"),
            dict(tile=0),
            dict(evolution="single"),
            dict(initial=True),
            dict(initial=4),
            dict(times=[True, 1.5]),
            dict(times=[2**53 + 1]),
            dict(times=[[1]]),
            dict(times=[1.0, float("inf")]),
            dict(times=[]),
            dict(time_unit="1/E"),
        ):
            with (
                self.subTest(settings=settings),
                self.assertRaises((TypeError, ValueError)),
            ):
                request(self.store, simulation_arguments=MEASUREMENTS | settings)
        for field in ("times", "initial", "coordinate", "fields"):
            settings = MEASUREMENTS.copy()
            del settings[field]
            with self.subTest(field=field), self.assertRaises(ValueError):
                request(self.store, simulation_arguments=settings)
        with self.assertRaisesRegex(TypeError, "compound"):
            request(self.store, compound={})
        self.assertFalse(self.store.exists())

    def test_named_prefix_is_validated_without_drawing(self):
        from slurm.runtime import prepare_workspace

        plan = request(self.store).manifest.plan()

        def save(indices):
            return api.save(
                api.sample(plan, indices=indices, workers=1), store=self.store
            )

        first = save([1, 2])
        sparse = save([1, 3])
        joined = api.save(api.pool([first, save([3])]), store=self.store)
        prediction = api.attach(
            first, api.predict(first, model={"law": "measured"}, reference=None)
        )
        with patch.object(
            sampling, "draw", side_effect=AssertionError("Unexpected draw")
        ):
            tail = request(self.store, prefix=joined.id)
            self.assertEqual(tail.indices, (4, 5, 6))
            with self.assertRaises(ValueError):
                api.pool([joined, sparse])
            for options in (
                dict(prefix=sparse.id),
                dict(prefix=prediction),
                dict(prefix="recent"),
                dict(prefix="0" * 64),
                dict(realizs=None, indices=[4]),
                dict(ensemble=GSE | dict(seed=247)),
                dict(ensemble=GSE | dict(stream=11)),
                dict(ensemble=GSE | dict(dtype="complex64")),
                dict(simulation_arguments=MEASUREMENTS | dict(tile=4)),
                dict(simulation_arguments=MEASUREMENTS | dict(initial=0)),
                dict(simulation_arguments=MEASUREMENTS | dict(times=GRID[::-1])),
                dict(simulation_arguments=MEASUREMENTS | dict(evolution="mixed")),
                dict(simulation="spectra", simulation_arguments={}),
            ):
                with (
                    self.subTest(options=options),
                    self.assertRaises((ValueError, FileNotFoundError)),
                ):
                    request(self.store, **(dict(prefix=joined.id) | options))
            with (
                patch.object(sampling, "environment", return_value=()),
                self.assertRaisesRegex(ValueError, "environment"),
            ):
                prepare_workspace(self.stage, tail)
            for substitution in (dict(indices=[5, 6, 7]), dict(prefix=first.id)):
                changed = tail.to_dict()
                changed["manifest"].update(substitution)
                with (
                    self.subTest(substitution=substitution),
                    self.assertRaisesRegex(ValueError, "indices"),
                ):
                    prepare_workspace(self.stage, ScientificSpec.from_dict(changed))
            self.assertFalse(self.stage.exists())

    def test_capacity_and_unbound_reference(self):
        from slurm.runtime import WORKSPACE_MARKER, load_spec, prepare_workspace

        spec = request(self.store)
        with patch.object(
            sampling, "draw", side_effect=AssertionError("Unexpected draw")
        ):
            with patch("slurm.runtime.shutil.disk_usage") as capacity:
                capacity.return_value.free = 1
                with self.assertRaises(OSError):
                    prepare_workspace(self.stage, spec)
                self.assertFalse(self.stage.exists())
            prepare_workspace(self.stage, spec)
            marker = self.stage / WORKSPACE_MARKER
            job = json.loads(marker.read_text())
            for field in ("reference", "prefix"):
                marker.write_text(json.dumps(job | {field: "foreign"}))
                with self.subTest(field=field), self.assertRaises(ValueError):
                    load_spec(self.stage)


def recorded_failure(root):
    spec = request(
        root / "failure store",
        indices=[1, 2, 5],
        realizs=None,
        simulation_arguments=MEASUREMENTS | dict(times=[0.0, 0.25, 5e307]),
    )
    run, trace = generated(root, "overflow", spec)
    direct = api.sample(run.plan, indices=spec.indices, workers=1)
    compare_rows(run, direct)
    np.testing.assert_array_equal(run.valid, [False, True, True])
    assert run.rows[0].reason == "nonfinite_phase"
    assert np.isnan(run.rows[0].populations).all()
    estimate = api.estimate(
        run, statistic={"kind": "populations"}, uncertainty="delete_draw"
    )
    assert estimate.retained == 2
    statuses = estimate.point_status("survival").tolist()
    assert statuses == ["ok", "ok", "phase_unresolved"]
    return dict(
        trace,
        parent=run.id,
        failed=estimate.details["failed_rows"],
        retained=estimate.retained,
        statuses_survival=statuses,
    )
