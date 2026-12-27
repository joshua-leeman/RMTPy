import json
import os
import re
import shutil
import signal
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from rmtpy import api
from slurm.ensemble import ensemble_scripts, render_ensemble_script
from tests.test_ensemble_results import specification

LAUNCHER = """
import os, subprocess, sys
from pathlib import Path
args=sys.argv[1:]
assert args[:2]==["--kill-on-bad-exit=0", "--cpus-per-task="+os.environ["SLURM_CPUS_PER_TASK"]]
assert args[2:8]==["python","-B","-u","-m","slurm.ensemble_runtime","rank"]
args=args[2:]
ranks=list(reversed(range(int(os.environ["SLURM_NTASKS"]))))
children=[]
for rank in ranks:
    env=dict(os.environ,SLURM_PROCID=str(rank))
    if rank==0:
        env.update(__import__("json").loads(env["TEST_RANK_ENV"]))
    children.append(subprocess.Popen(args,env=env))
sys.exit(int(any([p.wait() for p in children])))
"""

PROBE = """
import os, time
from pathlib import Path

def prepare():
    from rmtpy import ensemble
    from slurm import ensemble_ranks
    original=ensemble._measure
    send=ensemble_ranks.send
    path=Path(os.environ["TEST_PROBE"])
    fault=os.environ["TEST_FAULT"]
    rank=int(os.environ["SLURM_PROCID"])

    def record(event,index):
        with (path / ("rank-"+str(os.getpid()))).open("a") as log:
            print(event,index,rank,time.monotonic_ns(),file=log)

    def measure(plan,selection,work,index,system):
        record("begin",index)
        if index==1 and fault in ("loss","failed","always"):
            if not (path / "once").exists() or fault=="always":
                (path/"once").touch()
                if fault=="loss":
                    os._exit(64)
                raise OSError("injected")
        if fault=="reverse" and index<=int(os.environ["SLURM_NTASKS"]):
            time.sleep(.08 if rank==0 else .02)
        value=original(plan,selection,work,index,system)
        record("end",index)
        return value

    def post(stream,data):
        if rank==0 and len(data)==3 and data[1]=="ok":
            if fault=="duplicate":
                send(stream,data)
            if fault=="trailing" and data[2]["index"]==7:
                send(stream,data)
                send(stream,data[0])
            if fault=="interrupted" and not (path/"once").exists():
                (path/"once").touch()
                stream.write(b'["partial')
                stream.flush()
                os._exit(74)
            if fault=="foreign":
                data[0][-1]+=1
            if fault=="corrupt":
                data[2]["checksum"]="0"*64
        send(stream,data)
    ensemble._measure=measure
    ensemble_ranks.send=post

if "SLURM_PROCID" in os.environ:
    prepare()
"""


class LocalRanks:
    def __init__(self, root, probe=PROBE):
        self.folder = root / "launcher"
        self.folder.mkdir()
        launcher = self.folder / "srun"
        launcher.write_text("#!" + sys.executable + "\n" + LAUNCHER)
        launcher.chmod(0o700)
        (self.folder / "python").symlink_to(sys.executable)
        (self.folder / "sitecustomize.py").write_text(probe)
        for utility in ("uname", "file", "sw_vers"):
            if path := shutil.which(utility):
                (self.folder / utility).symlink_to(path)

    def run(self, script, *, job=21, fault="", rank=None, changes=None, fail=False):
        self.trace = self.folder / str(job)
        self.trace.mkdir()
        env = {
            name: value
            for name, value in os.environ.items()
            if name not in ("BASH_ENV", "ENV")
            and not name.startswith(("BASH_FUNC_", "SLURM_"))
        }

        def setting(name):
            return re.search(r"^#SBATCH --" + name + r"=([0-9]+)", script, re.MULTILINE)[
                1
            ]

        env.update(
            PATH=str(self.folder),
            PYTHONPATH=os.pathsep.join((str(self.folder), str(Path.cwd()))),
            SLURM_JOB_NUM_NODES="1",
            SLURM_JOB_ID=str(job),
            SLURM_SUBMIT_DIR=str(Path.cwd()),
            SLURM_NTASKS=setting("ntasks"),
            SLURM_CPUS_PER_TASK=setting("cpus-per-task"),
            SLURM_MEM_PER_NODE=setting("mem"),
            TEST_PROBE=str(self.trace),
            TEST_FAULT=fault,
            TEST_RANK_ENV=json.dumps(rank or {}),
        )
        env.update(changes or {})
        if (
            shutil.which("srun", path=env["PATH"]) != str(self.folder / "srun")
            or shutil.which("python", path=env["PATH"]) != str(self.folder / "python")
            or not (self.folder / "python").samefile(sys.executable)
        ):
            raise AssertionError("Unexpected local commands")
        with subprocess.Popen(
            ["/bin/bash"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
            env=env,
            text=True,
        ) as process:
            try:
                output, errors = process.communicate(script, timeout=75)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                raise
        if "Error in sitecustomize" in errors:
            raise AssertionError(errors)
        if fail:
            if not process.returncode or output.strip():
                raise AssertionError((output, errors))
            return errors
        if process.returncode:
            raise AssertionError(errors)
        return json.loads(output)

    def events(self, stage):
        rows = []
        for path in sorted(self.trace.glob("rank-*")):
            for line in path.read_text().splitlines():
                event, index, rank, t = line.split()
                if stage == event:
                    rows.append((int(index), int(rank), int(t), path.name))
        return sorted(rows)


class GeneratedEnsemble(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.stand = LocalRanks(root)
        self.store, self.work = root / "results", root / "selected 'scratch $bucket"
        self.store.mkdir()
        self.work.mkdir()
        self.plan = specification("delays")
        self.options = dict(store=self.store, scratch=self.work, count=7)
        self.schedule = api.plan_ensemble(self.plan, workers=2, **self.options)

    def test_reverse_ranks_and_saved_receipt(self):
        schedule = api.plan_ensemble(
            self.plan, workers=2, retention="receipt", **self.options
        )
        fresh, continuation = ensemble_scripts(schedule)
        expected = api.ensemble(self.plan, **self.options)
        report = self.stand.run(fresh, fault="reverse")
        self.assertEqual(report["id"], expected.id)
        self.assertEqual(report["execution"]["attempts"], 7)
        seen = self.stand.events("begin")
        end = self.stand.events("end")
        self.assertEqual(
            [(i, r) for i, r, *_ in seen], [(i, (i - 1) % 2) for i in range(1, 8)]
        )
        self.assertLess(max(seen[0][2], seen[1][2]), min(end[0][2], end[1][2]))
        again = self.stand.run(continuation, job=22)
        self.assertEqual(again["id"], expected.id)
        self.assertEqual(again["execution"]["attempts"], 0)
        self.assertEqual(self.stand.events("begin"), [])

    def test_one_rank(self):
        reference = api.ensemble(self.plan, **self.options)
        schedule = api.plan_ensemble(self.plan, workers=1, **self.options)
        result = self.stand.run(render_ensemble_script(schedule))
        self.assertEqual(result["id"], reference.id)
        self.assertEqual(list(self.work.iterdir()), [])

    def test_lost_rank_reuses_unaffected_receipt(self):
        schedule = api.plan_ensemble(
            self.plan, workers=2, budget=dict(max_attempts=8), **self.options
        )
        report = self.stand.run(render_ensemble_script(schedule), fault="loss")
        result = api.load(report["id"], store=self.store)
        self.assertEqual(report["execution"]["attempts"], 8)
        self.assertEqual(report["execution"]["steps"], 2)
        self.assertEqual(result.metadata["retries"], [["worker", 1]])
        self.assertEqual(
            [i for i, *_ in self.stand.events("begin")], [1, 1, 2, 3, 4, 5, 6, 7]
        )
        self.assertEqual(result.values, api.ensemble(self.plan, **self.options).values)

    def test_attempt_ceiling_across_reversed_ranks_and_continuation(self):
        expected = api.ensemble(self.plan, **self.options)
        script = render_ensemble_script(self.schedule, max_attempts=7)
        self.stand.run(script, fault="always", fail=True)
        self.assertEqual([i for i, *_ in self.stand.events("begin")], [1, 2])
        (path,) = self.work.glob("*/checkpoint.json")
        saved = path.read_bytes()
        self.assertEqual(json.loads(saved)["state"]["waiting"][0]["index"], 2)
        for n in (5, 6):
            script = render_ensemble_script(self.schedule, resume=True, max_attempts=n)
            outcome = self.stand.run(script, job=21 + n, fail=n == 5)
            if n == 5:
                self.assertFalse(self.stand.events("begin"))
                self.assertEqual(path.read_bytes(), saved)
            else:
                self.assertEqual(
                    [i for i, *_ in self.stand.events("begin")], [1, 3, 4, 5, 6, 7]
                )
                obj = api.load(outcome["id"], store=self.store)
                self.assertEqual(obj.values, expected.values)
                self.assertEqual(outcome["execution"]["reused"], 1)
        self.assertFalse(list(self.work.iterdir()))

    def test_zero_and_repeated_failure(self):
        for retries in (0, 1):
            with self.subTest(retries=retries):
                schedule = api.plan_ensemble(
                    self.plan, workers=2, retries=retries, **self.options
                )
                self.stand.run(
                    render_ensemble_script(schedule),
                    job=31 + retries,
                    fault="always",
                    fail=True,
                )
                self.assertEqual(
                    [i for i, *_ in self.stand.events("begin")], [1] * (retries + 1) + [2]
                )
                self.assertEqual([i for i, *_ in self.stand.events("end")], [2])
                recovered = api.ensemble(
                    self.plan, **self.options, resume=True, max_attempts=6
                )
                self.assertEqual(
                    recovered.metadata["retries"], [["worker", 1]] * (retries + 1)
                )

    def test_duplicate_wrong_index_and_corruption_cannot_publish(self):
        for job, fault in enumerate(("duplicate", "foreign", "corrupt"), 50):
            with self.subTest(fault=fault):
                schedule = api.plan_ensemble(
                    self.plan, workers=2, **(self.options | dict(count=job - 47))
                )
                errors = self.stand.run(
                    render_ensemble_script(schedule), job=job, fault=fault, fail=True
                )
                self.assertIn("ValueError", errors)
                self.assertFalse(list(self.store.iterdir()))
                self.assertFalse(list(self.work.glob("step-*")))
                self.assertEqual(len(list(self.work.glob("*/checkpoint.json"))), job - 49)

    def test_rank_environment_checked_before_first_draw(self):
        for job, overrides in enumerate(
            (
                dict(SLURM_JOB_ID="2"),
                dict(OMP_NUM_THREADS="2"),
                dict(SLURM_CPUS_PER_TASK="9"),
            ),
            60,
        ):
            s = api.plan_ensemble(
                self.plan, workers=2, retries=0, **(self.options | dict(count=job - 56))
            )
            self.stand.run(render_ensemble_script(s), job=job, rank=overrides, fail=True)
            self.assertFalse(self.stand.events("begin"))
            self.assertFalse(list(self.store.iterdir()))

    def test_bound_script_and_outer_allocation(self):
        script = render_ensemble_script(self.schedule)
        damaged = script.replace('"count":7', '"count":8')
        self.assertNotEqual(damaged, script)
        self.assertIn("Modified job", self.stand.run(damaged, fail=True))
        for job, override in enumerate(
            (
                dict(SLURM_JOB_NUM_NODES="2"),
                dict(SLURM_NTASKS="3"),
                dict(SLURM_CPUS_PER_TASK="0"),
                dict(SLURM_MEM_PER_NODE="1"),
                dict(SLURM_JOB_END_TIME="1"),
            ),
            30,
        ):
            self.stand.run(script, job=job, changes=override, fail=True)
            self.assertFalse(self.stand.events("begin"))
        self.assertFalse(list(self.work.iterdir()))

    def test_plan_with_threads_precision_and_spacing(self):
        from tests.delay_views import plan

        p = plan(energies=(0.0,), multipliers=(1.0,))
        opts = self.options | dict(
            count=4,
            statistic=dict(
                kind="delays",
                observable="adjusted",
                edges=[0.5, 1.0, 2.0, 4.0],
                indices=[1],
                reference=[2, 3, 4],
                transmission="independent",
                model="mean",
                estimator="distinct",
                spacing=[[1.0], [2.0], [4.0], [8.0]],
            ),
            precision=dict(method="normal", quantity="m0_T_0", positions=[0], units="1"),
        )
        schedule = api.plan_ensemble(p, workers=1, threads=2, **opts)
        expected = api.execute_ensemble(schedule)
        self.assertIsNotNone(expected.values["m0_T_0"]["se"][0])
        result = self.stand.run(render_ensemble_script(schedule))
        self.assertEqual(result["id"], expected.id)
        self.assertEqual(set(result["execution"]["threads"].values()), {2})
        self.assertIsInstance(expected.metadata["statistic"]["spacing"], dict)

    def test_trailing_duplicate_does_not_commit_last_batch(self):
        fresh = render_ensemble_script(self.schedule)
        failure = self.stand.run(fresh, fault="trailing", fail=True)
        self.assertIn("Unexpected trailing rank receipt", failure)
        (path,) = self.work.glob("*/checkpoint.json")
        saved = path.read_bytes()
        self.assertLess(json.loads(saved)["state"]["completed"], 7)
        retry = render_ensemble_script(self.schedule, resume=True, max_attempts=0)
        self.stand.run(retry, job=22, fail=True)
        self.assertEqual(saved, path.read_bytes())
        self.assertFalse(list(self.store.iterdir()))

    def test_truncated_reply_restarts_only_missing_rank(self):
        report = self.stand.run(
            render_ensemble_script(self.schedule), fault="interrupted"
        )
        self.assertEqual(
            [i for i, *_ in self.stand.events("begin")], [1, 1, 2, 3, 4, 5, 6, 7]
        )
        self.assertEqual(report["execution"]["steps"], 2)
        self.assertEqual(report["execution"]["attempts"], 8)
        result = api.load(report["id"], store=self.store)
        self.assertEqual(result.values, api.ensemble(self.plan, **self.options).values)
