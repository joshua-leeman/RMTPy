import math
import re
import shlex

from rmtpy import ensemble_resources, ensemble_timing
from rmtpy.draws import unsigned
from rmtpy.ensemble_store import CapacityError, encode, identity

from .cluster import SlurmConfig

MIB = 1024**2


def memory_mib(value):
    match = re.fullmatch(r"([1-9][0-9]*)([MGT]?)[Bb]?", value)
    if match is None:
        raise ValueError("Use a positive whole number of MiB, GiB or TiB")
    return int(match[1]) * {"": 1, "M": 1, "G": 1024, "T": 1024**2}[match[2]]


def transport(workers, block):
    paths = 2 * workers + 2 if workers else 0
    return dict(inodes=paths, bytes=block * paths)


def allocation(schedule, config, resume, max_attempts):
    schedule.verify()
    if type(resume) is not bool:
        raise ValueError("Specify whether to resume")
    choice = schedule.selected
    workers = choice["workers"]
    threads = choice["threads"]
    limits = schedule.limits
    budget = limits["budget"]
    if config is None:
        cores = (
            min(4, limits["cores"]) if "core_seconds" not in budget else workers * threads
        )
        config = SlurmConfig(
            tasks_per_node=workers, cpus_per_task=max(threads, cores // workers)
        )
    if config.nodes != 1 or config.tasks != workers or config.cpus_per_task < threads:
        raise ValueError("Use one node, one task per worker and enough CPUs per task")
    cores = config.tasks * config.cpus_per_task
    if cores > limits["cores"]:
        raise CapacityError("Allocation exceeds available or permitted cores")
    attempts = budget.get("max_attempts")
    if max_attempts is not None:
        max_attempts = unsigned(max_attempts, bits=64, name="max_attempts")
        if attempts is not None and attempts < max_attempts:
            raise ValueError("Cannot raise the planned attempt limit")
        attempts = max_attempts
    if not resume and attempts is not None and attempts < schedule.count:
        raise ValueError("Insufficient attempts for the planned work")
    wall = ensemble_resources.ceiling(limits, cores)
    seconds = config.seconds if wall is None else min(math.floor(wall), config.seconds)
    if seconds < 1 or (
        not resume and (choice.get("forecast_seconds") or 0) > seconds * 0.95
    ):
        raise CapacityError("Insufficient allocated wall or core time")
    cost = choice["cost"]
    overhead = transport(0 if attempts == 0 else workers, limits["scratch"]["block"])
    for k in ("bytes", "inodes"):
        explicit = budget.get("max_" + k)
        if explicit is not None and cost["peak_" + k] + overhead[k] > explicit:
            raise CapacityError(f"Insufficient {k} for ranks, recovery and publication")
    required = cost["memory"] + (256 if workers == 1 and attempts != 0 else 0) * MIB
    if attempts == 0:
        from rmtpy import ensemble, ensemble_grid

        task = schedule.request
        plan = ensemble_grid.restore_plan(task)
        spec, _ = ensemble.prepare(
            plan,
            count=schedule.count,
            scratch=task["scratch"],
            system=task["environment"],
            precision=task["precision"],
            memory=limits["memory"],
            **task["selection"],
        )
        required = ensemble_resources.estimate(
            plan, spec, 1, threads, limits, task["controls"]["retries"]
        )["memory"]
    reserve = limits["reserve"]
    mib = math.ceil(required / ((1 - reserve) * MIB))
    if config.memory is not None:
        mib = memory_mib(config.memory)
    elif "max_memory" in budget:
        mib = min(mib, budget["max_memory"] // MIB)
    if "max_memory" in budget and mib * MIB > budget["max_memory"]:
        raise MemoryError("Memory allocation exceeds explicit limit")
    if min(limits["memory"], math.floor(mib * MIB * (1 - reserve))) < required:
        raise MemoryError("Insufficient memory for coordinator and ranks")
    payload = dict(
        version=1,
        schedule=schedule.checksum,
        request=schedule.request,
        count=schedule.count,
        shortfall=schedule.shortfall,
        precision_shortfall=schedule.precision_shortfall,
        forecast=schedule.forecast,
        budget=budget,
        reserve=reserve,
        workers=workers,
        threads=threads,
        cpus=config.cpus_per_task,
        seconds=seconds,
        memory_mib=mib,
        required_memory=required,
        attempts=attempts,
        resume=resume,
    )
    return config, payload


def render_ensemble_script(schedule, config=None, *, resume=False, max_attempts=None):
    config, job = allocation(schedule, config, resume, max_attempts)
    hours, remainder = divmod(job["seconds"], 3600)
    minutes, seconds = divmod(remainder, 60)
    log_root = config.log_directory.as_posix().rstrip("/")
    lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name={config.job_name}",
        "#SBATCH --nodes=1",
        f"#SBATCH --ntasks={config.tasks}",
        f"#SBATCH --ntasks-per-node={config.tasks}",
        f"#SBATCH --cpus-per-task={config.cpus_per_task}",
        f"#SBATCH --distribution={config.distribution}",
        f"#SBATCH --time={hours:02}:{minutes:02}:{seconds:02}",
        f"#SBATCH --mem={job['memory_mib']}M",
        f"#SBATCH --output={log_root}/%x_%j.out",
        f"#SBATCH --error={log_root}/%x_%j.err",
    ]
    for option, value in (
        ("partition", config.partition),
        ("mail-type", config.mail_type),
    ):
        if value is not None:
            lines.append(f"#SBATCH --{option}={value}")
    lines.extend(
        ["", "set -euo pipefail", "umask 077", "SECONDS=0", 'cd "$SLURM_SUBMIT_DIR"']
    )
    if config.module_purge:
        lines.append("module purge")
    lines.extend(f"module load {module}" for module in config.modules)
    if config.conda_env is not None:
        lines.append(f"conda activate {config.conda_env}")
    lines.extend(
        f"export {key}={v}" for key, v in ensemble_timing.settings(job["threads"]).items()
    )
    prefix = ["srun", "--kill-on-bad-exit=0", f"--cpus-per-task={config.cpus_per_task}"]
    if config.cpu_bind is not None:
        prefix.append(f"--cpu-bind={config.cpu_bind}")
    if config.use_numactl:
        prefix.extend(["numactl", f"--preferred-many={config.numa_policy}"])
    command = "python -B -u -m slurm.ensemble_runtime"
    key = identity(job)
    scratch = job["request"]["scratch"]
    if any(c in scratch for c in "\0\r\n"):
        raise ValueError("Use a single line scratch path")
    lines.extend(
        [
            "export MKL_DYNAMIC=FALSE OMP_DYNAMIC=FALSE OPENBLAS_DYNAMIC=FALSE",
            "export MPLBACKEND=Agg",
            f"scratch={shlex.quote(scratch)}",
            """started=$(python -IBS -c 'import sys, time; print(time.time()-int(sys.argv[1]))' "$SECONDS")""",
            f"printf '%s\\n' {shlex.quote(encode(job).decode())} |",
            f'  {command} coordinate {key} "$started" |',
            "  while IFS= read -r event; do",
            '    if [[ "$event" =~ ^step-[a-z0-9_]+$ ]]; then',
            '      step="$scratch/$event"',
            "      code=0",
            f'      {shlex.join(prefix)} {command} rank {key} "$step" "$started" {job["seconds"]} </dev/null >&2 || code=$?',
            '      (set -C; : > "$step/exit-$code")',
            "    else",
            "      printf '%s\\n' \"$event\"",
            "    fi",
            "  done",
            "",
        ]
    )
    return "\n".join(lines)


def ensemble_scripts(schedule, config=None):
    return (
        render_ensemble_script(schedule, config),
        render_ensemble_script(schedule, config, resume=True),
    )
