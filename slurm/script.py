import os
import shlex
from pathlib import Path

from .cluster import SlurmConfig
from .configuration import ScientificSpec


def render_job_script(
    spec: ScientificSpec,
    config: SlurmConfig,
    /,
) -> str:
    if spec.tasks != config.tasks:
        raise ValueError("Scientific and Slurm task counts must match.")

    log_root = config.log_directory.as_posix().rstrip("/")
    directives: list[str] = [
        f"#SBATCH --job-name={config.job_name}",
        f"#SBATCH --nodes={config.nodes}",
        f"#SBATCH --ntasks={config.tasks}",
        f"#SBATCH --ntasks-per-node={config.tasks_per_node}",
        f"#SBATCH --distribution={config.distribution}",
        f"#SBATCH --cpus-per-task={config.cpus_per_task}",
        f"#SBATCH --time={config.wall_time}",
    ]
    for option, value in (
        ("partition", config.partition),
        ("mem", config.memory),
        ("mail-type", config.mail_type),
    ):
        if value is not None:
            directives.append(f"#SBATCH --{option}={value}")
    directives.extend(
        (
            f"#SBATCH --output={log_root}/%x_%j.out",
            f"#SBATCH --error={log_root}/%x_%j.err",
        )
    )

    environment_lines: list[str] = []
    if config.module_purge:
        environment_lines.append("module purge")
    environment_lines.extend(f"module load {module}" for module in config.modules)
    if config.conda_env is not None:
        environment_lines.append(f"conda activate {shlex.quote(config.conda_env)}")
    work_root = Path(spec.directory) / ".rmtpy-slurm"

    worker_prefix = ["srun"]
    if config.cpu_bind is not None:
        worker_prefix.append(f"--cpu-bind={config.cpu_bind}")
    if config.use_numactl:
        assert config.numa_policy is not None
        worker_prefix.extend(("numactl", f"--preferred-many={config.numa_policy}"))
    worker_command = shlex.join(worker_prefix)

    lines = [
        "#!/bin/bash",
        *directives,
        "",
        "set -euo pipefail",
        "",
        "export OPENBLAS_NUM_THREADS=1",
        f"export OMP_NUM_THREADS={config.cpus_per_task}",
        f"export MKL_NUM_THREADS={config.cpus_per_task}",
        "export OPENBLAS_DYNAMIC=FALSE",
        "export OMP_DYNAMIC=FALSE",
        "export MKL_DYNAMIC=FALSE",
        "export PYTHONUNBUFFERED=1",
        "export MPLBACKEND=Agg",
        "",
        *environment_lines,
        *(("",) if environment_lines else ()),
        'cd "$SLURM_SUBMIT_DIR"',
        "",
        f'[[ "$SLURM_NTASKS" == "{spec.tasks}" ]] || exit 1',
        f"work_root={shlex.quote(str(work_root))}",
        'work_dir="${work_root}/${SLURM_JOB_ID}"',
        "",
        "python -m slurm.runtime prepare --work-dir \"$work_dir\" <<'RMTPY_SPEC'",
        spec.to_json(),
        "RMTPY_SPEC",
        "",
        f"{worker_command} python -m slurm.runtime worker \\",
        '  --work-dir "$work_dir"',
        "",
        "python -m slurm.runtime merge \\",
        '  --work-dir "$work_dir"',
    ]
    if config.conda_env is not None:
        lines.extend(("", "conda deactivate"))
    lines.append("")
    return "\n".join(lines)


def write_job_script(
    path: str | Path,
    script: str,
    /,
    *,
    log_directory: str | Path,
    force: bool = False,
) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    Path(log_directory).mkdir(parents=True, exist_ok=True)

    mode = "w" if force else "x"
    try:
        with destination.open(mode, encoding="utf-8", newline="\n") as file:
            _ = file.write(script)
            file.flush()
            os.fsync(file.fileno())
    except FileExistsError as exc:
        raise FileExistsError(
            f"`{destination}` already exists; pass `--force` to replace it."
        ) from exc

    destination.chmod(destination.stat().st_mode | 0o100)
    return destination
