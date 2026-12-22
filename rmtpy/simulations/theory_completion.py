import fcntl
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import cast

from .base_simulation import MANIFEST_FILE_NAME, Simulation
from .enums import ExecutionState
from .theory_lifecycle import compute_theory_now, supports_theory, theory_is_complete


def _persist_theory(simulation: Simulation, directory: Path) -> None:
    with tempfile.TemporaryDirectory(prefix=".theory-", dir=directory) as temporary:
        staged = Path(temporary)
        paths: list[Path] = []
        for data in simulation._theory_data():
            data.save(directory=staged)
            paths.append(data.to_path)
        paths.extend(simulation._save_auxiliary(staged))
        simulation._bind_payloads(staged, paths)
        simulation._write_manifest(path=staged / MANIFEST_FILE_NAME)
        paths.append(Path(MANIFEST_FILE_NAME))
        for relative in dict.fromkeys(paths):
            with (staged / relative).open("rb") as file:
                os.fsync(file.fileno())
            (directory / relative).parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged / relative, directory / relative)


def compute_simulation_theory(
    manifest_path: str | Path,
    *,
    replot: bool = True,
    force: bool = False,
    show_uncertainty: bool = True,
) -> Simulation:
    if not all(isinstance(value, bool) for value in (replot, force, show_uncertainty)):
        raise TypeError("Theory completion options must be booleans.")
    path = Path(manifest_path).resolve(strict=True)
    if path.name != MANIFEST_FILE_NAME or not path.is_file():
        raise ValueError("Theory completion requires a manifest.json file.")
    directory = path.parent
    with (directory / ".theory.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                "Theory completion is already active for this run."
            ) from exc
        try:
            simulation = Simulation.load(directory)
            if not supports_theory(simulation):
                raise TypeError("This simulation does not support deferred theory.")
            if simulation.execution_state is not ExecutionState.COMPLETE:
                raise ValueError(
                    "Theory completion requires completed Monte Carlo results."
                )
            if force or not theory_is_complete(simulation):
                compute_theory_now(simulation, force=force)
                _persist_theory(simulation, directory)
            simulation._after_persist(
                directory, replot=replot, show_uncertainty=show_uncertainty
            )
            if replot:
                try:
                    plot = cast(Callable[..., None], simulation.plot)
                    plot(directory, show_uncertainty=show_uncertainty, overwrite=True)
                except Exception as exc:
                    raise RuntimeError(
                        "Theory is saved, but refreshing figures failed. Retry to replot "
                        "without recomputing theory."
                    ) from exc
            return simulation
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
