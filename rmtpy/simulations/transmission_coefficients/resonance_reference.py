import fcntl
import json
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

import attrs
import numpy as np

from ...compounds import CompoundEnsemble
from ...conversion import SourceDict
from ...serialization import json_value, unwrap_json_value
from ..base_simulation import (
    MANIFEST_FILE_NAME,
    SimulationManifest,
    read_utc_time,
    replace_nested_seeds,
)
from ..enums import ExecutionState
from ..raw_transmission_theory import RawTransmissionTheory

if TYPE_CHECKING:
    from ..resonance_statistics.complex_energy_histogram import ComplexEnergyHistogram
    from .weisskopf_estimate import WeisskopfEstimateData


class _ReferenceResult(Protocol):
    @property
    def weisskopf_data(self) -> WeisskopfEstimateData: ...


class TransmissionReferenceRun(Protocol):
    @property
    def compound(self) -> CompoundEnsemble: ...

    @property
    def coupling_multipliers(self) -> tuple[float, ...]: ...

    @property
    def theory_energies(self) -> np.ndarray: ...

    @property
    def manifest(self) -> SimulationManifest: ...

    @property
    def results(self) -> Mapping[float, _ReferenceResult]: ...
    def effective_compound(self, multiplier: float) -> CompoundEnsemble: ...


def _compound_settings(compound: CompoundEnsemble) -> object:
    configuration = cast(dict[str, object], json_value(compound))
    parameters = cast(dict[str, object], configuration["parameters"])
    del parameters["couplings"]
    return replace_nested_seeds(configuration)


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class ResonanceReference:
    manifest_path: Path
    manifest: SimulationManifest
    coupling_multiplier: float
    histogram: ComplexEnergyHistogram
    theory: RawTransmissionTheory

    @classmethod
    def from_manifest(
        cls, path: Path, simulation: TransmissionReferenceRun
    ) -> ResonanceReference:
        from ..resonance_statistics import ResonanceStatisticsSimulation

        path = path.resolve(strict=True)
        if path.name != MANIFEST_FILE_NAME or not path.is_file():
            raise ValueError("Resonance reference requires an exact manifest.json file.")
        source = ResonanceStatisticsSimulation.load(path.parent)
        if source.execution_state is not ExecutionState.COMPLETE:
            raise ValueError("Resonance reference execution is not complete.")
        multiplier = cls.match(source.compound, simulation)
        reference = cls(
            manifest_path=path,
            manifest=deepcopy(source.manifest),
            coupling_multiplier=multiplier,
            histogram=deepcopy(source.raw_buffers.complex_energies),
            theory=deepcopy(source.raw_transmission_theory),
        )
        reference.validate(simulation)
        return reference

    @classmethod
    def load(
        cls, directory: Path, simulation: TransmissionReferenceRun
    ) -> ResonanceReference:
        from ..resonance_statistics.complex_energy_histogram import ComplexEnergyHistogram

        candidates = list(
            directory.glob("alpha_*/complex_energy_histogram/resonance_reference.json")
        )
        if len(candidates) != 1:
            raise ValueError(
                "Saved transmission result must contain one resonance reference."
            )
        path = candidates[0]
        metadata = json.loads(path.read_text(encoding="utf-8"))
        reference = cls(
            manifest_path=Path(metadata["manifest_path"]),
            manifest=SimulationManifest(**metadata["manifest"]),
            coupling_multiplier=metadata["coupling_multiplier"],
            histogram=ComplexEnergyHistogram.load(path.with_suffix(".npz")),
            theory=RawTransmissionTheory.load(
                path.parent / "raw_transmission_theory.npz"
            ),
        )
        reference.validate(simulation)
        if path.parent.relative_to(directory) != reference.directory(simulation):
            raise ValueError("Saved resonance reference is misplaced.")
        return reference

    @staticmethod
    def match(compound: CompoundEnsemble, simulation: TransmissionReferenceRun) -> float:
        if _compound_settings(compound) != _compound_settings(simulation.compound):
            raise ValueError("Resonance reference compound configuration does not match.")
        matches = [
            multiplier
            for multiplier in simulation.coupling_multipliers
            if np.allclose(
                compound.couplings,
                simulation.effective_compound(multiplier).couplings,
                rtol=1e-12,
                atol=0.0,
            )
        ]
        if len(matches) != 1:
            raise ValueError(
                "Resonance reference must match exactly one effective coupling strength."
            )
        return matches[0]

    def validate(self, simulation: TransmissionReferenceRun) -> None:
        parameters = cast(dict[str, object], self.manifest.configuration["parameters"])
        compound = CompoundEnsemble.create(
            cast(SourceDict, unwrap_json_value(parameters["compound"]))
        )
        if self.match(compound, simulation) != self.coupling_multiplier:
            raise ValueError("Resonance reference strength is inconsistent.")
        histogram = self.histogram
        if (
            self.manifest.execution.get("execution_state") != ExecutionState.COMPLETE
            or self.manifest.dtype != simulation.manifest.dtype
            or histogram.unfolding != "raw"
            or histogram.width_normalization != "local_mean_spacing"
            or not histogram.statistics_computed
            or histogram.realizs != parameters["realizs"]
        ):
            raise ValueError("Resonance reference has incompatible raw histogram data.")
        if self.theory.num_open_channels != compound.num_open_channels:
            raise ValueError("Resonance reference channel count does not match.")

        from ..resonance_statistics.weisskopf_reference import WeisskopfReference

        if isinstance(self.theory, WeisskopfReference):
            self.theory.validate_for(compound)
        if not self.theory.theory_computed and (
            self.manifest.execution.get("theory_status") == "complete"
        ):
            raise ValueError("Resonance reference theory status is inconsistent.")

    def directory(self, simulation: TransmissionReferenceRun) -> Path:
        result = simulation.results[self.coupling_multiplier]
        return (
            Path(result.weisskopf_data.output_subdirectory) / "complex_energy_histogram"
        )

    def save(
        self, directory: Path, simulation: TransmissionReferenceRun
    ) -> tuple[Path, ...]:
        relative = self.directory(simulation)
        target = directory / relative
        target.mkdir(parents=True, exist_ok=True)
        self.histogram._save_archive(target / "resonance_reference.npz")
        self.theory._save_archive(target / "raw_transmission_theory.npz")
        (target / "resonance_reference.json").write_text(
            json.dumps(
                {
                    "manifest_path": str(self.manifest_path),
                    "manifest": attrs.asdict(self.manifest),
                    "coupling_multiplier": self.coupling_multiplier,
                },
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )
        return tuple(
            relative / name
            for name in (
                "resonance_reference.npz",
                "raw_transmission_theory.npz",
                "resonance_reference.json",
            )
        )

    def merge(self, source: ResonanceReference) -> None:
        if (
            self.manifest_path != source.manifest_path
            or self.manifest.configuration != source.manifest.configuration
            or self.manifest.rng != source.manifest.rng
            or self.manifest.dtype != source.manifest.dtype
            or self.manifest.execution["execution_time"]
            != source.manifest.execution["execution_time"]
            or self.coupling_multiplier != source.coupling_multiplier
            or any(
                not np.array_equal(
                    getattr(self.histogram, field.name),
                    getattr(source.histogram, field.name),
                    equal_nan=True,
                )
                if isinstance(getattr(self.histogram, field.name), np.ndarray)
                else getattr(self.histogram, field.name)
                != getattr(source.histogram, field.name)
                for field in attrs.fields(type(self.histogram))
            )
        ):
            raise ValueError("Aggregated resonance references do not match.")
        if source.theory.theory_computed and not self.theory.theory_computed:
            self.theory.restore(source.theory)

    def refresh_theory(self, simulation: TransmissionReferenceRun) -> None:
        if not self.theory.theory_computed and self.manifest_path.is_file():
            source = type(self).from_manifest(self.manifest_path, simulation)

            if source.manifest.configuration != self.manifest.configuration or (
                source.manifest.execution["execution_time"]
                != self.manifest.execution["execution_time"]
            ):
                raise ValueError("Referenced resonance run has been replaced.")
            if source.theory.theory_computed:
                self.theory.restore(source.theory)

    def backfill(
        self,
        transmission_directory: Path,
        *,
        replot: bool,
        show_uncertainty: bool,
    ) -> None:
        if not self.theory.theory_computed:
            return
        if self.manifest.execution.get("theory_status") == "complete" and not replot:
            return
        from ..resonance_statistics import ResonanceStatisticsSimulation
        from ..theory_completion import _persist_theory

        directory = self.manifest_path.parent
        try:
            with (directory / ".theory.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise RuntimeError(
                        "Resonance theory completion is already active."
                    ) from exc
                source = ResonanceStatisticsSimulation.load(directory)
                if source.manifest.configuration != self.manifest.configuration or (
                    source.manifest.execution["execution_time"]
                    != self.manifest.execution["execution_time"]
                ):
                    raise ValueError("Referenced resonance run has been replaced.")
                if not source.raw_transmission_theory.theory_computed:
                    source.raw_transmission_theory.restore(self.theory)
                    source.manifest.execution.update(
                        theory_status="complete",
                        theory_completed_at=read_utc_time(),
                        theory_seconds=0.0,
                        theory_reused=True,
                        theory_source_manifest=str(
                            transmission_directory / MANIFEST_FILE_NAME
                        ),
                    )
                    _persist_theory(source, directory)
                if replot:
                    source.plot_raw_complex_energies(
                        directory, show_uncertainty=show_uncertainty, overwrite=True
                    )
        except Exception as exc:
            raise RuntimeError(
                "Transmission results are saved, but resonance theory backfill failed. "
                "Retry compute_simulation_theory on the transmission manifest to reuse "
                "saved predictions and retry the backfill."
            ) from exc
