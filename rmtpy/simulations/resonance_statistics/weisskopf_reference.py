import hashlib
import json
from collections.abc import Callable
from typing import cast, override

import attrs
import numpy as np
from scipy.interpolate import PchipInterpolator

from ...compounds import CompoundEnsemble
from ...serialization import json_value
from ..base_data import Data
from ..base_simulation import physical_inputs
from ..raw_transmission_theory import RawTransmissionTheory
from ..transmission_coefficients.transmission_coefficients_theory import (
    PreparedTransmission,
    semicircle_weisskopf,
)
from ..transmission_coefficients.transmission_prediction import (
    MODEL_IDENTIFIER,
    TransmissionPrediction,
)

WEISSKOPF_RTOL: float = 1e-3
WEISSKOPF_FLOOR: float = 1e-12
WEISSKOPF_MAX_POINTS: int = 12801
_REFINEMENT_MARGIN = 0.25


def reference_signature(
    compound: CompoundEnsemble, normalization_method: str | None = None
) -> str:
    if normalization_method is None:
        normalization_method = "pchip"
    compound_source = cast(dict[str, object], json_value(compound))
    settings = {
        "compound": physical_inputs(compound_source),
        "real_dtype": compound.ensemble.real_dtype.str,
        "normalization": "local_weisskopf_v2",
        "transmission_model": MODEL_IDENTIFIER,
        "normalization_method": normalization_method,
    }
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class WeisskopfReference(RawTransmissionTheory):
    reference_signature: str = attrs.field(default="")
    normalization_method: str = attrs.field(
        default="pchip", validator=attrs.validators.in_(("pchip", "analytic-semicircle"))
    )
    interpolation_rtol: float = attrs.field(
        default=WEISSKOPF_RTOL, validator=attrs.validators.gt(0)
    )
    interpolation_floor: float = attrs.field(
        default=WEISSKOPF_FLOOR, validator=attrs.validators.gt(0)
    )
    max_evaluations: int = attrs.field(
        default=WEISSKOPF_MAX_POINTS, validator=attrs.validators.ge(3)
    )
    theory_interpolation_error: float = attrs.field(default=float("nan"), init=False)
    theory_refinement_rounds: int = attrs.field(default=0, init=False)
    theory_checked_intervals: int = attrs.field(default=0, init=False)

    @classmethod
    @override
    def create(cls, compound: CompoundEnsemble) -> WeisskopfReference:
        initial = RawTransmissionTheory.create(compound)
        method = "pchip"
        return cls(
            theory_energies=initial.theory_energies,
            num_open_channels=compound.num_open_channels,
            reference_signature=reference_signature(compound),
            normalization_method=method,
        )

    @classmethod
    def compute(
        cls,
        compound: CompoundEnsemble,
        *,
        initial_energies: np.ndarray | None = None,
        rtol: float = WEISSKOPF_RTOL,
        max_evaluations: int = WEISSKOPF_MAX_POINTS,
        solver: Callable[..., TransmissionPrediction] | None = None,
    ) -> WeisskopfReference:
        if solver is None:
            prepared = PreparedTransmission(compound)

            def prepared_solver(
                *, energies: np.ndarray, **_: object
            ) -> TransmissionPrediction:
                return prepared.predict(energies=energies)

            solver = prepared_solver

        initial = cls.create(compound)
        grid = (
            initial.theory_energies
            if initial_energies is None
            else np.asarray(initial_energies, dtype=float)
        )
        if (
            grid.ndim != 1
            or not np.isfinite(grid).all()
            or len(grid) > max_evaluations
            or len(grid) < 2
            or np.any(np.diff(grid) <= 0)
        ):
            raise ValueError(
                "Invalid initial Weisskopf interpolation grid or evaluation limit."
            )
        cache: dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        backend = ""

        def solve(energies: np.ndarray) -> None:
            nonlocal backend
            missing = np.asarray(sorted(set(float(x) for x in energies) - cache.keys()))
            if not len(missing):
                return
            if len(cache) + len(missing) > max_evaluations:
                raise RuntimeError(
                    f"Weisskopf interpolation did not converge within {max_evaluations} evaluations."
                )
            prediction = solver(compound=compound, energies=missing)
            if backend and backend != prediction.backend:
                raise ValueError("Weisskopf theory backend changed during refinement.")
            backend = prediction.backend
            for j, energy in enumerate(missing):
                transmission = prediction.transmission_coefficients[:, j].copy()
                if not np.all(np.isfinite(transmission)) or np.any(transmission < 0):
                    raise ValueError(
                        "Weisskopf transmission predictions must be finite and nonnegative."
                    )
                cache[float(energy)] = (
                    transmission,
                    prediction.mean_scattering_amplitudes[:, j].copy(),
                    prediction.diagnostics[j].copy(),
                )

        solve(grid)
        intervals = np.column_stack((grid[:-1], grid[1:]))
        rounds, checked, error = 0, 0, 0.0
        while len(intervals):
            nodes = np.asarray(sorted(cache))
            values = np.asarray([cache[float(x)][0].sum() / (2 * np.pi) for x in nodes])
            interpolator = PchipInterpolator(nodes, values, extrapolate=False)
            midpoints = intervals.mean(axis=1)
            if np.any((midpoints == intervals[:, 0]) | (midpoints == intervals[:, 1])):
                raise RuntimeError(
                    "Weisskopf refinement reached floating-point energy resolution."
                )
            solve(midpoints)
            refined = np.asarray(sorted(cache))
            updated = np.asarray(
                [cache[float(x)][0].sum() / (2 * np.pi) for x in refined]
            )
            candidate = PchipInterpolator(refined, updated, extrapolate=False)
            probes = nodes[:-1, None] + np.diff(nodes)[:, None] * np.array(
                [0.25, 0.5, 0.75]
            )
            probes[np.searchsorted(nodes, intervals[:, 0]), 1] = midpoints
            estimate = candidate(probes)
            tolerance = rtol * np.abs(estimate) + WEISSKOPF_FLOOR * updated.max(initial=0)
            difference = np.abs(estimate - interpolator(probes))
            ratio = np.divide(
                difference,
                tolerance,
                out=np.zeros_like(difference),
                where=tolerance > 0,
            )
            error = float(ratio.max())
            checked += len(midpoints)
            rounds += 1
            if error <= _REFINEMENT_MARGIN:
                break
            changed = ratio.max(axis=1) > _REFINEMENT_MARGIN
            parent = np.searchsorted(nodes, refined[:-1], side="right") - 1
            intervals = np.column_stack((refined[:-1], refined[1:]))[changed[parent]]
        nodes = np.asarray(sorted(cache))
        result = cls(
            theory_energies=nodes,
            num_open_channels=compound.num_open_channels,
            reference_signature=reference_signature(compound, "pchip"),
            normalization_method="pchip",
            interpolation_rtol=rtol,
            max_evaluations=max_evaluations,
        )
        result.set_prediction(
            TransmissionPrediction(
                transmission_coefficients=np.stack(
                    [cache[float(x)][0] for x in nodes], axis=1
                ),
                mean_scattering_amplitudes=np.stack(
                    [cache[float(x)][1] for x in nodes], axis=1
                ),
                diagnostics=np.stack([cache[float(x)][2] for x in nodes]),
                backend=backend,
            )
        )
        object.__setattr__(result, "theory_interpolation_error", error)
        object.__setattr__(result, "theory_refinement_rounds", rounds)
        object.__setattr__(result, "theory_checked_intervals", checked)
        result.validate_for(compound)
        return result

    @property
    def normalization_digest(self) -> str:
        digest = hashlib.sha256(self.reference_signature.encode())
        digest.update(self.theory_energies.tobytes())
        digest.update(self.theory_weisskopf_estimate.tobytes())
        return digest.hexdigest()

    def validate_for(self, compound: CompoundEnsemble) -> None:
        if (
            self.reference_signature
            != reference_signature(compound, self.normalization_method)
            or self.num_open_channels != compound.num_open_channels
        ):
            raise ValueError(
                "Weisskopf normalization reference does not match the compound."
            )
        if not self.theory_computed or not np.all(
            np.isfinite(self.theory_weisskopf_estimate)
        ):
            raise ValueError(
                "A completed Weisskopf reference is required for width normalization."
            )
        if (
            not np.isfinite(self.theory_interpolation_error)
            or self.theory_interpolation_error > 1
        ):
            raise ValueError("Weisskopf interpolation accuracy has not been established.")

    def interpolator(self) -> PchipInterpolator:
        if self.normalization_method != "pchip":
            raise ValueError(
                "Analytic Gaussian normalization requires evaluate(energies, compound=...)."
            )
        if not self.theory_computed:
            raise ValueError("Weisskopf theory is required for width normalization.")
        return PchipInterpolator(
            self.theory_energies, self.theory_weisskopf_estimate, extrapolate=False
        )

    def evaluate(self, energies: np.ndarray, *, compound: CompoundEnsemble) -> np.ndarray:
        self.validate_for(compound)
        if self.normalization_method == "analytic-semicircle":
            return semicircle_weisskopf(energies=energies, compound=compound)
        return self.interpolator()(energies)

    @override
    def validate_contribution(self, contribution: Data, /) -> None:
        super().validate_contribution(contribution)
        contribution = cast(WeisskopfReference, contribution)
        if any(
            getattr(self, name) != getattr(contribution, name)
            for name in (
                "reference_signature",
                "normalization_method",
                "interpolation_rtol",
                "interpolation_floor",
                "max_evaluations",
            )
        ):
            raise ValueError("Weisskopf normalization settings do not match.")
