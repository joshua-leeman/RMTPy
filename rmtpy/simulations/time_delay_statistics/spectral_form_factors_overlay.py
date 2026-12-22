from pathlib import Path

import attrs
import numpy as np

from ...ensembles import ManyBodyEnsemble
from ...plans import generation_for
from ...records import Estimate, validate_result
from ..histograms import Histogram


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class SpectralFormFactorsOverlay:
    estimates: tuple[Estimate, ...] = attrs.field(repr=False)

    @classmethod
    def open(
        cls,
        *,
        store: str | Path,
        estimates: list[str],
        ensemble: ManyBodyEnsemble,
    ) -> SpectralFormFactorsOverlay:
        from ...api import load

        curves = tuple(load(identifier, store=store) for identifier in estimates)
        overlay = cls(estimates=curves)
        if curves[0].generation != generation_for(ensemble):
            raise ValueError(
                "Expected the same ensemble and sector for the delay overlay."
            )
        return overlay

    def __attrs_post_init__(self):
        curves = self.estimates
        if not curves:
            raise ValueError("Select saved spectral estimates for the delay overlay.")
        variants = set()
        for curve in curves:
            if not isinstance(curve, Estimate) or curve.id is None:
                raise ValueError("Select a saved spectral estimate.")
            if (
                curve.parent_id != curves[0].parent_id
                or curve.generation != curves[0].generation
            ):
                raise ValueError("Overlay coordinates must come from one measured run.")
            validate_result(curve)
            key = curve.coordinate, curve.details.get("degree")
            if key in variants:
                raise ValueError(f"Duplicate spectral variant {key!r}.")
            variants.add(key)
            if (
                curve.details["window"] is not None
                or curve.details["argument_divisor"] != 1
            ):
                raise ValueError("Use complete power on the matching conjugate grid.")

    def validate(self, data: Histogram) -> Estimate:
        coordinate = {"raw": "raw", "weight": "ensemble", "variate": "fit"}[
            data.unfolding
        ]
        for curve in self.estimates:
            if (
                curve.coordinate == coordinate
                and curve.details.get("degree") == data.polynomial_degree
            ):
                validate_result(curve)
                if not np.any(
                    (curve.times >= data.bins[0])
                    & (curve.times <= data.bins[-1])
                    & (curve.ordinary > 0)
                ):
                    raise ValueError(
                        "No positive spectral estimates overlap the delay range."
                    )
                return curve
        raise ValueError(
            f"Missing {coordinate} power at degree {data.polynomial_degree}."
        )
