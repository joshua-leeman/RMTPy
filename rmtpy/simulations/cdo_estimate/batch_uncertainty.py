import math
from typing import TYPE_CHECKING

import numpy as np

from .density_functions import depolarizing_populations, loss_values, state_observables

if TYPE_CHECKING:
    from .cdo_estimate.cdo_estimate_data import (
        CDOEstimateData,
        CDOFormFactor,
        RealFeatures,
    )


def batch_layout(realizs: int) -> tuple[int, int]:
    groups = min(realizs, max(2, math.isqrt(realizs)))
    return groups, realizs // groups if groups else 0


class LossBatchAccumulator:
    def __init__(
        self, data: CDOEstimateData, realizs: int, references: tuple[CDOFormFactor, ...]
    ) -> None:
        if len(references) != 3 or tuple(r.role for r in references) != (
            "GOE",
            "GUE",
            "GSE",
        ):
            raise ValueError("Batch losses require the three analytic references.")
        self.data = data
        self.realizs = realizs
        self.references = references
        self.groups, self.batch_size = batch_layout(realizs)
        self.population_sum = (
            np.zeros_like(data.populations) if self.groups >= 2 else None
        )
        self.mean = np.zeros((2, 2, 3, data.num_times))
        self.m2 = np.zeros_like(self.mean)
        self.completed_groups = 0

    def add(self, index: int, block: slice, populations: RealFeatures) -> None:
        if self.population_sum is None or index >= self.groups * self.batch_size:
            return
        self.population_sum[:, block] += populations
        if (index + 1) % self.batch_size:
            return
        group = (index + 1) // self.batch_size
        batch_populations = self.population_sum[:, block] / self.batch_size
        purity, entropy = state_observables(batch_populations)
        baseline = np.stack((1 - purity, entropy))
        values = np.empty((2, 2, 3, batch_populations.shape[1]))
        for column, reference in enumerate(self.references):
            estimated_populations = depolarizing_populations(
                self.data.dimension,
                self.data.initial_state_index,
                reference.dyson_index,
                reference.form_factor[block],
            )
            absolute, excess = loss_values(batch_populations, estimated_populations)
            values[0, :, column] = excess
            with np.errstate(divide="ignore", invalid="ignore"):
                values[1, :, column] = np.where(
                    baseline != 0, absolute / baseline, np.nan
                )
        with np.errstate(invalid="ignore", over="ignore"):
            delta = values - self.mean[..., block]
            self.mean[..., block] += delta / group
            self.m2[..., block] += delta * (values - self.mean[..., block])
        self.population_sum[:, block] = 0
        if block.stop == self.data.num_times:
            self.completed_groups = group

    def finish(self) -> None:
        if self.data.realizs != self.realizs:
            raise RuntimeError(
                "The state sampler returned an unexpected realization count."
            )
        if self.groups < 2:
            return
        if self.completed_groups != self.groups:
            raise RuntimeError("Not every population batch was completed.")

        m2 = np.maximum(self.m2, 0)
        self.data.batch_variance_constants[0] = self.batch_size * m2
        self.data.batch_variance_constants[1] = self.batch_size**2 * m2
        object.__setattr__(self.data, "batch_degrees_of_freedom", self.groups - 1)
        self.population_sum = None
