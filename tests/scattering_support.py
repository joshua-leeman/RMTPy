from collections.abc import Generator
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from rmtpy.scattering import (
    VWZ,
    AccuracyStatus,
    CorrelationResult,
    GUECorrelation,
)


def diagnostic_reference(
    model: VWZ | GUECorrelation,
    epsilon: float,
    *_indices: int,
    **_options: object,
) -> CorrelationResult:
    value = complex(
        np.sum(model.transmissions) / (model.dyson_index + 1j * epsilon)
        + np.sum(model.mean_s) ** 2
    )
    return CorrelationResult(
        value=value,
        outer_error=1e-8,
        inner_order=model.inner_order,
        messages=(f"diagnostic beta={model.dyson_index}",),
        inner_error_estimate=0.0,
        accuracy_status=AccuracyStatus.CONVERGED,
    )


@contextmanager
def mock_references() -> Generator[None]:
    with (
        patch.object(VWZ, "correlation", autospec=True, side_effect=diagnostic_reference),
        patch.object(
            GUECorrelation, "correlation", autospec=True, side_effect=diagnostic_reference
        ),
    ):
        yield


def sweep(family="correlations", *, seed=123, **measurements):
    from rmtpy import api
    from rmtpy.ensembles import GUE

    ensemble = GUE(num_majoranas=6, seed=seed, max_spectral_polynomial_degree=0)
    settings = dict(
        fields=["amplitudes"],
        coordinate="raw",
        contacts=np.eye(4, 3) * [0.75, 1, 1.25],
        multipliers=(0.5, 1.0),
        directions=((0, 1), (1, 0)),
        pairs=((0, 1, 1, 2), (1, 2, 0, 1), (0, 1, 0, 1), (0, 0, 1, 1)),
        slots=tuple(np.ndindex(3, 3)),
    )
    if family == "correlations":
        settings.update(gaps=(0.0, 0.375, 1.0))
        if measurements.get("units", "width") == "width":
            settings.update(law="optical")
    return api.plan(
        ensemble, family, sequence=ensemble.sequence, measurements=settings | measurements
    )


def measured(family="correlations", *, center=0.0, loss=0.0, **values):
    import tempfile
    from dataclasses import replace

    from rmtpy import api

    with tempfile.TemporaryDirectory() as root:
        plan = sweep(family, center=center, loss=loss)
        run = api.save(api.sample(plan, indices=range(1, 9), workers=1), store=root)
        a = api.estimate(run, statistic=dict(kind=family), uncertainty="delete_group")
    fields = a.values.copy()
    for name, value in values.items():
        fields[name] = fields[name].copy()
        fields[name][...] = np.asarray(value).reshape(-1, 1)
    return replace(a, values=fields, calculation_digest=None)
