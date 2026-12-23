from types import SimpleNamespace

import numpy as np

from rmtpy import api
from rmtpy.families import resonances
from rmtpy.families.pole_statistics import local_widths
from rmtpy.serialization import json_value
from rmtpy.simulations import SimulationManifest
from rmtpy.simulations.resonance_statistics.complex_energy_histogram import (
    ComplexEnergyHistogram,
    ComplexEnergyHistogramPlot,
)
from rmtpy.simulations.resonance_statistics.resonance_coefficients_histogram import (
    ResonanceCoefficientsHistogram,
    ResonanceCoefficientsHistogramPlot,
)
from rmtpy.simulations.resonance_statistics.resonance_histogram import (
    ResonanceHistogram,
    ResonanceHistogramPlot,
    UnfoldedResonanceHistogramPlot,
)
from rmtpy.simulations.resonance_statistics.resonance_spacing_histogram import (
    ResonanceSpacingHistogram,
    ResonanceSpacingHistogramPlot,
    UnfoldedResonanceSpacingHistogramPlot,
)
from rmtpy.simulations.resonance_statistics.width_histogram import (
    WidthHistogram,
    WidthHistogramPlot,
)
from rmtpy.simulations.resonance_statistics.wigner_time_delay import (
    WignerTimeDelayData,
    WignerTimeDelayPlot,
)
from rmtpy.simulations.resonance_statistics.wigner_time_delay_correlations import (
    WignerTimeDelayCorrelationsData,
    WignerTimeDelayCorrelationsPlot,
)
from tests.support import build_compound


def plan(compound, multipliers=(1.0,)):
    ensemble = compound.ensemble
    return api.plan(
        ensemble,
        "resonances",
        sequence=ensemble.sequence,
        measurements=dict(
            fields=("poles",),
            coordinate="raw",
            contacts=compound,
            multipliers=multipliers,
        ),
    )


def saved(store, *, compound=None, indices=(1, 2, 3, 4), multipliers=(1.0,)):
    spec = plan(build_compound() if compound is None else compound, multipliers)
    return api.save(api.sample(spec, indices=indices, workers=1), store=store)


def estimate(run, kind, **settings):
    if kind != "open_powers":
        settings.setdefault("opening", 0)
    return api.estimate(
        run, statistic=dict(kind=kind, **settings), uncertainty="delete_draw"
    )


def scale(run, **settings):
    return api.predict(
        run, model=dict(law="weisskopf", opening=0, **settings), reference=None
    )


def compare_payload(test, expected, loaded):
    test.assertEqual(expected.calculation_digest, loaded.calculation_digest)
    test.assertEqual(expected.payload.keys(), loaded.payload.keys())
    for name, x in expected.payload.items():
        np.testing.assert_equal(x, loaded.payload[name])


def plot_data(*, compound=None, realizs=3, max_degree=0, fill=False):
    c = build_compound(max_degree=max_degree) if compound is None else compound
    e = c.ensemble
    context = SimulationManifest(
        configuration=dict(
            type="Resonances", parameters=dict(compound=json_value(c), realizs=realizs)
        ),
        rng={},
        dtype={},
    )
    raw = SimpleNamespace(
        compound=c,
        manifest=context,
        centers=ResonanceHistogram.create_raw(resonance_density=c.resonance_density),
        widths=WidthHistogram.create_raw(support=(0.0, 10.0), num_bins=200),
        complex=ComplexEnergyHistogram.create_raw(),
        gaps=ResonanceSpacingHistogram.create_raw(ensemble=e),
        coefficients=tuple(
            ResonanceCoefficientsHistogram.create(degree=d, dimension=e.dimension)
            for d in range(1, e.max_spectral_polynomial_degree + 1)
        ),
        delay=WignerTimeDelayData.create_raw(
            ensemble=e, num_open_channels=c.num_open_channels
        ),
        correlation=WignerTimeDelayCorrelationsData(
            file_name="wigner_time_delay_correlations",
            num_open_channels=c.num_open_channels,
            center_energy=0.0,
            mean_level_spacing=1.0,
            epsilon_over_d=np.array([-0.4, 0.0, 0.4]),
            theory_epsilon_over_d=np.array([-0.4, 0.0, 0.4]),
        ),
    )
    if fill:
        for row in api.sample(plan(c), indices=range(1, realizs + 1), workers=1).rows:
            sample = resonances.opening(row, 0)
            x = sample.poles.real
            raw.centers.add_histogram_contribution(x)
            raw.gaps.add_histogram_contribution(sample.gaps())
            coefficients = c.resonance_density.compute_variate_coeffs(x)
            for i, h in enumerate(raw.coefficients, 1):
                h.add_histogram_contribution(coefficients[i : i + 1])
            widths, valid = local_widths(e, x, sample.widths)
            raw.complex.add_histogram_contribution(
                x_data=x[valid] / e.spectral_radius, y_data=widths
            )
        for data in (raw.centers, raw.gaps, raw.complex, *raw.coefficients):
            data.compute_statistics()
    return raw


def figure_examples():
    f = plot_data(max_degree=1, fill=True)
    for cls, item in (
        (ResonanceHistogramPlot, f.centers),
        (ResonanceSpacingHistogramPlot, f.gaps),
        (ResonanceCoefficientsHistogramPlot, f.coefficients[0]),
        (ComplexEnergyHistogramPlot, f.complex),
        (WidthHistogramPlot, f.widths),
        (WignerTimeDelayPlot, f.delay),
        (WignerTimeDelayCorrelationsPlot, f.correlation),
        (
            UnfoldedResonanceHistogramPlot,
            ResonanceHistogram.create_unfolded(
                file_name="mapped", dimension=2, unfolding="weight"
            ),
        ),
        (
            UnfoldedResonanceSpacingHistogramPlot,
            ResonanceSpacingHistogram.create_unfolded(
                file_name="spacings", unfolding="weight"
            ),
        ),
    ):
        if not item.statistics_computed:
            item.compute_statistics()
        yield cls(data=item, context=f.manifest)
