import numpy as np

from rmtpy import api
from rmtpy.ensembles import GOE


def plan(*, source=None, contacts=None, energies=(0.0,), multipliers=(1.0,), **options):
    if source is None:
        source = GOE(num_majoranas=8, seed=123, max_spectral_polynomial_degree=2)
    if contacts is None:
        contacts = np.eye(source.dimension, 2) * [0.3, 0.8]
    return api.plan(
        source,
        "delays",
        sequence=source.sequence,
        measurements=dict(
            coordinate="raw",
            fields=("packed",),
            contacts=contacts,
            multipliers=multipliers,
            energies=energies,
            **options,
        ),
    )


def saved(root, *, indices=(1, 2, 3, 4), **options):
    sample = api.sample(plan(**options), indices=indices, workers=1)
    return api.save(sample, store=root)


def estimate(run, observable="proper", *, edges=None, **options):
    if edges is None:
        edges = np.geomspace(0.01, 100, 25)
    return api.estimate(
        run,
        statistic=dict(kind="delays", observable=observable, edges=edges, **options),
        uncertainty="delete_draw",
    )


def prediction(run, *, x=None, **options):
    if x is None:
        x = np.geomspace(0.01, 100, 100)
    return api.predict(run, model=dict(law="equation16", x=x, **options), reference=None)


def reopen(run, result):
    return api.load(api.attach(run, result), store=run.store)


def figure(result, curve=None, **options):
    return api.plot(
        result, axes=None, predictions=() if curve is None else (curve,), **options
    )


def saved_overlay(root, source):
    spec = api.plan(
        source,
        "spectra",
        sequence=api.Sequence(101),
        measurements={"fields": ["energies"], "coordinate": "raw"},
    )
    run = api.save(api.sample(spec, indices=range(1, 33), workers=1), store=root)
    ids = []
    variants = [("raw", None), ("ensemble", None), ("fit", 1), ("fit", 2)]
    for coordinate, degree in variants:
        power = api.estimate(
            run,
            statistic=dict(
                kind="power",
                times=np.geomspace(0.01, 100, 21),
                window=None,
                coordinate=coordinate,
                degree=degree,
            ),
            uncertainty="delete_draw",
        )
        ids.append(api.attach(run, power))
    return dict(store=str(root), estimates=ids)


def distribution(samples, edges=(1.0, 10.0, 100.0)):
    from rmtpy.inference.delays import distribution as summarize

    values = np.asarray(samples, float)
    values = values.reshape(len(values), 1, 1, -1)
    return summarize(
        values,
        np.ones_like(values),
        np.asarray(edges, float),
        np.full(values.shape[:-1], np.nan),
    )
