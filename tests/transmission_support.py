import tempfile
from dataclasses import replace

import numpy as np
from matplotlib import pyplot as plt

from rmtpy import api
from tests.support import build_compound
from tests.test_transmission_measurement import experiment

PAIRS = ((0, 1, 1, 0), (0, 1, 0, 1), (0, 0, 1, 1))


def saved(
    root, *, seed=456, count=5, compound=None, contacts=None, indices=None, **options
):
    c = compound if compound is not None else build_compound(seed=seed)
    settings = dict(multipliers=(1.0,), energies=(-0.5, 0.0, 0.75), pairs=PAIRS)
    plan = experiment(
        c.ensemble, c if contacts is None else contacts, **(settings | options)
    )
    return api.save(
        api.sample(
            plan, indices=range(1, count + 1) if indices is None else indices, workers=1
        ),
        store=root,
    )


def estimate(run, **settings):
    return api.estimate(
        run, statistic=dict(kind="transmission", **settings), uncertainty="delete_draw"
    )


def predict(run, law="self_consistent", opening=0, **settings):
    return api.predict(
        run, model=dict(law=law, opening=opening, **settings), reference=None
    )


def retained(run, result):
    return api.load(api.attach(run, result), store=run.store)


def series(**fields):
    with tempfile.TemporaryDirectory() as root:
        record = estimate(saved(root))
    values = {key: array.copy() for key, array in record.values.items()}
    for key, vector in fields.items():
        axis = record.details["axes"][key].index("energy")
        np.moveaxis(values[key], axis, -1)[...] = vector
    return replace(record, values=values, calculation_digest=None)


def draw(product, quantity="T", predictions=(), **options):
    _, axis = plt.subplots()
    api.plot(product, axes=axis, quantity=quantity, predictions=predictions, **options)
    axis.figure.canvas.draw()
    return axis
