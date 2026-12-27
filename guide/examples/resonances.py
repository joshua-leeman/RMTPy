import numpy as np
from workflow import demonstrate

from rmtpy import api
from rmtpy.ensembles import GUE


def request():
    model = GUE(num_majoranas=6, seed=7104)
    plan = api.plan(
        model,
        "resonances",
        sequence=model.sequence,
        measurements=dict(
            coordinate="raw",
            fields=("poles",),
            contacts=np.eye(4, 2) * [0.5, 1.0],
            multipliers=(0.0, 1.0),
        ),
    )
    return plan, dict(kind="open_powers", times=[0.0, 0.25, 0.75, 1.0])


if __name__ == "__main__":
    demonstrate("resonances", request, "opening1_poles_ordinary")
