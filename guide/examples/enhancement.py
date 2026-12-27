import numpy as np
from workflow import demonstrate

from rmtpy import api
from rmtpy.ensembles import GUE


def request():
    model = GUE(num_majoranas=6, seed=7107)
    plan = api.plan(
        model,
        "enhancement",
        sequence=model.sequence,
        measurements=dict(
            coordinate="raw",
            fields=("amplitudes",),
            contacts=np.eye(4, 3) * [0.75, 1.0, 1.25],
            multipliers=(0.5, 1.0),
            units="energy",
            center=0.0,
            directions=((0, 1), (1, 0)),
        ),
    )
    return plan, dict(kind="enhancement", groups=3, contrast=[1, 0])


if __name__ == "__main__":
    demonstrate("enhancement", request, "difference_0")
