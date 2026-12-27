import numpy as np
from workflow import demonstrate

from rmtpy import api
from rmtpy.ensembles import GUE


def request():
    model = GUE(num_majoranas=6, seed=7105)
    plan = api.plan(
        model,
        "transmission",
        sequence=model.sequence,
        measurements=dict(
            coordinate="raw",
            fields=("amplitudes",),
            contacts=np.eye(4, 3) * [0.75, 1.0, 1.25],
            multipliers=(0.5, 1.0),
            energies=(-0.25, 0.0, 0.25),
        ),
    )
    return plan, dict(kind="transmission", contrast=[1, 0])


if __name__ == "__main__":
    demonstrate("transmission", request, "delta_T_0")
