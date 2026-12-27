import numpy as np
from workflow import demonstrate

from rmtpy import api
from rmtpy.ensembles import GUE


def request():
    model = GUE(num_majoranas=6, seed=7106)
    plan = api.plan(
        model,
        "correlations",
        sequence=model.sequence,
        measurements=dict(
            coordinate="raw",
            fields=("amplitudes",),
            contacts=np.eye(4, 3) * [0.75, 1.0, 1.25],
            multipliers=(1.0,),
            units="energy",
            center=0.0,
            gaps=(-0.25, 0.0, 0.25),
            pairs=((0, 1, 1, 2),),
        ),
    )
    return plan, dict(kind="correlations", groups=3, reverse=False)


if __name__ == "__main__":
    demonstrate("correlations", request, "m0_normal_0_real")
