import numpy as np
from workflow import demonstrate

from rmtpy import api
from rmtpy.ensembles import GUE


def request():
    model = GUE(num_majoranas=6, seed=7108)
    plan = api.plan(
        model,
        "delays",
        sequence=model.sequence,
        measurements=dict(
            coordinate="raw",
            fields=("packed",),
            contacts=np.eye(4, 2) * [0.5, 1.0],
            multipliers=(1.0,),
            energies=(-0.25, 0.0, 0.25),
        ),
    )
    return plan, dict(kind="delays", observable="trace")


if __name__ == "__main__":
    demonstrate("delays", request, "m0_mean")
