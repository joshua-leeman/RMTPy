import numpy as np
from workflow import demonstrate

from rmtpy import api
from rmtpy.ensembles import GUE


def request():
    model = GUE(num_majoranas=6, seed=7103)
    plan = api.plan(
        model,
        "widths",
        sequence=model.sequence,
        measurements=dict(
            coordinate="raw",
            fields=("energies", "intensity"),
            contacts=np.eye(4, 2) * [0.5, 1.0],
            multipliers=(1.0,),
            states=(0,),
            channels=(0, 1),
            totals=True,
        ),
    )
    return plan, dict(
        kind="widths",
        state=0,
        channel="total",
        scale="mean",
        edges=[0.0, 0.25, 0.5, 1.0, 2.0, 4.0],
    )


if __name__ == "__main__":
    demonstrate("widths", request, "density")
