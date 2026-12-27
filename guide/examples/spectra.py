from workflow import demonstrate

from rmtpy import api
from rmtpy.ensembles import GUE


def request():
    model = GUE(num_majoranas=8, seed=7101)
    plan = api.plan(
        model,
        "spectra",
        sequence=model.sequence,
        measurements=dict(
            coordinate="raw",
            fields=("energies",),
        ),
    )
    return plan, dict(
        kind="power",
        times=[0.0, 0.25, 0.75, 1.0],
        window=dict(kind="gaussian", center=0.0, width=0.7),
    )


if __name__ == "__main__":
    demonstrate("spectra", request, "connected")
