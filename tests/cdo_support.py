import tempfile
from pathlib import Path
from unittest import TestCase

from rmtpy import api


def state_plan(
    law="GSE", *, frame=None, precision="float64", seed=123, stream=0, **options
):
    ensemble = (
        dict(
            law=law,
            radius=2.0,
            precision=precision,
            energy_unit="E",
            num_majoranas=6,
            frame=frame,
        )
        if isinstance(law, str)
        else law
    )
    measurements = dict(
        fields=["energies", "populations"],
        coordinate="raw",
        initial=0,
        times=[1.2, 0, -0.4, 3, 1.2],
        tile=2,
    )
    return api.plan(
        ensemble,
        "states",
        sequence=api.Sequence(seed, stream=stream),
        measurements=measurements | options,
    )


class SavedStates(TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.store = Path(scratch.name)

    def save(self, plan=None, indices=(1, 2, 3, 4, 5)):
        data = api.sample(plan or state_plan(), indices=indices, workers=1)
        return api.save(data, store=self.store)

    def predict(self, run, law="measured", reference=None, **keywords):
        model = dict(law=law, **keywords)
        if reference is not None:
            model["reference_id"] = reference.id
        return api.predict(run, model=model, reference=reference)
