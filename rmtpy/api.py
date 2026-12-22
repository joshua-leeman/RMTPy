from . import sampling
from .draws import Sequence, draw
from .families import spectra
from .plans import plan
from .presentation import export, plot
from .records import Estimate, Prediction, Run, StagedSample
from .sampling import sample
from .store import _verify_run, attach, load, pool, save

__all__ = [
    "Sequence",
    "plan",
    "draw",
    "sample",
    "continue_sequence",
    "save",
    "load",
    "pool",
    "estimate",
    "predict",
    "attach",
    "plot",
    "export",
]


def continue_sequence(run: Run, *, sequence: Sequence, count: int) -> StagedSample:
    _verify_run(run)
    return sampling.continue_sequence(run, sequence=sequence, count=count)


def estimate(run: Run, *, statistic, uncertainty: str) -> Estimate:
    _verify_run(run)
    return spectra.estimate(run, statistic=statistic, uncertainty=uncertainty)


def predict(run: Run, *, model, reference: None) -> Prediction:
    _verify_run(run)
    return spectra.predict(run, model=model, reference=reference)
