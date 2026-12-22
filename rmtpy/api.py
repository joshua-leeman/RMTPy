from . import sampling
from .draws import Sequence, draw
from .families import spectra
from .plans import capacity, plan
from .presentation import export, plot
from .records import Result, Run, StagedSample
from .sampling import sample
from .store import _verify_run, attach, load, pool, save

__all__ = [
    "Sequence",
    "plan",
    "capacity",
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
    "histogram",
    "coefficient_statistics",
    "export",
]


def continue_sequence(run: Run, *, sequence: Sequence, count: int) -> StagedSample:
    _verify_run(run)
    return sampling.continue_sequence(run, sequence=sequence, count=count)


def estimate(run: Run, *, statistic, uncertainty: str) -> Result:
    _verify_run(run)
    if statistic.get("kind") == "widths":
        from .families import width_statistics

        if run.plan.experiment != "widths":
            raise ValueError("Missing closed-state intensities")
        return width_statistics.estimate(
            run, statistic=statistic, uncertainty=uncertainty
        )
    if statistic.get("kind") == "populations":
        from .families import states

        if run.plan.experiment != "states":
            raise ValueError("Missing evolution rows")
        return states.estimate(run, statistic=statistic, uncertainty=uncertainty)
    return spectra.estimate(run, statistic=statistic, uncertainty=uncertainty)


def predict(run: Run, *, model, reference: Run | None) -> Result:
    _verify_run(run)
    if model.get("law") in ("finite_frame", "porter_thomas"):
        from .families import width_statistics

        if run.plan.experiment != "widths":
            raise ValueError("Missing physical channel preparation")
        return width_statistics.predict(run, model=model, reference=reference)
    if model.get("law") in ("measured", "fixed", "analytical"):
        from .families import states

        if run.plan.experiment != "states":
            raise ValueError("A population prediction requires a prepared state")
        if reference is not None:
            if not isinstance(reference, Run):
                raise ValueError("Supply a verified numerical reference")
            _verify_run(reference)
            if reference.store != run.store:
                raise ValueError(
                    "Save the reference in the same store to pin its content"
                )
        return states.predict(run, model=model, reference=reference)
    return spectra.predict(run, model=model, reference=reference)


def histogram(run: Run, **settings):
    _verify_run(run)
    return spectra.histogram(run, **settings)


def coefficient_statistics(run: Run, **settings):
    _verify_run(run)
    return spectra.coefficient_statistics(run, **settings)
