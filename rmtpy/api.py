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
    "transmission_id",
    "compare_transmission",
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
    if run.plan.experiment == "resonances":
        from .families import open_powers, pole_statistics

        if uncertainty != "delete_draw":
            raise ValueError("Require whole-draw deletion")
        options = dict(statistic)
        kind = options.pop("kind", None)
        if kind == "open_powers":
            return open_powers.estimate(run, statistic=statistic, uncertainty=uncertainty)
        if kind == "resonance_histogram":
            return pole_statistics.histogram(run, **options)
        if kind == "complex_histogram":
            return pole_statistics.complex_histogram(run, **options)
        if (
            kind in ("visible_delay", "delay_correlation")
            and ("energies" if kind == "visible_delay" else "separations") in options
        ):
            return pole_statistics.delays(run, **options)
        raise ValueError("Specify an open-system observable and its grid")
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
    if run.plan.experiment == "resonances":
        from .theory import resonances

        if reference is not None or model.get("law") not in (
            "weisskopf",
            "delay_references",
            "pole_width_benchmarks",
        ):
            raise ValueError(
                "Specify a resonance prediction from the saved physical preparation"
            )
        return resonances.predict(run, **model)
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
    if run.plan.experiment == "resonances":
        from .families.pole_statistics import histogram

        return histogram(run, **settings)
    return spectra.histogram(run, **settings)


def coefficient_statistics(run: Run, **settings):
    _verify_run(run)
    if run.plan.experiment == "resonances":
        from .families.pole_statistics import histogram

        return histogram(run, observable="coefficient", **settings)
    return spectra.coefficient_statistics(run, **settings)


def transmission_id(directory):
    from .theory.resonances import transmission_id

    return transmission_id(directory)


def compare_transmission(
    *, store, resonance_id, opening, transmission_directory, source_id
):
    from .theory.resonances import compare_transmission

    return compare_transmission(
        store=store,
        resonance_id=resonance_id,
        opening=opening,
        transmission_directory=transmission_directory,
        source_id=source_id,
    )
