from . import ensemble_store, presentation, sampling
from . import store as objects
from .calibration import calibrate
from .draws import Sequence, draw
from .ensemble import ensemble
from .ensemble_execution import execute_ensemble
from .ensemble_planning import plan_ensemble
from .ensemble_recovery import cleanup_ensemble
from .ensemble_store import Comparison, EnsembleResult
from .families import spectra
from .intervals import test_performance, validate_intervals
from .plans import EXPERIMENTS, capacity, plan
from .precision import assess
from .records import Result, Run, StagedSample
from .sampling import sample
from .store import check_reference, save

__all__ = [
    "EXPERIMENTS",
    "Sequence",
    "plan",
    "capacity",
    "draw",
    "sample",
    "ensemble",
    "plan_ensemble",
    "execute_ensemble",
    "cleanup_ensemble",
    "assess",
    "calibrate",
    "validate_intervals",
    "test_performance",
    "continue_sequence",
    "save",
    "load",
    "pool",
    "compare_transmission",
    "estimate",
    "predict",
    "attach",
    "plot",
    "histogram",
    "coefficient_statistics",
    "export",
]


def _verify_run(run):
    if isinstance(run, EnsembleResult | Comparison):
        raise ValueError(
            "Per-draw observations and group moments were not retained. Request this analysis in a new run"
        )
    objects._verify_run(run)


def load(id: str, *, store):
    if isinstance(id, str) and id.startswith(("ensemble-", "comparison-")):
        return ensemble_store.load(id, store=store)
    return objects.load(id, store=store)


def pool(runs):
    pieces = tuple(runs)
    for piece in pieces:
        if isinstance(piece, EnsembleResult | Comparison):
            _verify_run(piece)
    return objects.pool(pieces)


def attach(run, result):
    if isinstance(run, EnsembleResult):
        return ensemble_store.attach(run, result)
    return objects.attach(run, result)


def plot(estimate, *, predictions, axes, quantity=None, **settings):
    if isinstance(estimate, EnsembleResult):
        if (quantity is not None and estimate.metadata.get("version") != 2) or settings:
            raise ValueError(
                "Use the saved ensemble quantity. Other observables require a new run"
            )
        return ensemble_store.plot(
            estimate, predictions=predictions, axes=axes, quantity=quantity
        )
    return presentation.plot(
        estimate, predictions=predictions, axes=axes, quantity=quantity, **settings
    )


def export(result, *, selection, destination, **settings):
    if isinstance(result, EnsembleResult | Comparison):
        if settings:
            raise ValueError("No additional settings for an ensemble result")
        return ensemble_store.export(result, selection=selection, destination=destination)
    return presentation.export(
        result, selection=selection, destination=destination, **settings
    )


def continue_sequence(run: Run, *, sequence: Sequence, count: int) -> StagedSample:
    _verify_run(run)
    return sampling.continue_sequence(run, sequence=sequence, count=count)


def estimate(run: Run, *, statistic, uncertainty: str) -> Result:
    _verify_run(run)
    if run.plan.experiment == "delays":
        from . import delay_results

        return delay_results.estimate(run, statistic=statistic, uncertainty=uncertainty)
    if run.plan.experiment in ("correlations", "enhancement"):
        from .families import correlations, enhancement

        options = dict(statistic)
        kind = options.pop("kind", None)
        if uncertainty != "delete_group" or kind not in ("correlations", "enhancement"):
            raise ValueError(
                "Specify correlations or enhancement with whole-group deletion"
            )
        reference = options.get("reference")
        if reference is not None:
            _verify_run(reference)
            check_reference(run, reference)
        family = correlations if kind == "correlations" else enhancement
        return family.estimate(run, **options)
    if run.plan.experiment == "transmission":
        from .inference import transmission

        options = dict(statistic)
        if options.pop("kind", None) != "transmission" or uncertainty != "delete_draw":
            raise ValueError("Specify transmission with whole-draw deletion")
        reference = options.get("reference")
        if reference is not None:
            _verify_run(reference)
            if (
                reference.store != run.store
                or reference.plan.experiment != "transmission"
            ):
                raise ValueError("Supply a transmission reference in the same store")
        return transmission.estimate(run, **options)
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


def predict(
    run: Run | EnsembleResult, *, model, reference: Run | None
) -> Result | Comparison:
    if isinstance(run, EnsembleResult):
        return ensemble_store.predict(run, model=model, reference=reference)
    _verify_run(run)
    if run.plan.experiment == "delays":
        from . import delay_results

        return delay_results.predict(run, model=model, reference=reference)
    if run.plan.experiment in ("correlations", "enhancement"):
        from .theory import sweep

        if reference is not None:
            raise ValueError("Model comparisons use the recorded physical preparation")
        return sweep.predict(run, **model)
    if run.plan.experiment == "transmission":
        from .theory import comparison

        if reference is not None:
            raise ValueError("Specify the model on this physical preparation")
        return comparison.predict(run, **model)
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


def compare_transmission(
    *,
    store,
    resonance_id,
    opening,
    transmission_id,
    estimate_id,
    prediction_id,
    transmission_opening,
):
    from .theory.resonances import compare_transmission

    return compare_transmission(
        store=store,
        resonance_id=resonance_id,
        opening=opening,
        transmission_id=transmission_id,
        estimate_id=estimate_id,
        prediction_id=prediction_id,
        transmission_opening=transmission_opening,
    )
