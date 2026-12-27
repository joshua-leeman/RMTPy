"""Measure observables on indexed Hamiltonians and reopen their estimates.

EXPERIMENTS lists the eight family names accepted by plan. Bind the physical
preparation there. For a fixed number of realizations use ensemble with a
store and, for grids, a separate scratch directory. Read estimates with their
support and error status. Attach compatible predictions later without sampling
again. Row analysis requires a separately saved sample.
"""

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
    """Verify and return the object named by id in store.

    An ensemble- ID retrieves a compact parent. A comparison- ID also resolves its
    parent. Other IDs use the saved row store. Missing, damaged or incompatible
    records fail validation. Reopening draws no new Hamiltonians.
    """
    if isinstance(id, str) and id.startswith(("ensemble-", "comparison-")):
        return ensemble_store.load(id, store=store)
    return objects.load(id, store=store)


def pool(runs):
    """Combine compatible row samples into a staged union.

    Accept saved runs or complete staged samples. Preserve parent IDs and original
    indices. Reject overlapping inputs, incompatible preparations and compact
    summaries. Save the returned sample separately if the union is to persist.
    """
    pieces = tuple(runs)
    for piece in pieces:
        if isinstance(piece, EnsembleResult | Comparison):
            _verify_run(piece)
    return objects.pool(pieces)


def attach(run, result):
    """Publish one compatible calculation and return its saved ID.

    Supply the verified numerical parent and a matching Comparison for compact data
    or Result for retained rows. Publication checks the binding and leaves the
    parent unchanged. If a write fails, reopen the parent and resolve any
    conflicting evidence before retrying the same attachment.
    """
    if isinstance(run, EnsembleResult):
        return ensemble_store.attach(run, result)
    return objects.attach(run, result)


def plot(estimate, *, predictions, axes, quantity=None, **settings):
    """Draw an estimate and compatible predictions on the supplied axes.

    Pass an iterable of predictions, empty for data alone. For a compact grid name
    the saved quantity explicitly. The default selects the first stored key.
    Missing values leave gaps and finite descriptive errors give bars. Return the
    artists on the compact path.

    In a delay request, observable="adjusted" selects the transmission-adjusted
    time delay. Identify the model and units when reporting the result.

    A compact scalar takes no quantity. Additional display settings belong to
    supported row displays. A mismatched prediction or unknown grid key is
    rejected.
    """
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
    """Write the selected data to a new destination.

    Use selection='values_and_errors' for compact summaries or attached
    comparisons. Grid CSV rows identify the parent, quantity, coordinate, units
    and status. Measurement rows include support and descriptive SE where
    available. Missing numeric entries are blank.

    Compact value export returns None. selection='precision' returns the path for
    a parent with a saved precision report. Compact exports reject existing files.
    Use fresh paths for row exports too. A retained width result can overwrite its
    destination. Available selections depend on the family.
    """
    if isinstance(result, EnsembleResult | Comparison):
        if settings:
            raise ValueError("No additional settings for an ensemble result")
        return ensemble_store.export(result, selection=selection, destination=destination)
    return presentation.export(
        result, selection=selection, destination=destination, **settings
    )


def continue_sequence(run: Run, *, sequence: Sequence, count: int) -> StagedSample:
    """Stage count additional draws after a named saved prefix.

    Supply a Run and a sequence represented by exactly indices 1 through N in the
    original environment. Return only the new staged suffix. A gap, foreign
    sequence or changed environment prevents continuation. Compact checkpoint
    recovery uses ensemble instead.
    """
    _verify_run(run)
    return sampling.continue_sequence(run, sequence=sequence, count=count)


def estimate(run: Run, *, statistic, uncertainty: str) -> Result:
    """Calculate an unsaved result from a verified row Run.

    Choose a statistic dictionary supported by the measured fields. Use
    uncertainty='delete_group' for ordered correlations and enhancement and
    'delete_draw' for whole-Hamiltonian deletion where supported. References must
    satisfy the family binding rules. Compact results cannot supply missing rows.
    """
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
    """Build a compatible prediction without publishing it.

    For a compact grid, pass a supported law and quantity in model and
    reference=None. A fixed comparator must also identify its parent, units,
    source and aligned values. Return a Comparison that can be attached
    separately.

    For a compact scalar use a fixed model with matching measurement_id, units and
    selectors, a source and a finite value. An estimated compact reference needs a
    suitable design at measurement time.

    For a saved Run, supply the family model and any permitted saved calibration
    Run. Return a row-based Result. Unsupported laws or mismatched references fail
    independently of the numerical parent.
    """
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
    """Calculate a histogram from retained spectral or resonance data.

    For spectra, supply edges to obtain a Histogram. For poles, choose an
    observable, opening and edges to obtain a ResonanceResult. Compact parents and
    unavailable coordinates cannot supply the required measurements.
    """
    _verify_run(run)
    if run.plan.experiment == "resonances":
        from .families.pole_statistics import histogram

        return histogram(run, **settings)
    return spectra.histogram(run, **settings)


def coefficient_statistics(run: Run, **settings):
    """Calculate coefficient summaries from a retained spectral or pole run.

    For spectra, give degree and grid to obtain Coefficients. For a resonance
    coefficient histogram, give opening, positive degree and edges to obtain a
    ResonanceResult. Both paths require compatible retained measurements.
    """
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
    """Attach a transmission overlay to a saved resonance run.

    Supply the two row-run IDs and the transmission estimate and prediction IDs in
    one store. Use zero-based opening positions. Match the generation law, signed
    physical contacts, opening selections and energy coverage. Return the new
    attachment ID. Incompatible or stale inputs fail. The series retain separate
    errors.
    """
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
