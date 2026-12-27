# The complete two-doublet program

[Start with the three commands](../README.md#measure) · [Python file](examples/first_spectrum.py) · [Result fields](API.md#read-a-curve)

The plan fixes the law. The statistic fixes the observable. Only `measure` calls the sampler. Both later commands validate the saved experiment before reading the curve. The numerical check in `compare` compares **two evaluations of the population mean**. Its tolerance concerns floating-point agreement.

The following complete listing can be saved as `first_spectrum.py`. Use the README commands with the path to that file. The CLI takes `run STORE SCRATCH`, `reopen STORE PARENT_ID` or `compare STORE PARENT_ID`.

~~~python
"""Measure two doublets once, then reopen or compare by parent ID."""

import argparse
from math import isclose, sin
from pathlib import Path

from rmtpy import api
from rmtpy.ensembles import Poisson


def measure(store, scratch):
    if store == scratch or store.parent != scratch.parent:
        raise ValueError("Choose distinct sibling directories")
    if any(store.iterdir()) or any(scratch.iterdir()):
        raise ValueError("Use two fresh empty directories for this example")

    model = Poisson(num_majoranas=6, seed=123, eigvec_ensemble_flag="GSE")
    plan = api.plan(
        model,
        "spectra",
        sequence=model.sequence,
        measurements=dict(fields=("energies",), coordinate="raw"),
    )
    if plan.generation.dimension != 4 or plan.generation.radius != 6.0:
        raise ValueError("This example assumes D = 4 and R = 6")
    result = api.ensemble(
        plan,
        count=8,
        statistic=dict(kind="power", times=[0.0, 0.3, 1.0], window=None),
        store=store,
        scratch=scratch,
        workers=1,
    )
    print("Parent", result.id, flush=True)
    saved = api.load(result.id, store=store)
    if saved != result:
        raise RuntimeError("Check the published result before continuing")
    return saved


def theory(t):
    z = 6.0 * t
    return 1.0 if z == 0 else (1.0 + (sin(z) / z) ** 2) / 2


def check_parent(saved):
    metadata = getattr(saved, "metadata", {})
    if metadata.get("version") != 2 or metadata.get("count") != 8:
        raise ValueError("Use the eight-draw parent ID")
    plan = saved.metadata["plan"]
    generation = plan["sequence"]["generation"]
    request = saved.metadata["statistic"]
    if (
        plan["experiment"] != "spectra"
        or generation["law"] != "Poisson"
        or generation["frame"] != "GSE"
        or generation["dimension"] != 4
        or generation["radius"] != 6.0
        or generation["multiplicity"] != 2
        or plan["sequence"]["master_seed"] != 123
        or plan["sequence"]["stream"] != 0
        or request["kind"] != "power"
        or request["times"] != [0.0, 0.3, 1.0]
        or request["coordinate"] != "raw"
        or request["window"] is not None
    ):
        raise ValueError("Choose the saved two-doublet example")


def compare(saved):
    prediction = api.predict(
        saved, model=dict(law="paired_uniform", quantity="ordinary"), reference=None
    )
    for t, value in zip(saved.values["ordinary"]["x"], prediction.value, strict=True):
        if value is None or not isclose(value, theory(t), rel_tol=1e-12, abs_tol=1e-14):
            raise ValueError("Check the two-doublet prediction and input parameters")
    key = api.attach(saved, prediction)
    restored = api.load(key, store=saved.store)
    if restored != prediction:
        raise RuntimeError("Check the comparison stored with this parent")
    print("Comparison", key)
    print("Theory", restored.value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("run", "reopen", "compare"):
        command = actions.add_parser(name)
        command.add_argument("store", type=Path)
        if name == "run":
            command.add_argument("scratch", type=Path)
        else:
            command.add_argument("parent")
    args = parser.parse_args()
    if not args.store.is_absolute() or (
        args.action == "run" and not args.scratch.is_absolute()
    ):
        parser.error("Use absolute paths")
    store = args.store.resolve(strict=True)
    if args.action == "run":
        saved = measure(store, args.scratch.resolve(strict=True))
    else:
        if not args.parent.startswith("ensemble-"):
            parser.error("Use the printed ensemble parent ID")
        saved = api.load(args.parent, store=store)
    check_parent(saved)

    print("t, mean power, descriptive SE, retained, point status, SE status")
    curve = saved.values["ordinary"]
    keys = ("x", "estimate", "se", "retained", "status", "se_status")
    for row in zip(*(curve[key] for key in keys), strict=True):
        print(*row, sep=", ")
    if args.action == "compare":
        compare(saved)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as error:
        raise SystemExit(str(error)) from error
~~~
