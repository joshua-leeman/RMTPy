"""Check a second time grid on exactly the same single-doublet spectra."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

from rmtpy import api
from rmtpy.ensembles import Poisson


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    root = args.scratch.resolve(strict=True)
    target = args.summary.resolve()
    if target.is_relative_to(root) or target.exists():
        parser.error("Choose a new summary file outside scratch")
    model = Poisson(num_majoranas=4, seed=123, eigvec_ensemble_flag="GSE")
    plan = api.plan(
        model,
        "spectra",
        sequence=model.sequence,
        measurements=dict(fields=("energies",), coordinate="raw"),
    )
    rows = Path(mkdtemp(dir=root, prefix="doublet-"))
    print("Temporary rows", rows, flush=True)
    prefix = api.save(
        api.sample(plan, indices=range(1, 4), workers=1, store=rows), store=rows
    )
    suffix = api.continue_sequence(prefix, sequence=plan.sequence, count=5)
    run = api.save(api.pool([prefix, suffix]), store=rows)
    report = dict(
        measurement_id=plan.measurement_id,
        law="Poisson",
        frame="GSE",
        num_majoranas=4,
        seed=123,
        stream=0,
        indices=[1, 8],
        radius=plan.generation.radius,
        dimension=plan.dimension,
        coordinate="raw",
        time_unit="1/E",
        window=None,
        uncertainty="delete_draw",
        grids=[],
    )
    for times in ([0.0, 0.3, 1.0], [0.2, 0.4]):
        result = api.estimate(
            run,
            statistic=dict(kind="power", times=times, window=None),
            uncertainty="delete_draw",
        )
        key = api.attach(run, result)
        saved = api.load(key, store=rows)
        if saved.retained != 8 or saved.attempted != 8:
            raise RuntimeError("Incomplete sample")
        np.testing.assert_array_equal(saved.ordinary, np.ones(len(times)))
        np.testing.assert_array_equal(saved.ordinary_se, np.zeros(len(times)))
        report["grids"].append(
            dict(
                times=times,
                retained=saved.retained,
                ordinary=saved.ordinary.tolist(),
                se=saved.ordinary_se.tolist(),
            )
        )
    with target.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    if json.loads(target.read_text(encoding="utf-8")) != report:
        raise RuntimeError("Check the summary before cleanup")
    print(report["grids"])
    shutil.rmtree(rows)


if __name__ == "__main__":
    main()
