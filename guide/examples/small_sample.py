"""Read a supported transmission and its unavailable deletion error."""

import argparse
import csv
from pathlib import Path

from transmission import request

from rmtpy import api


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root.resolve(strict=True) / "two-draw"
    root.mkdir(mode=0o700)
    store = root / "results"
    scratch = root / "scratch"
    store.mkdir()
    scratch.mkdir()
    plan, statistic = request()
    result = api.ensemble(
        plan, count=2, statistic=statistic, store=store, scratch=scratch
    )
    print("Parent", result.id)
    saved = api.load(result.id, store=store)
    path = root / "two.csv"
    api.export(saved, selection="values_and_errors", destination=path)
    with path.open(newline="", encoding="utf-8") as stream:
        rows = [r for r in csv.DictReader(stream) if r["quantity"] == "m0_T_0"]
    curve = saved.values["m0_T_0"]
    for i, row in enumerate(rows):
        print(row["x"], row["estimate"], row["status"], curve["se"][i], row["se_status"])
        if (
            row["status"] != "ok"
            or row["retained"] != "2"
            or row["se_status"] != "insufficient_deletions"
            or row["descriptive_se"]
            or curve["se"][i] is not None
            or float(row["estimate"]) != curve["estimate"][i]
        ):
            raise RuntimeError("Check support and the error column")
    if len(rows) != 3:
        raise RuntimeError("Expected three energy slots")


if __name__ == "__main__":
    main()
