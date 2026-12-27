import argparse
from pathlib import Path

from rmtpy import api


def demonstrate(family, request, quantity, comparison=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "reopen"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve(strict=True) / family
    store = root / "results"
    scratch = root / "scratch"
    ticket = root / "parent.txt"
    if args.action == "run":
        plan, statistic = request()
        root.mkdir(mode=0o700)
        store.mkdir(mode=0o700)
        scratch.mkdir(mode=0o700)
        result = api.ensemble(
            plan,
            count=9,
            statistic=statistic,
            workers=1,
            store=store,
            scratch=scratch,
            checkpoint_every=3,
            retention="receipt",
        )
        with ticket.open("x", encoding="ascii") as file:
            print(result.id, file=file)
        saved = api.load(result.id, store=store)
        if saved != result or result.execution["attempts"] != 9:
            raise RuntimeError("Check the saved result and attempt ledger")
        if not api.cleanup_ensemble(saved, scratch=scratch):
            raise RuntimeError("Missing completion receipt")
    else:
        key = ticket.read_text(encoding="ascii").strip()
        saved = api.load(key, store=store)
        if saved.metadata["plan"]["experiment"] != family:
            raise ValueError("Wrong family")
        if comparison:
            comparison(saved, root)

    curve = saved.values[quantity]
    print(family, saved.id, saved.metadata["count"])
    print(curve["axis"], quantity, curve["units"], "SE retained status se_status")
    for row in zip(
        curve["x"],
        curve["estimate"],
        curve["se"],
        curve["retained"],
        curve["status"],
        curve["se_status"],
        strict=True,
    ):
        print(*row)
