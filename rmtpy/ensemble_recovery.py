import copy
import json
import os
import re
from contextlib import contextmanager
from dataclasses import fields

from . import ensemble_grid as grid
from . import ensemble_store as storage
from .ensemble_store import encode, identity
from .records import Receipt, environment


def pack(receipt):
    if isinstance(receipt, Receipt):
        return dict(
            index=receipt.indices[0],
            elapsed=receipt.elapsed_ns,
            checksum=receipt.checksum,
            rows=[
                {
                    f.name: grid._array(getattr(row, f.name))
                    for f in fields(row)
                    if f.name == "status" or getattr(row, f.name) is not None
                }
                for row in receipt.observations
            ],
        )
    return dict(
        index=receipt.index,
        slots=[x.record() for x in receipt.slots],
        reasons=list(receipt.reasons),
        checksum=receipt.digest(),
    )


def unpack(state, data):
    i = data["index"]
    if type(i) is not int or not state.completed < i <= state.count:
        raise ValueError("Out-of-range buffered receipt")
    if isinstance(state, grid.GridReduction):
        receipt = Receipt(
            worker=0,
            indices=(i,),
            observations=tuple(grid._observation(x) for x in data["rows"]),
            attempt=state.work,
            plan_id=state.plan.id,
            environment=environment(),
            elapsed_ns=data["elapsed"],
            checksum=data["checksum"],
        )
        state.validate(receipt)
    else:
        from .ensemble import Contribution

        receipt = Contribution(
            state.work, i, state.restore_slots(data["slots"]), tuple(data["reasons"])
        )
        state.validate(receipt)
    if encode(pack(receipt)) != encode(data):
        raise ValueError("Mismatched buffered receipt")
    return receipt


def snapshot(state):
    data = state.snapshot()
    if state.waiting:
        data["waiting"] = [pack(state.waiting[i]) for i in sorted(state.waiting)]
    return data


def restore(state, data):
    prefix = data.copy()
    waiting = prefix.pop("waiting", [])
    state.restore(prefix)
    previous = state.completed
    for item in waiting:
        receipt = unpack(state, item)
        i = item["index"]
        if i <= previous:
            raise ValueError("Duplicate or noncanonical buffered receipt")
        state.waiting[i] = receipt
        previous = i
    if encode(snapshot(state)) != encode(data):
        raise ValueError("Invalid recovery state")


def read_checkpoint(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("A verified checkpoint is required")
    payload = path.read_bytes()
    envelope = json.loads(payload)
    if (
        type(envelope) is not dict
        or set(envelope) != {"state", "digest"}
        or type(envelope["state"]) is not dict
        or envelope["digest"] != identity(envelope["state"])
        or encode(envelope) != payload
    ):
        raise ValueError("Checkpoint checksum mismatch")
    return envelope["state"]


def _extends(current, proposed, waiting, candidate):
    old = current.get("completed", len(current.get("receipts", ())))
    new = proposed.get("completed", len(proposed.get("receipts", ())))
    if new < old:
        raise ValueError("Stale replacement checkpoint")
    for k in ("receipts", "retries", "failures"):
        a = current.get(k, [])
        if proposed.get(k, [])[: len(a)] != a:
            raise ValueError("Conflicting checkpoint prefix")
    future = {x["index"]: x for x in proposed.get("waiting", [])}
    for item in current.get("waiting", []):
        if item["index"] > new and future.get(item["index"]) != item:
            raise ValueError("Lost or conflicting buffered receipt")
    for i, receipt in waiting.items():
        if i <= new:
            candidate.accept(receipt)
    if old == new:
        for key, value in current.items():
            if key not in ("retries", "waiting") and proposed[key] != value:
                raise ValueError("Conflicting checkpoint content")


def _preserve(pending, state, space):
    root = pending.parent.parent
    digest = storage.checkpoint_digest(pending)
    held = root / f".held-{state.work}-{digest}"
    space.check(root, 0, 0)
    if storage._present(held):
        if not held.samefile(pending):
            raise ValueError("Existing recovery fragment")
    else:
        if pending.stat().st_nlink != 1:
            raise ValueError("Unexpected links to recovery fragment")
        os.link(pending, held)
        storage._sync(root)
        space.fragments += (held,)
    if not held.samefile(pending) or storage.checkpoint_digest(held) != digest:
        raise ValueError("Changed recovery fragment")
    pending.unlink()


def _recover(path, state, space):
    work = path.parent
    candidates = list(work.glob(".checkpoint-next*"))
    current = read_checkpoint(path) if storage._present(path) else None
    if candidates:
        if len(candidates) != 1 or not storage._present(candidates[0]):
            raise ValueError("Ambiguous recovery files")
        pending = candidates[0]
        if current is not None:
            prior = copy.deepcopy(state)
            restore(prior, current)
            waiting = prior.waiting
            del prior
        base = storage.checkpoint_digest(path)
        legacy = pending.name == ".checkpoint-next"
        match = re.fullmatch(
            r"\.checkpoint-next-([a-f0-9]{64}|initial)-([a-f0-9]{64})-([a-f0-9]{64})",
            pending.name,
        )
        if not legacy and (not match or match[1] != base):
            raise ValueError("Conflicting predecessor checkpoint")
        try:
            proposed = read_checkpoint(pending)
        except json.JSONDecodeError, UnicodeDecodeError:
            partial = pending.read_bytes()
            if legacy:
                if current is None or not re.fullmatch(
                    rb'\{"digest":"[a-f0-9]{0,64}', partial
                ):
                    raise
            else:
                header = b'{"digest":"' + match[3].encode() + b'","state":{'
                if not header.startswith(partial) and not partial.startswith(header):
                    raise
            _preserve(pending, state, space)
        else:
            if (
                legacy
                or storage.checkpoint_digest(pending) != match[2]
                or identity(proposed) != match[3]
            ):
                raise ValueError("Unbound replacement checkpoint")
            candidate = copy.deepcopy(state)
            restore(candidate, proposed)
            if current is not None:
                _extends(current, proposed, waiting, candidate)
            elif proposed != snapshot(state):
                raise ValueError("Invalid initial checkpoint")
            os.replace(pending, path)
            current = proposed
        storage._sync(work)
    if current is None:
        if any(work.iterdir()):
            raise ValueError("A verified checkpoint is required")
        return False
    restore(state, current)
    space.committed = storage.checkpoint_digest(path)
    return True


@contextmanager
def locked(work):
    import fcntl

    if work.is_symlink() or not work.is_dir():
        raise ValueError("Missing or unsafe recovery directory")
    fd = os.open(work, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not os.path.samestat(os.fstat(fd), work.lstat()):
            raise ValueError("Recovery directory changed")
        yield
    finally:
        os.close(fd)


def work_id(result):
    from .ensemble import _specification

    m = result.metadata
    if m["version"] == 2:
        spec = {
            k: m[k]
            for k in (
                "version",
                "plan",
                "measurement_id",
                "count",
                "statistic",
                "method",
                "uncertainty",
                "environment",
            )
        }
    else:
        obs = m.get("observable")
        spec = _specification(
            grid.restore_plan(m),
            m["count"],
            tuple(m["direction"]) if m["direction"] is not None else None,
            m["groups"],
            m["environment"],
            m.get("channel"),
            m.get("contrast"),
            obs if obs in ("sum_T", "survival", "delta_survival", "ordinary") else None,
            m.get("time") if obs == "ordinary" else None,
        )
    if "precision" in m:
        spec["precision"] = m["precision"]["request"]
    return identity(spec)


def _finish(work, expected, retention, target, stamp):
    checkpoint = work / "checkpoint.json"
    if storage._present(checkpoint):
        if storage.checkpoint_digest(checkpoint) != expected:
            raise ValueError("Changed checkpoint during cleanup")
        if storage.stamp(target) != stamp:
            raise ValueError("Publication changed before cleanup")
        if retention != "manual":
            checkpoint.unlink()
    if retention == "automatic" and not any(work.iterdir()):
        work.rmdir()
    storage._sync(work.parent)


def completed(root, key, store, retention, space=None, expected=None):
    paths = list(root.glob(f".complete-{key}-*"))
    if not paths:
        return None
    if len(paths) != 1:
        raise ValueError("Ambiguous completion receipts")
    work = paths[0]
    match = re.fullmatch(
        rf"\.complete-{key}-([a-f0-9]{{64}})-([a-f0-9]{{64}})", work.name
    )
    if not match:
        raise ValueError("Invalid completion receipt")
    with locked(work):
        target = store / ("ensemble-" + match[1] + ".json")
        if any(p.name != "checkpoint.json" for p in work.iterdir()):
            raise ValueError("Unexpected file in completion directory")
        if space and not storage._present(target):
            path = work / "checkpoint.json"
            if (
                storage.checkpoint_digest(path) != match[2]
                or read_checkpoint(path)["work"] != key
            ):
                raise ValueError("Missing publication and verified checkpoint")
            prior = root / ("ensemble-" + key)
            if prior.exists() or prior.is_symlink():
                raise ValueError("Existing work directory")
            work.rename(prior)
            storage._sync(root)
            return None
        stamp = storage.stamp(target)
        result = storage.load("ensemble-" + match[1], store=store)
        if work_id(result) != key or expected is not None and expected != result:
            raise ValueError("Mismatched completion receipt")
        if space:
            space.work = work
            space.check(store, 0, 0, visible=store / (result.id + ".json"))
        _finish(work, match[2], retention, target, stamp)
        return result


def cleanup_ensemble(result, *, scratch):
    """Release completed work for one verified compact result.

    Supply the original scratch root. Return True after reconciling the matching
    completion receipt or False if none exists. The published result remains in its
    store. Changed checkpoints, foreign files or inconsistent publications stop
    cleanup. This function cannot discard an unfinished run.
    """
    if not isinstance(result, storage.EnsembleResult):
        raise ValueError("Supply a verified ensemble result")
    storage.verify(result)
    root = storage.directory(scratch)
    return (
        completed(root, work_id(result), result.store, "automatic", expected=result)
        is not None
    )


@contextmanager
def workspace(scratch, store, state, space, resume, retention, initialize):
    if scratch is None:
        yield None
        return
    root = storage.directory(scratch)
    if root.is_relative_to(store) or store.is_relative_to(root) or root == root.cwd():
        raise ValueError("Keep scratch separate from the store and working directory")
    work = root / ("ensemble-" + state.work)
    space.fragments = tuple(sorted(root.glob(f".held-{state.work}-*")))
    if any(root.glob(f".complete-{state.work}-*")):
        if work.exists() or work.is_symlink() or not resume:
            raise FileExistsError("Resolve the existing completion receipt")
        result = completed(root, state.work, store, retention, space)
        if result is not None:
            yield result
            return
    if not resume:
        space.check(root, 3 * max(4096, root.stat().st_blksize), 3, preflight=True)
        work.mkdir(mode=0o700)
    space.work = work
    path = work / "checkpoint.json"
    with locked(work):
        if not resume or not _recover(path, state, space):
            try:
                initialize()
            except BaseException:
                if not any(work.iterdir()):
                    work.rmdir()
                raise
        if space.fragments:
            state.execution["held"] = [p.name for p in space.fragments]
        yield None
        if (
            read_checkpoint(path) != snapshot(state)
            or storage.checkpoint_digest(path) != space.committed
        ):
            raise ValueError("Checkpoint changed before cleanup")
        result = space.published
        if result is None or work_id(result) != state.work:
            raise ValueError("Verify publication before cleanup")
        if any(p != path for p in work.iterdir()):
            raise ValueError("Unexpected file in recovery directory")
        final = root / f".complete-{state.work}-{result.id[9:]}-{space.committed}"
        if final.exists() or final.is_symlink():
            raise FileExistsError("Completion receipt already exists")
        # Bind the verified publication and checkpoint before releasing temporary data.
        work.rename(final)
        storage._sync(root)
        _finish(
            final,
            space.committed,
            retention,
            store / (result.id + ".json"),
            space.publication_stamp,
        )
