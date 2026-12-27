import errno
import json
import os
import re
import resource
import select
import stat
import sys
import tempfile
from concurrent.futures.process import BrokenProcessPool
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import monotonic, sleep

from rmtpy import ensemble, ensemble_grid, ensemble_recovery
from rmtpy.draws import DrawError
from rmtpy.ensemble_execution import ensure_threads
from rmtpy.ensemble_recovery import locked
from rmtpy.ensemble_store import encode, identity
from rmtpy.records import environment


def high_water():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )


def send(stream, data):
    stream.write(encode([identity(data), data]) + b"\n")
    stream.flush()


def receive(stream, limit):
    line = stream.readline(limit + 1)
    if not line or len(line) <= limit and not line.endswith(b"\n"):
        raise BrokenProcessPool("Rank disconnected")
    if len(line) > limit:
        raise ValueError("Incomplete or oversized rank message")
    digest, data = json.loads(line)
    if digest != identity(data) or encode([digest, data]) + b"\n" != line:
        raise ValueError("Invalid rank message")
    return data


def _endpoint(stack, path, *, read):
    flags = os.O_RDONLY if read else os.O_WRONLY
    fd = os.open(path, flags | os.O_NONBLOCK | os.O_NOFOLLOW)
    stream = stack.enter_context(os.fdopen(fd, "rb" if read else "wb"))
    if not stat.S_ISFIFO(os.fstat(fd).st_mode):
        raise ValueError("Expected a local pipe")
    os.set_blocking(fd, True)
    return stream


def _incoming(stack, path):
    os.mkfifo(path, 0o600)
    source = _endpoint(stack, path, read=True)
    anchor = _endpoint(stack, path, read=False)
    return source, anchor


def _first(pair, folder, limit):
    stream, anchor = pair
    end = monotonic() + 30
    while not select.select([stream], [], [], 0.05)[0]:
        if (
            not (folder / "out-0").is_fifo()
            or any(folder.glob("exit-*"))
            or monotonic() >= end
        ):
            raise BrokenProcessPool("Missing rank or coordinator")
    anchor.close()
    return receive(stream, limit)


def _hello(key, folder, rank, pid):
    return [
        key,
        folder.name,
        os.environ["SLURM_JOB_ID"],
        rank,
        pid,
        identity(environment()),
    ]


def _measure(plan, selection, work, index, system):
    try:
        receipt = ensemble._measure(plan, selection, work, index, system)
    except DrawError as exc:
        if exc.index != index:
            raise
        return ["draw", exc.reason]
    except OSError:
        return ["failed", None]
    return ["ok", ensemble_recovery.pack(receipt)]


def serve(folder, key, verify):
    rank = int(os.environ["SLURM_PROCID"])
    workers = int(os.environ["SLURM_NTASKS"])
    if (
        not 0 <= rank < workers
        or not re.fullmatch("step-[a-z0-9_]+", folder.name)
        or folder.is_symlink()
    ):
        raise ValueError("Invalid rank or step")
    with ExitStack() as stack:
        commands = _incoming(stack, folder / f"in-{rank}")
        replies = _endpoint(stack, folder / f"out-{rank}", read=False)
        hello = _hello(key, folder, rank, os.getpid())
        send(replies, hello)
        job = _first(commands, folder, 2**31)
        if identity(job) != key or Path(job["request"]["scratch"]) != folder.parent:
            raise ValueError("Foreign step")
        verify(job)
        task = job["request"]
        system = environment()
        plan = ensemble_grid.restore_plan(task)
        spec, selection = ensemble.prepare(
            plan,
            count=job["count"],
            scratch=task["scratch"],
            system=system,
            precision=task["precision"],
            memory=job["required_memory"],
            **task["selection"],
        )
        work = identity(spec)
        send(replies, [work, ensure_threads(job["threads"])])
        previous = 0
        last_index = 0
        completed = False
        while True:
            try:
                ticket = receive(commands[0], 4096)
            except BrokenProcessPool:
                return
            if ticket == [*hello, work, "close"]:
                send(replies, [ticket, high_water()])
                return
            sequence, index = ticket[-2:]
            if (
                type(sequence) is not int
                or sequence <= previous
                or type(index) is not int
                or not 1 <= index <= job["count"]
                or index < last_index
                or index == last_index
                and completed
                or (index - 1) % workers != rank
                or encode(ticket) != encode([*hello, work, sequence, index])
            ):
                raise ValueError("Foreign or repeated assignment")
            previous = sequence
            result = _measure(plan, selection, work, index, system)
            last_index, completed = index, result[0] == "ok"
            send(replies, [ticket, *result])
            send(replies, ticket)


class Pending:
    def __init__(self, pool, stream, ticket):
        self.pool = pool
        self.stream = stream
        self.ticket = ticket

    def result(self):
        try:
            ticket, status, data = receive(self.stream, self.pool.job["required_memory"])
            if encode(ticket) != encode(self.ticket) or encode(
                receive(self.stream, 4096)
            ) != encode(ticket):
                raise ValueError("Foreign or duplicated rank receipt")
        except (BrokenProcessPool, OSError) as error:
            self.pool.lost = True
            raise BrokenProcessPool("Missing rank receipt") from error
        index = self.ticket[-1]
        if status == "draw" and type(data) is str:
            raise DrawError(index, data)
        if status == "failed" and data is None:
            raise OSError(f"Rank failed on index {index}")
        if status != "ok" or data["index"] != index:
            raise ValueError("Wrong original index or status")
        return ensemble_recovery.unpack(self.pool.state, data)


class RankPool:
    def __init__(self, job, state, usage):
        self.job = job
        self.state = state
        self.usage = usage
        self.lost = False
        self.channels = []

    def start(self, stack, folder):
        begin = monotonic()
        key = identity(self.job)
        ranks = range(self.job["workers"])
        readers = [_incoming(stack, folder / f"out-{rank}") for rank in ranks]
        print(folder.name, flush=True)
        for rank, pair in enumerate(readers):
            hello = _first(pair, folder, 4096)
            pid = hello[4]
            if (
                type(pid) is not int
                or pid <= 0
                or encode(hello) != encode(_hello(key, folder, rank, pid))
            ):
                raise ValueError("Foreign rank, job or numerical environment")
            self.usage.register(pid)
            try:
                stream = _endpoint(stack, folder / f"in-{rank}", read=False)
                self.channels.append((stream, pair[0], hello))
                send(stream, self.job)
            except OSError as exc:
                if exc.errno not in (errno.ENXIO, errno.EPIPE):
                    raise
                raise BrokenProcessPool("Rank exited during admission") from exc
        for _, replies, _ in self.channels:
            if receive(replies, 4096) != [
                self.state.work,
                ensure_threads(self.job["threads"]),
            ]:
                raise ValueError("Rank admission failed")
        self.usage.startup = max(self.usage.startup, monotonic() - begin)

    def finish(self):
        for writer, reader, hello in self.channels:
            close = [*hello, self.state.work, "close"]
            send(writer, close)
            acknowledgment = receive(reader, 4096)
            if type(acknowledgment) is not list or len(acknowledgment) != 2:
                raise ValueError("Unexpected trailing rank receipt")
            answer, peak = acknowledgment
            if (
                encode(answer) != encode(close)
                or type(peak) is not int
                or peak <= 0
                or reader.read(1)
            ):
                raise ValueError("Unexpected trailing rank receipt")
            self.usage.worker = max(self.usage.worker, peak)
            if self.usage.worker > self.usage.limit:
                raise MemoryError("Rank memory limit reached")

    def submit(self, function, plan, selection, work, index, system):
        if (
            function is not ensemble._measure
            or work != self.state.work
            or system != environment()
        ):
            raise ValueError("Foreign rank task")
        writer, reader, hello = self.channels[(index - 1) % len(self.channels)]
        self.usage.attempts += 1
        ticket = [*hello, work, self.usage.attempts, index]
        try:
            send(writer, ticket)
        except OSError as exc:
            self.lost = True
            raise BrokenProcessPool("Cannot dispatch to rank") from exc
        return Pending(self, reader, ticket)


def _discard(folder, workers):
    owned = []
    for path in folder.iterdir():
        info = path.lstat()
        pipe = re.fullmatch(r"(?:in|out)-([0-9]+)", path.name)
        if (
            info.st_uid != os.getuid()
            or info.st_nlink != 1
            or not (
                pipe
                and int(pipe[1]) < workers
                and stat.S_ISFIFO(info.st_mode)
                or re.fullmatch("exit-[0-9]+", path.name)
                and stat.S_ISREG(info.st_mode)
                and not info.st_size
            )
        ):
            raise ValueError("Unexpected rank exchange file")
        owned.append((path, info))
    for path, info in sorted(owned, key=lambda pair: pair[0].name.startswith("exit-")):
        if not os.path.samestat(info, path.lstat()):
            raise ValueError("Changed rank endpoint")
        path.unlink()
    folder.rmdir()


def recover_exchange(root, work):
    pending = list(root.glob(f"step-{work}_*"))
    if not pending:
        return
    with locked(root / ("ensemble-" + work)):
        for folder in pending:
            match = re.fullmatch(f"step-{work}_([1-9][0-9]*)_[a-z0-9_]{{8}}", folder.name)
            info = folder.lstat()
            if (
                not match
                or not stat.S_ISDIR(info.st_mode)
                or info.st_uid != os.getuid()
                or info.st_mode & 0o077
                or any(folder.iterdir())
                and len(list(folder.glob("exit-*"))) != 1
            ):
                raise ValueError("Unconfirmed former rank step")
            _discard(folder, int(match[1]))


def _finish(folder, started, workers, deadline):
    code = None
    if started:
        end = min(monotonic() + 30, deadline)
        while not (markers := list(folder.glob("exit-*"))):
            if monotonic() >= end:
                raise TimeoutError("Unconfirmed rank shutdown")
            sleep(0.01)
        (marker,) = markers
        if (
            not re.fullmatch("exit-[0-9]+", marker.name)
            or not stat.S_ISREG(marker.lstat().st_mode)
            or marker.stat().st_size
        ):
            raise ValueError("Invalid step status")
        code = int(marker.name[5:])
    _discard(folder, workers)
    return code


@contextmanager
def _step(job, state, usage):
    pool = RankPool(job, state, usage)
    folder = Path(
        tempfile.mkdtemp(
            dir=job["request"]["scratch"], prefix=f"step-{state.work}_{job['workers']}_"
        )
    )
    try:
        with ExitStack() as stack:
            pool.start(stack, folder)
            yield pool
            if not pool.lost:
                pool.finish()
    finally:
        usage.clear()
        started = (folder / f"out-{job['workers'] - 1}").is_fifo()
        if started and stat.S_ISFIFO((folder / "out-0").lstat().st_mode):
            (folder / "out-0").unlink()
        code = _finish(folder, started, job["workers"], usage.deadline)
    if code and not pool.lost:
        raise BrokenProcessPool("Unexpected rank launcher failure")


@contextmanager
def ranks(job, state, usage):
    with ExitStack() as steps:
        for attempt in range(job["request"]["controls"]["retries"] + 1):
            if usage.deadline - monotonic() <= usage.startup:
                raise TimeoutError("Insufficient time to start another rank step")
            try:
                pool = steps.enter_context(_step(job, state, usage))
            except BrokenProcessPool:
                if (
                    attempt == job["request"]["controls"]["retries"]
                    or monotonic() >= usage.deadline
                ):
                    raise
            else:
                yield pool
                return
