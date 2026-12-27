import re
from collections import Counter
from dataclasses import dataclass
from math import prod

import numpy as np

from . import plans
from .ensemble_grid import finite, series
from .ensemble_store import encode, identity
from .families.transmission import REASONS, RECOVERY, ROUTES, slots


def _ordered(values):
    if type(values) not in (tuple, list):
        raise ValueError("Preserve the order of the requested channel slots")
    return tuple(values)


def _indices(values, count):
    if (
        type(values) not in (tuple, list)
        or not values
        or any(type(i) is not int or not 1 <= i <= count for i in values)
        or sorted(set(values)) != list(values)
    ):
        raise ValueError("Specify increasing original indices")
    return list(values)


def request(plan, count, statistic):
    data = statistic.copy()
    kind = data.pop("kind", None)
    contrast = data.pop("contrast", None)
    conditional = data.pop("conditional", False)
    selected = data.pop("indices", None)
    reference = data.pop("reference", None)
    transmission = plan.experiment == "transmission"
    if kind not in (
        ("transmission",) if transmission else ("correlations", "enhancement")
    ):
        raise ValueError("Specify a compatible channel statistic")
    if type(conditional) is not bool or (
        contrast is None
        and (conditional or selected is not None or reference is not None)
    ):
        raise ValueError("Specify a contrast for reference treatment")
    if contrast is not None:
        if (
            type(contrast) not in (tuple, list)
            or len(contrast) != 2
            or any(
                type(i) is not int or not 0 <= i < len(plan.multipliers) for i in contrast
            )
        ):
            raise ValueError("Select two measured strength positions")
        contrast = list(contrast)
    if selected is not None or reference is not None:
        selected, reference = _indices(selected, count), _indices(reference, count)
        if len(selected) + len(reference) != count or set(selected).intersection(
            reference
        ):
            raise ValueError("Independent cohorts must partition the full request")
    stat = dict(
        kind=kind,
        contrast=contrast,
        conditional=conditional,
        indices=selected,
        reference=reference,
    )
    enhancement = kind == "enhancement"
    key = "directions" if enhancement else "pairs"
    try:
        choices = tuple(_ordered(p) for p in _ordered(data.pop(key, getattr(plan, key))))
        if transmission:
            columns = _ordered(data.pop("columns", plan.columns))
            if not set(slots(plan.contacts.channels, choices, columns)) <= set(
                plan.slots
            ):
                raise ValueError("Request only measured amplitude slots")
            stat["columns"] = list(columns)
        else:
            groups = data.pop("groups", 3)
            if type(groups) is not int or groups < 3:
                raise ValueError("Specify at least three original-index groups")
            stat["groups"] = groups
            if not enhancement:
                reverse = data.pop("reverse", False)
                if type(reverse) is not bool:
                    raise ValueError("Select a boolean endpoint reversal")
                stat["reverse"] = reverse
            if not choices or len(set(choices)) != len(choices):
                raise ValueError("Specify distinct measured ordered channels")
            plans.require_slots(plan, choices, enhancement)
    except TypeError as exc:
        raise ValueError("Invalid channel selection") from exc
    if data:
        raise ValueError("Unsupported channel option")
    stat[key] = list(map(list, choices))
    return stat


def _bounds(plan, count, stat):
    c = plan.contacts.channels
    m = len(plan.multipliers)
    p = len(stat.get("pairs", stat.get("directions")))
    s = len(plan.slots)
    k = plan.amplitude_shape[1]
    arms = 2 if stat["contrast"] is not None else 0
    probes = prod(plan.amplitude_shape[:-1])
    if plan.experiment == "transmission":
        gram = 2 * (2 * c + 2) ** 2
        entries = k * (
            (m + 2 * arms) * (10 * s + 16 * c + 32 * p + gram)
            + m * len(stat["columns"]) * gram
        )
        points = k * (m + arms) * (8 * s + 12 * c + 10 * p + 24)
    else:
        groups = stat["groups"]
        entries = groups * ((m + arms) * k * 18 * p + 4 * m * s)
        points = (m + arms) * (k * p * 42 + s * 12) + probes * groups
    support = probes * (4096 + 48 * count)
    return entries, points, support


def checkpoint_bytes(plan, count, stat):
    entries, _, support = _bounds(plan, count, stat)
    return entries * 2800 + support + 16384


def capacity(plan, count, stat):
    entries, points, support = _bounds(plan, count, stat)
    return 4096 * entries + 2048 * points, 2048 * points + support + 65536


def check_failures(count, failures):
    previous = 0
    for i, reasons in failures:
        if (
            type(i) is not int
            or not previous < i <= count
            or type(reasons) is not list
            or len(reasons) != 1
            or reasons[0]
            not in (
                "projection",
                "solver_status",
                "shape",
                "precision",
                "nonfinite",
                "unsorted",
            )
        ):
            raise ValueError("Invalid channel draw failure")
        previous = i


@dataclass(frozen=True)
class Domain:
    settings: tuple
    reference: bool = False


def domains(plan, stat):
    transmission = stat["kind"] == "transmission"
    enhancement = stat["kind"] == "enhancement"

    def settings(m, k):
        if transmission:
            return ((m, k),)
        if enhancement:
            return ((m, plan.gaps.index(0.0), 0),)
        return ((m, k, 0), (m, k, 1))

    for k in range(1 if enhancement else plan.amplitude_shape[1]):
        for m in range(len(plan.multipliers)):
            yield ("level", m, k), Domain(settings(m, k))
        if stat["contrast"] is not None:
            a, b = stat["contrast"]
            if stat["reference"] is None:
                yield ("paired", k), Domain(settings(a, k) + settings(b, k))
            else:
                yield ("left", k), Domain(settings(a, k))
                yield ("right", k), Domain(settings(b, k), True)
    if not transmission and 0.0 in plan.gaps:
        for m in range(len(plan.multipliers)):
            yield ("center", m), Domain(((m, plan.gaps.index(0.0), 0),))


def _engine(plan):
    if plan.experiment == "transmission":
        from . import transmission_grid

        return transmission_grid
    from . import ordered_grid

    return ordered_grid


def _probes(plan):
    return {
        key: dict(routes={}, excluded=[]) for key in np.ndindex(plan.amplitude_shape[:-1])
    }


def _inspect(plan, probes, count, failures):
    check_failures(count, failures)
    if type(probes) is not list or len(probes) != prod(plan.amplitude_shape[:-1]):
        raise ValueError("Invalid channel probe count")
    failed = {
        i: "projection" if reasons[0] == "projection" else "eigensystem"
        for i, reasons in failures
    }
    result = _probes(plan)
    for key, probe in zip(result, probes, strict=True):
        if set(probe) != {"routes", "excluded"} or type(probe["routes"]) is not dict:
            raise ValueError("Invalid channel probe evidence")
        reasons = Counter()
        for route, n in probe["routes"].items():
            reason, method, fallback, recovery = route.split("/")
            if (
                type(n) is not int
                or n < 1
                or reason not in REASONS
                or method not in ROUTES
                or fallback not in (*REASONS, "absent")
                or recovery not in (*RECOVERY, "absent")
            ):
                raise ValueError("Invalid channel solver evidence")
            reasons[reason] += n
        previous = 0
        invalid = {}
        for i, why in probe["excluded"]:
            if type(i) is not int or not previous < i <= count or why not in REASONS[1:]:
                raise ValueError("Invalid failed probe")
            invalid[i] = why
            previous = i
        if (
            any(invalid.get(i) != reason for i, reason in failed.items())
            or sum(reasons.values()) != count
            or reasons["ok"] != count - len(invalid)
            or Counter(invalid.values())
            != {k: v for k, v in reasons.items() if k != "ok"}
        ):
            raise ValueError("Inconsistent channel probe support")
        result[key] = probe
    return result


def support(plan, stat, count, probes):
    groups = stat.get("groups", 1)

    def sizes(indices):
        if indices is None:
            q, r = divmod(count, groups)
            return tuple(q + int(j < r) for j in range(groups))
        counts = [0] * groups
        for i in indices:
            if i <= count:
                counts[(i - 1) % groups] += 1
        return tuple(counts)

    cohorts = [
        None if stat[x] is None else set(stat[x]) for x in ("indices", "reference")
    ]
    initial = list(map(sizes, cohorts))
    result = {}
    for key, domain in domains(plan, stat):
        cohort = cohorts[domain.reference]
        missing = {
            i
            for setting in domain.settings
            for i, _ in probes[setting]["excluded"]
            if cohort is None or i in cohort
        }
        counts = list(initial[domain.reference])
        for i in missing:
            counts[(i - 1) % groups] -= 1
        result[key] = counts
    return result


class ChannelSummary:
    def __init__(self, plan, stat):
        self.plan = plan
        self.stat = stat
        self.count = 0
        self.probes = _probes(plan)
        self.domains = dict(domains(plan, stat))
        self.primary = set(stat["indices"]) if stat["indices"] else None
        self.blocks = {key: _engine(plan).Block(plan, stat, key) for key in self.domains}

    def accept(self, row):
        self.count += 1
        for key, probe in self.probes.items():
            evidence = row.evidence[key]
            reason = REASONS[int(evidence[0])]
            route = ROUTES[int(evidence[1])]
            fallback = REASONS[int(evidence[2])] if np.isfinite(evidence[2]) else "absent"
            recovery = (
                RECOVERY[int(evidence[-2])] if np.isfinite(evidence[-2]) else "absent"
            )
            name = "/".join((reason, route, fallback, recovery))
            routes = probe["routes"]
            routes[name] = routes.get(name, 0) + 1
            if reason != "ok":
                probe["excluded"].append([row.index, reason])
        reference = self.primary is not None and row.index not in self.primary
        for key, domain in self.domains.items():
            if domain.reference != reference or any(
                row.evidence[pos][0] for pos in domain.settings
            ):
                continue
            self.blocks[key].accept(
                row.index, tuple(row.amplitudes[pos] for pos in domain.settings)
            )

    def snapshot(self):
        data = [block.record() for block in self.blocks.values()]
        probes = list(self.probes.values())
        return dict(probes=probes, data=data, checksum=identity([probes, data]))

    def restore(self, data, count, failures):
        self.count = count
        self.probes = _inspect(self.plan, data["probes"], count, failures)
        counts = support(self.plan, self.stat, count, self.probes)
        for (key, block), record in zip(self.blocks.items(), data["data"], strict=True):
            block.restore(record, counts[key])
        if encode(data) != encode(self.snapshot()):
            raise ValueError("Inconsistent scattering checkpoint")

    def estimates(self):
        counts = support(self.plan, self.stat, self.count, self.probes)
        values = _engine(self.plan).results(self.plan, self.stat, counts, self.blocks)
        details = dict(probes=list(self.probes.values()), support=list(counts.values()))
        return values, details


class Curves:
    def __init__(self):
        self.values = {}

    def add(
        self,
        name,
        coordinate,
        axis,
        n,
        value,
        *,
        units="1",
        se=None,
        reason=None,
        error=None,
    ):
        y = finite(value)
        e = finite(se)
        status = reason or (
            "ok" if y is not None else "no_usable_draws" if not n else "unavailable"
        )
        se_status = "ok" if e is not None else error or "not_requested"
        point = series(
            [coordinate],
            [y],
            [e],
            n,
            axis=axis,
            units=units,
            status=[status],
            se_status=[se_status],
        )
        if name not in self.values:
            self.values[name] = point
        else:
            curve = self.values[name]
            for key in ("x", "estimate", "se", "retained", "status", "se_status"):
                curve[key].extend(point[key])


def validate(plan, m, values):
    d = m["diagnostics"]
    if set(d) != {"probes", "support"}:
        raise ValueError("Invalid probe diagnostics")
    probes = _inspect(plan, d["probes"], m["count"], m["failures"])
    stat = m["statistic"]
    counts = support(plan, stat, m["count"], probes)
    if encode(d["support"]) != encode(list(counts.values())):
        raise ValueError("Incorrect channel support")
    expected = _engine(plan).results(plan, stat, counts, None)
    if values.keys() != expected.keys():
        raise ValueError("Incorrect channel fields")
    for name, curve in values.items():
        if any(curve[k] != expected[name][k] for k in ("retained", "axis", "units", "x")):
            raise ValueError("Inconsistent scattering grid")
        field = expected[name]
        for i, n in enumerate(curve["retained"]):
            unavailable = ("insufficient_draws", "no_usable_draws", "no_support")
            unsupported = (*unavailable, "not_requested", "insufficient_deletions")
            if (
                (
                    (not n or field["status"][i] in unavailable)
                    and curve["estimate"][i] is not None
                    and name not in ("density", "spacing")
                )
                or curve["se"][i] is not None
                and (
                    n < 2
                    or field["se_status"][i] in unsupported
                    or field["status"][i] in unavailable
                )
            ):
                raise ValueError("Inconsistent scattering support")


def check_model(plan, m, model):
    key = model["quantity"]
    stat = m["statistic"]
    if type(model.get("law")) is not str or type(key) is not str:
        raise ValueError("Specify a scattering quantity and reference law")
    selector = re.fullmatch(
        r"(optical|self_consistent)(?:_(GOE|GUE|bulk_[124]))?", model["law"]
    )
    if selector is None:
        raise ValueError("Specify the optical law and any required scattering branch")
    law, branch = selector.groups()
    transmission = stat["kind"] == "transmission"
    if transmission:
        pattern = (
            r"(m[0-9]+|delta)_cov_[0-9]+_(real|imag)"
            if branch
            else r"(?:m[0-9]+|delta)_(?:T_[0-9]+|sum_T|width|escape)|m[0-9]+_(?:phase_[0-9]+|mean_[0-9]+_(?:real|imag))|spacing"
        )
    elif branch:
        pattern = (
            r"(F|difference)_[0-9]+"
            if stat["kind"] == "enhancement"
            else r"(m[0-9]+_normal|difference)_[0-9]+_(real|imag)"
        )
    else:
        if plan.loss:
            raise ValueError("The real-center optical law requires zero absorption")
        pattern = r"(T_[0-9]+|mean_T|sum_T|width|mean_[0-9]+_(real|imag))"
    if (
        not re.fullmatch(pattern, key)
        or branch
        and branch.startswith("bulk")
        and (stat["kind"] != "enhancement" or plan.loss)
        or branch in ("GOE", "bulk_1")
        and not plan.contacts.real
    ):
        raise ValueError("Incompatible model, physical channels or scattering quantity")
    return law, branch


def prediction(parent, plan, law, key):
    if type(key) is not str or key not in parent.values or type(law) is not str:
        raise ValueError("Select a measured scattering quantity")
    stat = parent.metadata["statistic"]
    optical, branch = check_model(plan, parent.metadata, dict(law=law, quantity=key))
    values, source, missing = _engine(plan).theory(plan, stat, key, optical, branch)
    return dict(
        parent_id=parent.id,
        law=law,
        quantity=key,
        units=parent.values[key]["units"],
        source=source,
        value=list(map(finite, values)),
        status=[
            "ok" if np.isfinite(x) else reason
            for x, reason in zip(values, missing, strict=True)
        ],
    )


def export_counts(parent, plan):
    m = parent.metadata
    stat = m["statistic"]
    primary = len(stat["indices"]) if stat["indices"] is not None else m["count"]
    attempted = {k: 0 if k in ("density", "spacing") else primary for k in parent.values}
    if stat["contrast"] is None:
        return attempted, {}
    matched = stat["reference"] is None
    other = primary if matched else len(stat["reference"])
    domains_and_sizes = zip(domains(plan, stat), m["diagnostics"]["support"], strict=True)
    retained = [
        sum(sizes)
        for ((role, _pos, *_), _), sizes in domains_and_sizes
        if role == ("paired" if matched else "right")
    ]
    return attempted, {
        k: (other, retained)
        for k in parent.values
        if k.startswith(("delta_", "difference_"))
    }
