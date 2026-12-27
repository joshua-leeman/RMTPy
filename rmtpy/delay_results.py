import re

import numpy as np

from . import delay_limits
from .records import DelayResult, validate_result


def _result(run, kind, method, energies, values, details):
    plan = run.plan
    coordinate = details["coordinate"]
    available = int(run.valid.sum())
    retained = available
    if kind == "delays":
        retained = int((values["draw_retained"] > 0).any(axis=(1, 2)).sum())
    details.update(
        measurement_id=plan.measurement_id,
        channels_count=plan.contacts.channels,
        multipliers=list(plan.multipliers),
        labels=list(plan.contacts.labels),
        draw_keys=list(map(list, run.membership)),
        excluded_count=available - retained,
        basis=plan.generation.basis,
        precision=plan.generation.precision,
    )
    result = DelayResult(
        kind=kind,
        method=method,
        parent_id=run.id,
        membership=run.membership,
        generation=plan.generation,
        retained=retained,
        coordinate=coordinate,
        time_unit="E",
        unit="1/E" if coordinate == "raw" else "1/state",
        times=np.asarray(energies, dtype=float),
        values=values,
        details=details,
    )
    validate_result(result)
    check_parent(run, result)
    return result


def _failures(run):
    from .families.delays import REASONS

    return [
        [i, int(m), int(e), REASONS[int(row.evidence[m, e, 0])]]
        for i, row in enumerate(run.rows)
        for m, e in np.argwhere(row.evidence[..., 0] != 0)
    ]


def estimate(run, *, statistic, uncertainty):
    from .families import delay_statistics

    options = dict(statistic)
    if options.pop("kind", None) != "delays" or uncertainty != "delete_draw":
        raise ValueError("Require a delay observable with whole-Hamiltonian errors")
    values, details = delay_statistics.analyze(run, **options)
    details["failed_points"] = _failures(run)
    return _result(
        run, "delays", details["observable"], run.plan.energies, values, details
    )


def _failed_point(run, strength, slot):
    plan = run.plan
    if (
        plan.fixed_matrix is None
        or plan.contacts.channels != 1
        or type(strength) is not int
        or not 0 <= strength < len(plan.multipliers)
        or type(slot) is not int
        or not 0 <= slot < len(plan.energies)
        or not run.rows[0].valid
    ):
        raise ValueError("Specify one failed slot of a fixed one-channel system")
    from .families.delays import REASONS

    reason = REASONS[int(run.rows[0].evidence[strength, slot, 0])]
    if reason != "singular":
        raise ValueError("A visible limit requires a singular pointwise evaluation")
    return plan.energies[slot]


def _limit_fields(values):
    return dict(
        axes={name: ["step", "side"][: a.ndim] for name, a in values.items()},
        units={
            k: "E"
            if k in ("offsets", "probes", "steps")
            else "1"
            if k in ("reason", "verified", "conditioning", "residual")
            else "1/E"
            for k in values
        },
    )


def _limit(run, *, strength, slot, steps):
    """Build a separate two-sided comparison for a singular direct delay slot.

    Use a fixed one-channel row run, zero-based opening and energy positions and
    at least three decreasing positive steps in E for distinct probes on both
    sides. The certificate requires a diagonal Hamiltonian with one visible level
    and a dark level at the requested energy. Unsupported or unverified limits
    raise ValueError. Arithmetic can raise FloatingPointError.

    Return a delay_limit result for separate attachment. Preserve the failed
    direct point, reason and attempted support. The limit contributes no
    observation to the direct series.
    """
    plan = run.plan
    energy = _failed_point(run, strength, slot)
    B = plan.contacts.matrix.astype(complex) * plan.multipliers[strength]
    values = delay_limits.dark_limit(plan.fixed_matrix, B, energy=energy, steps=steps)
    reason = delay_limits.REASONS[int(values["reason"])]
    if not values["verified"]:
        raise ValueError(f"Unverified two-sided delay limit ({reason})")
    details = dict(
        strength=strength,
        slot=slot,
        coordinate="raw",
        observable="one-channel proper delay",
        route=plan.route,
        direct_status="singular",
        verification=reason,
        derivation=delay_limits.DERIVATION,
        **_limit_fields(values),
    )
    return _result(run, "delay_limit", "visible_limit", [energy], values, details)


def predict(run, *, model, reference):
    if reference is not None:
        raise ValueError("Delay predictions require an explicit model and physical grid")
    options = dict(model)
    law = options.pop("law", None)
    if law == "visible_limit":
        return _limit(run, **options)
    if law != "equation16":
        raise ValueError("Choose equation16 or visible_limit")
    from .theory import delays

    values, details = delays.predict(run, **options)
    return _result(run, "delay_prediction", law, values["energies"], values, details)


def _validate_limit(result):
    v = result.values
    info = result.details
    shapes = dict(
        verified=(), limit=(), candidate=(), reason=(), steps=(len(v["steps"]),)
    )
    sides = (len(v["steps"]), 2)
    for key in (
        "probes",
        "offsets",
        "sides",
        "analytic",
        "conditioning",
        "residual",
        "errors",
    ):
        shapes[key] = sides
    if (
        result.method != "visible_limit"
        or result.coordinate != "raw"
        or len(result.times) != 1
        or any(info.get(k) != value for k, value in _limit_fields(v).items())
        or info.get("derivation") != delay_limits.DERIVATION
        or info.get("verification") != "verified"
        or info.get("direct_status") != "singular"
        or set(v) != set(shapes)
        or any(
            v[k].shape != shape
            or v[k].dtype != {"verified": bool, "reason": np.int64}.get(k, np.float64)
            or not np.isfinite(v[k]).all()
            for k, shape in shapes.items()
        )
        or not v["verified"]
        or v["reason"] != 0
        or v["candidate"] != v["limit"]
        or v["limit"] <= 0
        or not np.array_equal(
            v["probes"], result.times[0] + v["steps"][:, None] * [-1, 1]
        )
        or not np.array_equal(v["offsets"], v["probes"] - result.times[0])
        or not np.array_equal(v["errors"], abs(v["sides"] - v["candidate"]))
        or np.any(v["conditioning"] <= 0)
        or np.any(v["residual"] < 0)
        or np.any(v["residual"] > 32 * result.generation.dimension * np.finfo(float).eps)
        or not np.allclose(
            v["analytic"], v["sides"], rtol=128 * np.finfo(float).eps, atol=0
        )
        or delay_limits.verdict(v["offsets"], v["sides"], candidate=v["limit"].item())
        != "verified"
    ):
        raise ValueError("Invalid two-sided limit evidence")


def validate(result):
    if (
        result.coordinate not in ("raw", "ensemble", "fit")
        or result.unit != ("1/E" if result.coordinate == "raw" else "1/state")
        or result.time_unit != "E"
        or result.times.dtype != np.float64
        or result.times.ndim != 1
        or not result.times.size
        or not np.isfinite(result.times).all()
        or result.reference_ids
        or not 0 <= result.retained <= result.attempted
        or not 0 <= result.excluded <= result.attempted - result.retained
        or result.details["coordinate"] != result.coordinate
        or result.details["draw_keys"] != list(map(list, result.membership))
        or result.details["precision"] != result.generation.precision
        or set(result.details["axes"]) != set(result.values)
        or "times" in result.values
        or any(
            not re.fullmatch("[a-zA-Z][a-zA-Z0-9_]*", name)
            or a.dtype.kind not in "biufc"
            or len(result.details["axes"][name]) != a.ndim
            for name, a in result.values.items()
        )
    ):
        raise ValueError("Invalid delay units, coordinates, membership or fields")
    if result.kind == "delays":
        from .families import delay_statistics

        return delay_statistics.validate(result)
    if result.kind == "delay_prediction":
        from .theory import delays

        return delays.validate(result)
    if result.kind == "delay_limit":
        return _validate_limit(result)
    raise ValueError("Unknown delay analysis")


def check_parent(run, result):
    plan = run.plan
    info = result.details
    if (
        result.retained + result.excluded != int(run.valid.sum())
        or result.kind != "delays"
        and result.excluded != 0
        or info["measurement_id"] != plan.measurement_id
        or info["labels"] != list(plan.contacts.labels)
        or info["channels_count"] != plan.contacts.channels
        or info["basis"] != plan.generation.basis
        or info["multipliers"] != list(plan.multipliers)
    ):
        raise ValueError("Incompatible delay measurement")
    if result.kind == "delays":
        valid = np.stack([row.evidence[..., 0] == 0 for row in run.rows])
        if info.get("failed_points") != _failures(run):
            raise ValueError("Unmatched direct failure evidence")
        if not np.array_equal(result.times, plan.energies) or not np.array_equal(
            result.values["valid"], valid
        ):
            raise ValueError("Delay grid or direct support changed")
        values = result.values
        if result.method == "contrast":
            for row, mask, pair in zip(run.rows, valid, values["diagonals"], strict=True):
                if not np.array_equal(
                    row.packed[..., info["channels"]][mask], pair[mask]
                ):
                    raise ValueError("Unmatched physical channel pair")
        elif "incident" in values and valid.any():
            amplitudes = (
                values["basis"][valid].conj().swapaxes(-1, -2) @ values["incident"]
            )
            if not np.allclose(
                amplitudes,
                values["projections"][valid],
                rtol=0,
                atol=64 * plan.contacts.channels * np.finfo(float).eps,
            ):
                raise ValueError("Incident projections do not match the preparation")
    if result.kind == "delay_limit":
        energy = _failed_point(run, info["strength"], info["slot"])
        B = plan.contacts.matrix.astype(complex) * plan.multipliers[info["strength"]]
        values = result.values
        expected = delay_limits.visible_values(
            plan.fixed_matrix, B, center=energy, probes=values["probes"]
        )
        if (
            result.times[0] != energy
            or info["route"] != plan.route
            or expected is None
            or expected[0] != values["candidate"]
            or not np.array_equal(expected[1], values["analytic"])
        ):
            raise ValueError("Limit belongs to a different failed slot")
