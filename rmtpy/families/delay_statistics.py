from math import isqrt

import numpy as np

from ..delay_coordinates import heisenberg_time, map_times, transmissions
from ..inference import delays as inference
from .delays import unpack
from .resonances import coordinates


def _pair(pair, n):
    if (
        not isinstance(pair, (tuple, list))
        or len(pair) != 2
        or any(type(i) is not int or not 0 <= i < n for i in pair)
        or pair[0] == pair[1]
    ):
        raise ValueError("Specify two distinct ordered positions")
    return list(pair)


def channel_contrast(packed, a, b):
    data = coordinates(packed)
    if not data.ndim or (n := isqrt(data.shape[-1])) ** 2 != data.shape[-1]:
        raise ValueError("Expected C squared packed reals")
    _pair((a, b), n)
    return data[..., a].astype(float) - data[..., b]


def _incident(v, n):
    state = coordinates(v, hamiltonian=True).astype(complex)
    if (
        state.shape != (n,)
        or not np.isfinite(state).all()
        or abs(np.linalg.norm(state) - 1) > 64 * n * np.finfo(float).eps
    ):
        raise ValueError("Require a normalized physical incident vector")
    return state


def _positive_ratio(q, d):
    valid = (q >= 0) & np.isfinite(q) & (d > 0) & np.isfinite(d)
    with np.errstate(over="ignore", under="ignore"):
        result = np.divide(
            q,
            d,
            where=valid,
            out=np.full(np.broadcast_shapes(np.shape(q), np.shape(d)), np.nan),
        )
    return np.where(np.isfinite(result) & ((q == 0) | (result != 0)), result, np.nan)


def _groups(matrix, q, error):
    diagonal = matrix.diagonal().real
    isolated = (matrix == np.diag(diagonal)).all(axis=1)
    groups = np.arange(len(q))
    resolution = np.zeros(len(q), dtype=np.int64)
    if isolated.all():
        error = 0.0
    for k in np.flatnonzero(np.diff(q) <= error):
        groups[k + 1] = groups[k]
    for start in np.unique(groups):
        members = groups == start
        if members.sum() > 1:
            exact = (
                np.all(q[members] == q[start])
                and np.count_nonzero(isolated & (diagonal == q[start])) == members.sum()
            )
            resolution[members] = 1 if exact else 2
    return groups, resolution, error


def _adjust(data, T):
    q = data["proper"]
    effective = np.full(q.shape, np.nan)
    ambiguity = np.zeros(len(q), dtype=np.int64)
    if not np.isfinite(T).all():
        ambiguity.fill(1)
    elif np.all(T[0] == T):
        effective.fill(T[0])
    else:
        effective = data["weights"] @ T
        groups = data["group"]
        u = data["basis"]
        for start in np.unique(groups):
            members = groups == start
            if members.sum() == 1:
                continue
            subspace = u[:, members]
            active = np.any(subspace != 0, axis=1)
            centered = T - T[active][0]
            restricted = subspace.conj().T @ (centered[:, None] * subspace)
            if np.all(T[active] == T[active][0]):
                effective[members] = T[active][0]
            elif data["resolution"][start] == 2:
                ambiguity[members] = 2
            elif not np.array_equal(restricted, np.eye(members.sum()) * restricted[0, 0]):
                ambiguity[members] = 3
    diagnostic = _positive_ratio(q, effective)
    ambiguity[(ambiguity == 0) & (effective <= 0)] = 4
    ambiguity[(ambiguity == 0) & ~np.isfinite(diagnostic)] = 5
    unique = ambiguity == 0
    data.update(
        effective=effective,
        diagnostic=diagnostic,
        unique=unique,
        adjustment_status=ambiguity,
        adjusted=np.where(unique, diagnostic, np.nan),
    )


def modes(Q, *, transmission=None, incident=None, basis=None):
    return _modes(Q, transmission=transmission, incident=incident, basis=basis)


def _modes(Q, *, transmission=None, incident=None, basis=None, vectors=False):
    matrix = coordinates(Q, hamiltonian=True).astype(complex)
    if (
        matrix.ndim != 2
        or not (n := len(matrix))
        or not np.isfinite(matrix).all()
        or not np.array_equal(matrix, matrix.conj().T)
    ):
        raise ValueError("Expected finite Hermitian Q")
    T = None if transmission is None else coordinates(transmission).astype(float)
    if T is not None and (T.shape != (n,) or np.any((T < 0) | (T > 1))):
        raise ValueError("Require one probability or NaN in each physical channel")
    vectors = vectors or (
        incident is not None
        or basis is not None
        or (T is not None and np.isfinite(T).all() and not np.all(T[0] == T))
    )
    tolerance = 64 * n * np.finfo(float).eps
    if vectors and basis is None:
        q, u = np.linalg.eigh(matrix)
    else:
        q = np.linalg.eigvalsh(matrix)
        u = (
            None
            if basis is None
            else coordinates(basis, hamiltonian=True).astype(complex)
        )
    if not np.isfinite(q).all():
        raise FloatingPointError("Unrepresentable delay spectrum")
    scale = max(abs(q))
    data = dict(eigenvalues=q, negative=q < 0, proper=np.where(q >= 0, q, np.nan))
    uncertainty = 8 * n * np.finfo(float).eps * scale
    if u is not None:
        if u.shape != matrix.shape or not np.isfinite(u).all():
            raise ValueError("Specify a complete finite orthonormal eigenbasis")
        if (
            basis is not None
            and np.array_equal(matrix, np.diag(matrix.diagonal()))
            and np.any((u != 0) & (matrix.diagonal()[:, None] != q))
        ):
            raise ValueError("The chosen basis mixes distinct diagonal delays")
        orthogonality = np.max(abs(u.conj().T @ u - np.eye(n)))
        residual = np.max(abs(matrix @ u - u * q))
        reconstruction = np.max(abs((u * q) @ u.conj().T - matrix))
        if not (
            orthogonality <= tolerance
            and max(residual, reconstruction) <= tolerance * scale
        ):
            raise ValueError("Invalid eigenbasis or failed reconstruction")
        uncertainty = max(uncertainty, 2 * n * residual)
        data.update(
            basis=u,
            weights=abs(u.T) ** 2,
            orthogonality=orthogonality,
            residual=residual,
            reconstruction=reconstruction,
        )
    groups, resolution, error = _groups(matrix, q, uncertainty)
    data.update(group=groups, resolution=resolution, resolution_bound=error)
    if incident is not None:
        state = _incident(incident, n)
        amplitudes = u.conj().T @ state
        probabilities = np.bincount(groups, weights=abs(amplitudes) ** 2, minlength=n)
        mean = np.vdot(state, matrix @ state)
        if not (
            abs(probabilities.sum() - 1) <= tolerance
            and abs(mean - abs(amplitudes) ** 2 @ q) <= tolerance * scale
        ):
            raise FloatingPointError("Inconsistent spectral weights or incident mean")
        data.update(
            projections=amplitudes, probabilities=probabilities, incident_mean=mean.real
        )
    if T is not None:
        _adjust(data, T)
    return data


def _spectra(rows, valid, incident, adjustment):
    n = isqrt(rows[0].packed.shape[-1])
    shape = (*valid.shape, n)
    data = dict(
        eigenvalues=np.full(shape, np.nan),
        negative=np.zeros(shape, bool),
        proper=np.full(shape, np.nan),
        group=np.full(shape, -1),
        resolution=np.full(shape, -1),
        resolution_bound=np.full(valid.shape, np.nan),
    )
    if incident is not None:
        data.update(
            incident=incident,
            probabilities=np.full(shape, np.nan),
            incident_mean=np.full(valid.shape, np.nan),
            projections=np.full(shape, np.nan, complex),
        )
    if adjustment is not None:
        data.update(
            effective=np.full(shape, np.nan),
            adjusted=np.full(shape, np.nan),
            diagnostic=np.full(shape, np.nan),
            unique=np.zeros(shape, bool),
            adjustment_status=np.full(shape, -1),
        )
    for idx in zip(*np.nonzero(valid), strict=True):
        t = None if adjustment is None else adjustment[idx[1:]]
        entry = modes(
            unpack(rows[idx[0]].packed[idx[1:]]), incident=incident, transmission=t
        )
        if "basis" in entry and "basis" not in data:
            data.update(
                basis=np.full((*shape, n), np.nan, complex),
                weights=np.full((*shape, n), np.nan),
                orthogonality=np.full(valid.shape, np.nan),
                residual=np.full(valid.shape, np.nan),
                reconstruction=np.full(valid.shape, np.nan),
            )
        for name, values in entry.items():
            data[name][idx] = values
    return data


def _edges(edges):
    x = coordinates(edges).astype(float)
    if (
        x.ndim != 1
        or len(x) < 2
        or not np.isfinite(x).all()
        or x[0] <= 0
        or not np.all(np.diff(x) > 0)
    ):
        raise ValueError("Supply strictly increasing positive finite bin edges")
    return x


def _reference(plan, observable, spacing, T, n):
    grid = np.asarray(plan.energies)
    if spacing is not None and np.ndim(spacing) == 2:
        if np.shape(spacing) != (n, len(grid)):
            raise ValueError(
                "Require a measured spacing for every ordered draw and energy"
            )
        clocks = np.stack([heisenberg_time(plan, grid, d) for d in spacing])
        source = "measured"
    else:
        clocks = np.broadcast_to(heisenberg_time(plan, grid, spacing), (n, len(grid)))
        source = (
            "supplied"
            if spacing is not None
            else ("unavailable" if plan.generation.law == "fixed" else "ensemble")
        )
    h = np.broadcast_to(clocks[:, None, :], (n, len(plan.multipliers), len(grid)))
    reference = (
        _positive_ratio(h, T.sum(axis=-1))
        if observable == "adjusted"
        else h / plan.contacts.channels
    )
    return h, reference, source


def _incident_weights(data):
    probabilities = data["probabilities"]
    n = probabilities.shape[-1]
    unresolved = data["negative"] | (data["resolution"] == 2)
    lost = np.where(unresolved, probabilities, 0.0).sum(axis=-1)
    complete = lost <= 64 * n * np.finfo(float).eps
    outcomes = (data["group"] == np.arange(n)) & ~unresolved
    return np.where(complete[..., None] & outcomes, probabilities, np.nan)


def samples(run, data, details, *, incident, transmission, model, spacing):
    plan = run.plan
    observable = details["observable"]
    adjusted = observable == "adjusted"
    prepared = observable in ("incident", "incident_mean")
    if prepared != (incident is not None):
        raise ValueError("Supply an incident vector only for a specified preparation")
    if prepared:
        incident = _incident(incident, plan.contacts.channels)
    if adjusted != (transmission is not None) or (not adjusted and model is not None):
        raise ValueError(
            "Specify transmission and adjustment model only for adjusted times"
        )
    T = adjustment = None
    if adjusted:
        model = "diagonal" if model is None else model
        if model not in ("diagonal", "mean"):
            raise ValueError("Specify a diagonal or mean-transmission adjustment")
        T = transmissions(plan, plan.energies, transmission)
        details.update(
            model=model,
            source=transmission if isinstance(transmission, str) else "supplied",
            transmission_precision=str(T.dtype),
            transmission_uncertainty="fixed",
            adjustment_reasons=[
                "ok",
                "unavailable T",
                "unresolved subspace",
                "nonscalar restriction",
                "nonpositive denominator",
                "negative or unrepresentable time",
            ],
        )
        data["T"] = T
        adjustment = (
            T
            if model == "diagonal"
            else np.broadcast_to(T.mean(axis=-1, keepdims=True), T.shape)
        )
    data.update(_spectra(run.rows, data["valid"], incident, adjustment))
    physical = data["adjusted" if adjusted else "proper"]
    weights = np.ones_like(physical)
    if observable == "incident":
        weights = _incident_weights(data)
    elif observable == "incident_mean":
        physical = data["incident_mean"][..., None]
        weights = np.ones_like(physical)
    eligible = (
        np.isfinite(physical) & (physical >= 0) & np.isfinite(weights) & (weights > 0)
    )
    n = len(run.rows)
    h, reference, source = _reference(plan, observable, spacing, T, n)
    data.update(draw_heisenberg=h, physical_reference=reference)
    if spacing is not None:
        data["spacing"] = np.broadcast_to(spacing, (n, len(plan.energies))).astype(float)
    with np.errstate(over="ignore"):
        data["heisenberg"] = h[0] if source != "measured" else (h / n).sum(axis=0)
    details.update(
        spacing=source,
        resolution_codes=["isolated", "exact repeated", "unresolved cluster"],
    )
    cdf, mapping, samples, refs = map_times(
        run,
        np.where(eligible, physical, np.nan),
        reference,
        coordinate=details["coordinate"],
        degree=details["degree"],
    )
    if observable == "incident" and details["coordinate"] != "raw":
        remaining = np.where(np.isfinite(samples), weights, 0.0).sum(axis=-1)
        samples[remaining <= 64 * plan.contacts.channels * np.finfo(float).eps] = np.nan
    details.update(mapping)
    data.update(cdf, samples=samples, sample_weight=weights, draw_reference=refs)
    data["mapping_failed"] = eligible & ~np.isfinite(samples)
    return samples, weights, refs, source


def _distribution(run, data, details, *, incident, transmission, model, spacing):
    mapped, weights, refs, source = samples(
        run,
        data,
        details,
        incident=incident,
        transmission=transmission,
        model=model,
        spacing=spacing,
    )
    data.update(
        inference.distribution(
            mapped,
            weights,
            data["edges"],
            refs,
            paired=details["paired"],
            conditional=details["conditional"],
            fixed=source != "measured" and details["coordinate"] != "fit",
        )
    )
    data["rejected"] = len(run.rows) * mapped.shape[-1] - data["draw_retained"].sum(
        axis=0
    )
    data["retained"] = np.count_nonzero(data["draw_weight"] > 0, axis=0)


def analyze(
    run,
    *,
    observable="proper",
    edges=None,
    coordinate="raw",
    degree=None,
    incident=None,
    transmission=None,
    model=None,
    channels=None,
    paired=None,
    conditional=False,
    spacing=None,
):
    plan = run.plan
    if (
        plan.experiment != "delays"
        or observable
        not in ("proper", "adjusted", "incident", "incident_mean", "contrast")
        or type(conditional) is not bool
    ):
        raise ValueError("Specify a supported delay analysis on a delay parent")
    if paired is not None:
        paired = _pair(paired, len(plan.multipliers))
    valid = np.stack([row.evidence[..., 0] == 0 for row in run.rows])
    data = dict(valid=valid)
    details = dict(
        observable=observable,
        coordinate=coordinate,
        degree=degree,
        paired=paired,
        conditional=conditional,
        labels=list(plan.contacts.labels),
        multipliers=list(plan.multipliers),
        source=None,
        model=None,
        uncertainty="delete one contributing Hamiltonian",
        spread="sample SD across draw means",
        precision=plan.generation.precision,
    )
    if observable == "contrast":
        if (
            coordinate != "raw"
            or conditional
            or any(
                item is not None
                for item in (transmission, model, spacing, incident, degree, edges)
            )
        ):
            raise ValueError("The channel contrast uses only physical diagonal delays")
        a, b = _pair(channels, plan.contacts.channels)
        details.update(
            channels=[a, b],
            contrast_labels=[plan.contacts.labels[a], plan.contacts.labels[b]],
        )
        diagonals = np.stack([row.packed[..., [a, b]] for row in run.rows])
        data["diagonals"] = np.where(valid[..., None], diagonals, np.nan)
        data["contrast"] = np.where(
            valid,
            np.stack([channel_contrast(row.packed, a, b) for row in run.rows]),
            np.nan,
        )
        data.update(inference.contrast(*np.moveaxis(data["diagonals"], -1, 0), paired))
        data.update(draw_retained=valid.astype(np.int64), retained=valid.sum(axis=0))
    else:
        if channels is not None:
            raise ValueError("Only a channel contrast takes two physical indices")
        data["edges"] = _edges(edges)
        details.update(
            normalization="conditional on retained weight including tails",
            edge_rule="left closed, final right closed",
            log_coordinate="natural",
        )
        _distribution(
            run,
            data,
            details,
            incident=incident,
            transmission=transmission,
            model=model,
            spacing=spacing,
        )
    details["axes"] = _schema(details, basis="basis" in data)
    details["units"] = {key: _unit(key, coordinate) for key in data}
    return data, details


def _unit(name, coordinate):
    key = name.removesuffix("_se").removesuffix("_spread")
    if key in (
        "mean",
        "draw_mean",
        "samples",
        "reference",
        "draw_reference",
        "difference",
        "paired",
        "edges",
    ):
        return "1/E" if coordinate == "raw" else "1/state"
    if key in (
        "proper",
        "eigenvalues",
        "contrast",
        "diagonals",
        "adjusted",
        "diagnostic",
        "resolution_bound",
        "incident_mean",
        "heisenberg",
        "draw_heisenberg",
        "physical_reference",
        "residual",
        "reconstruction",
        "cdf_weight",
    ):
        return "1/E"
    if key in ("spacing", "cdf_grid"):
        return "E"
    if key == "density":
        return "E" if coordinate == "raw" else "state"
    return "1"


def _schema(details, *, basis):
    fields = {}

    def add(names, dimensions):
        for name in names.split():
            fields[name] = dimensions.split()

    grid = "multiplier energy"
    draws = "draw " + grid
    spectral = draws + " mode"
    add("valid draw_retained draw_mean", draws)
    add("retained mean mean_se mean_spread", grid)
    if details["paired"] is not None:
        add("paired paired_se paired_spread paired_retained", "energy")
    observable = details["observable"]
    if observable == "contrast":
        add("contrast", draws)
        add("diagonals", draws + " pair")
        return fields
    add("proper eigenvalues negative group resolution", spectral)
    add(
        "resolution_bound draw_heisenberg physical_reference draw_reference draw_weight",
        draws,
    )
    add(
        "heisenberg reference reference_se reference_spread difference difference_se difference_spread common_retained rejected",
        grid,
    )
    add("edges", "edge")
    add("mass mass_se mass_spread counts", grid + " bin_with_tails")
    add("density density_se log_density log_density_se", grid + " bin")
    add("samples sample_weight mapping_failed bin_index", draws + " outcome")
    if observable == "adjusted":
        add("T", grid + " channel")
        add("effective adjusted diagnostic unique adjustment_status", spectral)
    elif observable in ("incident", "incident_mean"):
        add("incident", "channel")
        add("probabilities projections", spectral)
        add("incident_mean", draws)
    if basis:
        add("basis", draws + " channel mode")
        add("weights", spectral + " channel")
        add("orthogonality residual reconstruction", draws)
    if details["spacing"] in ("measured", "supplied"):
        add("spacing", "draw energy")
    if details["coordinate"] != "raw":
        add("coefficients", "draw polynomial")
        add("cdf_grid cdf_weight", "knot")
        add("cdf_basis", "polynomial knot")
    return fields


def _check_support(values, details):
    def unavailable(name, mask):
        if name in values and np.isfinite(values[name][mask]).any():
            raise ValueError(f"Unsupported delay value in {name}")

    def statistics(name, count):
        unavailable(name, count == 0)
        for suffix in ("_se", "_spread"):
            unavailable(name + suffix, count < 2)

    valid = values["valid"]
    draws = values["draw_retained"] > 0
    count = draws.sum(axis=0)
    if not np.array_equal(count, values["retained"]):
        raise ValueError("Changed contributing draw count")
    unavailable("draw_mean", ~draws)
    for field in ("mean", "mass", "density", "log_density"):
        statistics(field, count)
    if details["paired"] is not None:
        i, j = details["paired"]
        common = (draws[:, i] & draws[:, j]).sum(axis=0)
        if not np.array_equal(common, values["paired_retained"]):
            raise ValueError("Changed paired support")
        statistics("paired", common)
    for field in (
        "diagonals",
        "incident_mean",
        "probabilities",
        "projections",
        "basis",
        "weights",
        "adjusted",
        "effective",
        "diagnostic",
    ):
        unavailable(field, ~valid)
    if "draw_reference" in values:
        support = np.isfinite(values["draw_reference"])
        common = (draws & support).sum(axis=0)
        if not np.array_equal(common, values["common_retained"]):
            raise ValueError("Changed reference support")
        statistics("difference", common)
        for field in ("reference", "reference_se", "reference_spread"):
            unavailable(field, ~support.any(axis=0))
    if "incident" in values and valid.any() and "basis" not in values:
        raise ValueError("Missing incident basis")


def validate(result):
    details = result.details
    values = result.values
    observable = details["observable"]
    degree = details["degree"]
    labels = details["labels"]
    n, m, e, c = (
        result.attempted,
        len(details["multipliers"]),
        len(result.times),
        len(labels),
    )
    if (
        observable != result.method
        or observable
        not in ("proper", "contrast", "adjusted", "incident", "incident_mean")
        or observable == "contrast"
        and result.coordinate != "raw"
        or result.coordinate != details["coordinate"]
        or result.coordinate not in ("raw", "fit", "ensemble")
        or (result.coordinate == "fit") != (degree is not None)
        or degree is not None
        and (type(degree) is not int or degree <= 0)
        or len(set(labels)) != c
        or details["precision"] != result.generation.precision
        or result.unit != ("1/E" if result.coordinate == "raw" else "1/state")
        or result.time_unit != "E"
        or type(details["conditional"]) is not bool
    ):
        raise ValueError("Changed delay selection, unit or physical basis")
    if details["paired"] is not None:
        _pair(details["paired"], m)
    axes = _schema(details, basis="basis" in values)
    if (
        axes != details["axes"]
        or values.keys() != axes.keys()
        or details["units"] != {key: _unit(key, result.coordinate) for key in values}
    ):
        raise ValueError("Unexpected delay payload")
    lengths = dict(
        draw=n,
        multiplier=m,
        energy=e,
        channel=c,
        mode=c,
        pair=2,
        outcome=1 if observable == "incident_mean" else c,
    )
    if "edges" in values:
        k = len(_edges(values["edges"]))
        lengths.update(edge=k, bin_with_tails=k + 1, bin=k - 1)
    if result.coordinate != "raw":
        lengths.update(polynomial=(degree or 0) + 1, knot=len(values["cdf_grid"]))
        if len(details["map_status"]) != n or not np.all(np.diff(values["cdf_grid"]) > 0):
            raise ValueError("Invalid CDF or fit coverage")
    for name, array in values.items():
        dtype = np.float64
        if name in (
            "group",
            "resolution",
            "adjustment_status",
            "retained",
            "paired_retained",
            "common_retained",
            "draw_retained",
            "rejected",
            "counts",
            "bin_index",
        ):
            dtype = np.int64
        elif name in ("basis", "projections", "incident"):
            dtype = np.complex128
        elif name in ("valid", "unique", "mapping_failed", "negative"):
            dtype = np.bool_
        if (
            array.dtype != dtype
            or array.shape != tuple(lengths[a] for a in axes[name])
            or np.isinf(array).any()
            or (name.endswith(("_se", "_spread")) and (array < 0).any())
        ):
            raise ValueError(f"Invalid delay field {name}")
    valid = values["valid"]
    retained = values["draw_retained"]
    _check_support(values, details)
    if np.count_nonzero(np.any(retained > 0, axis=(1, 2))) != result.retained or np.any(
        retained[~valid]
    ):
        raise ValueError("Invalid support")
    if observable == "contrast":
        a, b = _pair(details["channels"], c)
        if (
            details["contrast_labels"] != [labels[a], labels[b]]
            or not np.array_equal(retained, valid)
            or not np.array_equal(valid.sum(axis=0), values["retained"])
            or not np.array_equal(np.isfinite(values["contrast"]), valid)
            or not np.array_equal(
                values["diagonals"][..., 0] - values["diagonals"][..., 1],
                values["contrast"],
                equal_nan=True,
            )
        ):
            raise ValueError("Inconsistent channel contrast")
        return
    bins = values["bin_index"]
    counts = values["counts"]
    accepted = bins >= 0
    samples = values["samples"]
    weights = values["sample_weight"]
    eligible = np.isfinite(samples) & np.isfinite(weights) & (weights > 0)
    if (
        not np.array_equal(
            np.broadcast_to(valid[..., None], values["proper"].shape),
            np.isfinite(values["eigenvalues"]),
        )
        or not np.array_equal(values["negative"], values["eigenvalues"] < 0)
        or not np.array_equal(
            values["proper"],
            np.where(values["negative"], np.nan, values["eigenvalues"]),
            equal_nan=True,
        )
        or not np.array_equal(accepted, np.isfinite(values["samples"]))
        or not np.array_equal(
            bins, inference.bin_indices(samples, values["edges"], eligible)
        )
        or not np.array_equal(
            np.where(accepted, weights, 0.0).sum(axis=-1), values["draw_weight"]
        )
        or np.any(samples < 0)
        or np.any(accepted & values["mapping_failed"])
        or np.any((values["group"][valid] < 0) | (values["group"][valid] >= c))
        or np.any((values["resolution"][valid] < 0) | (values["resolution"][valid] > 2))
        or not np.array_equal(retained, accepted.sum(axis=-1))
        or not np.array_equal(
            np.count_nonzero(values["draw_weight"] > 0, axis=0), values["retained"]
        )
        or np.any(bins < -1)
        or np.any(bins >= counts.shape[-1])
        or np.any(counts < 0)
        or np.any(counts.sum(axis=-1) != retained.sum(axis=0))
        or np.any(values["rejected"] + retained.sum(axis=0) != n * lengths["outcome"])
    ):
        raise ValueError("Inconsistent delay histogram")
    for i, j in np.ndindex(m, e):
        selected = bins[:, i, j]
        if not np.array_equal(
            np.bincount(selected[selected >= 0], minlength=counts.shape[-1]), counts[i, j]
        ):
            raise ValueError("Incorrect mass support by bin")
    if "incident" in values:
        _incident(values["incident"], c)
        if (
            np.any(values["probabilities"] < 0)
            or not np.allclose(
                values["probabilities"][valid].sum(axis=-1),
                1.0,
                atol=64 * c * np.finfo(float).eps,
                rtol=0,
            )
            or observable == "incident"
            and (
                not np.array_equal(weights, _incident_weights(values), equal_nan=True)
                or np.any(
                    (retained > 0)
                    & (values["draw_weight"] <= 64 * c * np.finfo(float).eps)
                )
            )
        ):
            raise ValueError("Inconsistent projector weights")
    if observable == "adjusted" and (
        details["model"] not in ("diagonal", "mean")
        or details["source"] not in ("supplied", "semicircle", "self_consistent")
        or np.any((values["T"] < 0) | (values["T"] > 1))
        or not np.array_equal(values["unique"], np.isfinite(values["adjusted"]))
        or not np.array_equal(values["unique"], values["adjustment_status"] == 0)
        or np.any(values["unique"] & (values["negative"] | ~(values["effective"] > 0)))
    ):
        raise ValueError("Inconsistent adjustment")
