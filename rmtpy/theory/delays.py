import math
from decimal import Decimal, localcontext

import numpy as np
from scipy.optimize import brentq

from ..families.resonances import coordinates


def _discriminant(s, A):
    return A**2 - 4 - 4 * A**3 * s - 27 * s**2 + 18 * A * s


def _scaled_delay_support(
    transmission: float, *, num_open_channels=1, heisenberg_time=1.0, factor=1.0
) -> tuple[float, float]:
    t = Decimal(float(transmission))
    with localcontext(prec=48 - t.adjusted()):
        g = 2 / t - 1
        if not math.isfinite(float(g)):
            raise ValueError("Delay support exceeds representable times")
        width = Decimal(math.cbrt(float(g)))
        scale = num_open_channels / Decimal(float(heisenberg_time))
        adjustment = float(factor)

        def discriminant(s):
            return float(_discriminant(s, 2 * g - s) / g**2)

        def inside(x):
            return math.isfinite(x) and discriminant(Decimal(x * adjustment) * scale) < 0

        def edge(lower, upper, coordinate, exterior):
            root = brentq(
                lambda v: discriminant(coordinate(Decimal(v))), lower, upper, xtol=1e-16
            )
            x = float(coordinate(Decimal(root)) / scale / Decimal(adjustment))
            interior = math.inf if exterior == 0 else 0.0
            for _ in range(16):
                if not 0 < x < math.inf:
                    break
                adjacent = math.nextafter(x, interior)
                if inside(x):
                    x = math.nextafter(x, exterior)
                elif inside(adjacent):
                    return x
                else:
                    x = adjacent
            raise ValueError("Could not bracket delay support in representable times")

        return (
            edge(1 / 64, 1.0, lambda v: v / g, 0.0),
            edge(0.0, 4.0, lambda v: 2 * g + width * v, math.inf),
        )


def _imaginary_root(s, A, discriminant):
    scale = max(abs(A), Decimal(10) ** ((s.adjusted() + 3) // 3), Decimal(1))
    a = float(A / scale)
    b = float(1 / scale**2)
    c = float(s / scale**3)

    def cubic(y):
        return ((y - a) * y + b) * y - c

    y = brentq(cubic, max(0.0, a / 2), 2.0, xtol=1e-18)
    derivative = y * (3 * y - 2 * a) + b
    return (-discriminant).sqrt() / (2 * Decimal(derivative) * scale**2)


def time_delay_pdf(
    times: np.ndarray[tuple[int], np.dtype[np.floating]],
    /,
    *,
    num_open_channels: int,
    heisenberg_time: float,
    transmission: float = 1.0,
) -> np.ndarray[tuple[int], np.dtype[np.floating]]:
    if (
        type(num_open_channels) is not int
        or num_open_channels < 1
        or not 0 < heisenberg_time < np.inf
    ):
        raise ValueError("Expected positive channel count and Heisenberg time")
    times = coordinates(times)
    if times.ndim != 1:
        raise ValueError("Expect a single time axis")
    if not np.isfinite(transmission) or not 0.0 < transmission <= 1.0:
        raise ValueError("Transmission must be finite and in (0, 1].")
    pdf = np.zeros_like(times, dtype=np.float64)
    evaluate = np.isfinite(times) & (times > 0)
    if transmission == 1.0:
        upper = 3 + math.sqrt(8)
        lower = 1 / upper
        with np.errstate(over="ignore", invalid="ignore"):
            s = times.astype(float) / heisenberg_time * num_open_channels
        near_edge = (abs(s - lower) < 1e-7) | (abs(s - upper) < 1e-7)
        inside = (lower < s) & (s < upper) & ~near_edge
        radicand = (upper - s[inside]) * (s[inside] - lower)
        pdf[inside] = np.sqrt(radicand) / (2 * np.pi * s[inside]) / times[inside]
        evaluate &= near_edge
    t = Decimal(float(transmission))
    with localcontext(prec=48 - t.adjusted()):
        g = 2 / t - 1
        scale = num_open_channels / Decimal(float(heisenberg_time))
        for index in np.flatnonzero(evaluate):
            s = Decimal(float(times[index])) * scale
            A = 2 * g - s
            discriminant = _discriminant(s, A)
            if discriminant < 0:
                imag = _imaginary_root(s, A, discriminant)
                pdf[index] = float(scale * imag / (Decimal(math.pi) * s**2))
    return pdf


def _grid(values, *, positive=False):
    x = coordinates(values).astype(float)
    if (
        x.ndim != 1
        or not x.size
        or not np.isfinite(x).all()
        or positive
        and (np.any(x <= 0) or np.any(x[1:] <= x[:-1]))
    ):
        raise ValueError("Use finite energies and an increasing positive delay grid")
    return x


def _axes():
    sample = ["multiplier", "energy"]
    curve = sample + ["time"]
    return dict(
        energies=["energy"],
        x=["time"],
        T=sample + ["channel"],
        heisenberg=["energy"],
        valid=sample,
        proper=curve,
        adjusted=curve,
        edge_x=sample + ["quantity", "edge", "step"],
        edge_pdf=sample + ["quantity", "edge", "step"],
    )


def _units(coordinate):
    unit = "1/E" if coordinate == "raw" else "1/state"
    density = "E" if coordinate == "raw" else "state"
    return dict(
        x=unit,
        energies="E",
        T="1",
        heisenberg=unit,
        proper=density,
        adjusted=density,
        valid="1",
        edge_x=unit,
        edge_pdf=density,
    )


def predict(
    run,
    *,
    x,
    energies=None,
    coordinate="raw",
    degree=None,
    transmission="semicircle",
    spacing=None,
    law="equation16",
):
    from ..delay_coordinates import heisenberg_time, transmissions

    plan = run.plan
    if (
        law != "equation16"
        or coordinate not in ("raw", "ensemble", "fit")
        or (degree is not None) != (coordinate == "fit")
        or coordinate == "fit"
        and (type(degree) is not int or degree < 1)
    ):
        raise ValueError(
            "Specify Eq. (16), coordinate and a degree only for fitted comparisons"
        )
    x = _grid(x, positive=True)
    energies = _grid(plan.energies if energies is None else energies)
    T = transmissions(plan, energies, transmission)
    heisenberg = (
        heisenberg_time(plan, energies, spacing=spacing)
        if coordinate == "raw"
        else np.full(energies.shape, 2 * np.pi)
    )
    mean = np.mean(T, axis=-1)
    valid = (mean > 0) & np.isfinite(mean) & (heisenberg > 0) & np.isfinite(heisenberg)
    proper = np.full((*valid.shape, len(x)), np.nan)
    adjusted = np.full_like(proper, np.nan)
    edge_x = np.full((*valid.shape, 2, 2, 17), np.nan)
    edge_pdf = np.full_like(edge_x, np.nan)
    C = plan.contacts.channels
    for m, e in zip(*np.nonzero(valid), strict=True):
        t_H = heisenberg[e]
        t = mean[m, e]
        for j, (density, factor) in enumerate(((proper, 1.0), (adjusted, t))):
            bounds = _scaled_delay_support(
                t, num_open_channels=C, heisenberg_time=t_H, factor=factor
            )
            lower, upper = bounds
            upper_extent = min(
                (upper - lower) / 4, math.cbrt(upper) * math.cbrt(t_H / C / factor) ** 2
            )
            steps = np.geomspace(1.0e-14, 0.5, 16)
            refine = edge_x[m, e, j]
            refine[:, 0] = bounds
            refine[0, 1:] = lower + lower * steps
            refine[1, 1:] = upper - np.maximum(math.ulp(upper), upper_extent * steps)
            grid = np.concatenate((x, refine.ravel()))
            pdf = factor * time_delay_pdf(
                factor * grid, num_open_channels=C, heisenberg_time=t_H, transmission=t
            )
            density[m, e] = pdf[: len(x)]
            edge_pdf[m, e, j] = pdf[len(x) :].reshape(refine.shape)
    values = dict(
        x=x,
        energies=energies,
        T=T,
        heisenberg=heisenberg,
        proper=proper,
        adjusted=adjusted,
        valid=valid,
        edge_x=edge_x,
        edge_pdf=edge_pdf,
    )
    details = dict(
        axes=_axes(),
        units=_units(coordinate),
        labels=list(plan.contacts.labels),
        multipliers=list(plan.multipliers),
        degree=degree,
        coordinate=coordinate,
        source=transmission if isinstance(transmission, str) else "supplied",
        comparison="mean transmission",
        clock="local spacing" if coordinate == "raw" else "unit spacing approximation",
    )
    return values, details


def validate(result):
    values = result.values
    if set(values) != set(_axes()) or result.details.get("axes") != _axes():
        raise ValueError("Incomplete delay comparison")
    x = _grid(values["x"], positive=True)
    valid = values["valid"]
    shape = (len(result.details["multipliers"]), len(result.times))
    C = len(result.details["labels"])
    degree = result.details["degree"]
    raw = result.coordinate == "raw"
    if (
        result.method != "equation16"
        or result.coordinate != result.details["coordinate"]
        or result.details.get("units") != _units(result.coordinate)
        or result.details.get("comparison") != "mean transmission"
        or result.details.get("source")
        not in ("supplied", "semicircle", "self_consistent")
        or result.details.get("clock")
        != ("local spacing" if raw else "unit spacing approximation")
        or (degree is not None) != (result.coordinate == "fit")
        or degree is not None
        and (type(degree) is not int or degree < 1)
        or not np.array_equal(values["energies"], result.times)
        or valid.shape != shape
        or valid.dtype != bool
        or not C
        or values["T"].shape != (*shape, C)
        or values["heisenberg"].shape != result.times.shape
        or any(
            a.dtype != np.float64 or np.isinf(a).any()
            for k, a in values.items()
            if k != "valid"
        )
    ):
        raise ValueError("Invalid delay comparison coordinate, channels or precision")
    T = values["T"]
    clock = values["heisenberg"]
    expected = (clock > 0) & (T.mean(axis=-1) > 0)
    if (
        np.any((T < 0) | (T > 1))
        or np.any(clock <= 0)
        or not np.array_equal(valid, expected)
        or result.coordinate != "raw"
        and not np.all(clock == 2 * np.pi)
    ):
        raise ValueError("Invalid transmission or clock")
    for key in ("proper", "adjusted", "edge_x", "edge_pdf"):
        a = values[key]
        axes = (2, 2, 17) if key.startswith("edge") else (len(x),)
        if (
            a.shape != (*shape, *axes)
            or not np.isnan(a[~valid]).all()
            or not np.isfinite(a[valid]).all()
            or (a[valid] < 0).any()
        ):
            raise ValueError("Invalid saved density or support")
    bounds = values["edge_x"][valid, ..., 0]
    refinements = values["edge_x"][valid]
    if (
        np.any(bounds[..., 0] <= 0)
        or np.any(bounds[..., 0] >= bounds[..., 1])
        or np.any(np.diff(refinements[..., 0, :], axis=-1) < 0)
        or np.any(np.diff(refinements[..., 1, :], axis=-1) > 0)
        or np.any(refinements[..., 0, -1] >= refinements[..., 1, -1])
        or not np.allclose(
            bounds[:, 0] / T[valid].mean(axis=-1)[:, None],
            bounds[:, 1],
            rtol=8 * np.finfo(float).eps,
            atol=0,
        )
        or np.any(values["edge_pdf"][valid, ..., 0] != 0)
    ):
        raise ValueError("Invalid support endpoints")
