import numpy as np
from matplotlib.axes import Axes
from matplotlib.ticker import FixedLocator


def _nonnegative_curves(
    *curves: tuple[np.ndarray, np.ndarray], xlim: tuple[float, ...] = ()
) -> bool:
    """Classify visible central values, excluding uncertainty tails."""
    for coordinates, values in curves:
        visible = np.isfinite(coordinates)
        if xlim:
            visible &= (coordinates >= min(xlim)) & (coordinates <= max(xlim))
        ordinates = values[..., visible]
        if np.any(np.isfinite(ordinates) & (ordinates < 0)):
            return False
    return True


def _pad_ylim(ax: Axes, *, fraction: float = 0.05, nonnegative: bool = False) -> None:
    lower, upper = sorted(ax.get_ylim())
    inverted = ax.yaxis_inverted()
    ticks = np.asarray(ax.get_yticks(), dtype=float)
    ticks = ticks[np.isfinite(ticks) & (ticks >= lower) & (ticks <= upper)]
    if ax.get_yscale() == "log":
        ticks = ticks[ticks > 0]
    if len(ticks) < 2:
        return
    transform = ax.yaxis.get_transform()
    bounds = np.asarray(transform.transform([lower, ticks[0], ticks[-1], upper]))
    if not np.all(np.isfinite(bounds)):
        return
    left, first, last, right = bounds
    gap = max(fraction * (last - first), first - left, right - last)
    padded = transform.inverted().transform([first - gap, last + gap])
    if nonnegative and ax.get_yscale() == "linear" and ticks[0] == 0.0:
        padded[0] = 0.0
    ax.yaxis.set_major_locator(FixedLocator(tuple(float(tick) for tick in ticks)))
    _ = ax.set_ylim(tuple(padded[::-1] if inverted else padded))


def _set_tick_aligned_ylim(ax: Axes, *, nonnegative: bool = False) -> None:
    automatic = ax.get_autoscaley_on()
    if automatic:
        for sibling in ax.get_shared_y_axes().get_siblings(ax):
            if sibling.get_autoscaley_on():
                sibling.margins(y=0)
    lower, upper = ax.get_ylim()
    inverted = lower > upper
    lower, upper = sorted((lower, upper))
    if automatic and nonnegative and ax.get_yscale() == "linear":
        lower = 0.0
    locator = ax.yaxis.get_major_locator()
    ticks = np.asarray(locator.tick_values(lower, upper), dtype=float)
    ticks = ticks[np.isfinite(ticks)]
    if ax.get_yscale() == "log":
        ticks = ticks[ticks > 0]
    below, above = ticks[ticks <= lower], ticks[ticks >= upper]
    if len(below) and len(above):
        lower, upper = float(below[-1]), float(above[0])
    if lower < upper:
        selected = tuple(float(tick) for tick in ticks if lower <= tick <= upper)
        ax.yaxis.set_major_locator(FixedLocator(selected))
        _ = ax.set_ylim((upper, lower) if inverted else (lower, upper))
        _pad_ylim(ax, nonnegative=nonnegative)
