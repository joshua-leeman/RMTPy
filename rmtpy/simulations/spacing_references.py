from typing import Literal

from matplotlib.lines import Line2D
from matplotlib.patches import Patch

type SpacingReference = tuple[
    str, int, str, Literal["solid", "dashed", "dashdot", "dotted"]
]


SPACING_REFERENCES: tuple[SpacingReference, ...] = (
    ("GOE surmise", 1, "#0072B2", "solid"),
    ("GUE surmise", 2, "#009E73", "dashed"),
    ("GSE surmise", 4, "#CC79A7", "dashdot"),
    ("Poisson", 0, "#000000", "dotted"),
)


SPACING_REFERENCE_LABELS: tuple[str, ...] = tuple(
    label for label, _, _, _ in SPACING_REFERENCES
)


def spacing_legend_handles(
    *,
    histogram_color: str,
    histogram_alpha: float,
    width: float,
    alpha: float,
) -> tuple[Patch | Line2D, ...]:
    histogram_handle = Patch(color=histogram_color, alpha=histogram_alpha)
    reference_handles = tuple(
        Line2D(
            [0],
            [0],
            color=color,
            linestyle=style,
            linewidth=width,
            alpha=alpha,
            label=label,
        )
        for label, _, color, style in SPACING_REFERENCES
    )

    return (histogram_handle, *reference_handles)
