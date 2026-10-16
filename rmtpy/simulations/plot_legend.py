import dataclasses
from collections.abc import Callable
from typing import Literal, cast

from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.legend import Legend
from matplotlib.legend_handler import HandlerTuple

type LegendAlignment = Literal["left", "center", "right"]


type LegendHandle = Artist | tuple[Artist, ...]


type LegendLocation = Literal[
    "best",
    "upper right",
    "upper left",
    "lower left",
    "lower right",
    "right",
    "center left",
    "center right",
    "lower center",
    "upper center",
    "center",
]


@dataclasses.dataclass(kw_only=True, eq=False, weakref_slot=False)
class PlotLegend:
    handles: tuple[LegendHandle, ...] = ()
    labels: tuple[str, ...] = ()
    fontsize: int = 10
    textalignment: LegendAlignment = "left"
    on_black_background: bool = False
    loc: LegendLocation = "best"
    bbox: tuple[float, ...] = ()
    frameon: bool = False

    def combine_uncertainty(
        self, index: int, handle: tuple[Artist, ...], label: str, /
    ) -> None:
        self.handles = (*self.handles[:index], handle, *self.handles[index + 1 :])
        self.labels = (*self.labels[:index], label, *self.labels[index + 1 :])

    def configure(self, ax: Axes) -> None:
        if self.handles and self.labels:
            configure_legend = cast(Callable[..., Legend], ax.legend)
            legend = configure_legend(
                handles=self.handles,
                labels=self.labels,
                loc=self.loc,
                bbox_to_anchor=self.bbox,
                frameon=self.frameon,
                fontsize=self.fontsize,
                alignment=self.textalignment,
                handler_map={tuple: HandlerTuple(ndivide=1)},
            )
            if self.on_black_background:
                for text in legend.get_texts():
                    text.set_color("white")


def curve_with_error_label(label: str, standard_error: str, /) -> str:
    if label.startswith("$") and label.endswith("$") and (label.count("$") == 2):
        return f"{label[:-1]} \\pm {standard_error}$"

    return f"{label} $\\pm {standard_error}$"
