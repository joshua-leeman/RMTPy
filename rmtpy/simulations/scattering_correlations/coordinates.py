"""Input separations in local Weisskopf escape-width units."""

from ...grids import to_increasing_energy_grid

MAX_SEPARATION = 5.5


def to_weisskopf_grid(values):
    grid = to_increasing_energy_grid(values)
    if grid[0] != 0.0 or grid[-1] > MAX_SEPARATION:
        raise ValueError(
            "Weisskopf separation grids must start at zero and lie within [0, 5.5]."
        )
    return grid
