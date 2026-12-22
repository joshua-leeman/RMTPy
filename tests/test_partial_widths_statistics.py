import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from rmtpy import api
from rmtpy.families import widths


def width_plan(
    contacts=None, *, ensemble=None, multipliers=(1.0,), states=(0, 1), channels=(0, 1)
):
    if ensemble is None:
        ensemble = dict(
            law="GUE", num_majoranas=6, radius=6.0, energy_unit="E", precision="float64"
        )
    return api.plan(
        ensemble,
        "widths",
        sequence=api.Sequence(231),
        measurements=dict(
            fields=("energies", "intensity"),
            coordinate="raw",
            contacts=np.eye(4, 2) if contacts is None else contacts,
            states=states,
            channels=channels,
            multipliers=multipliers,
            totals=True,
        ),
    )


def estimate(run, **settings):
    return api.estimate(
        run, statistic=dict(kind="widths", **settings), uncertainty="delete_draw"
    )


class WidthRoutingTests(unittest.TestCase):
    def test_partial_and_total_widths_are_accumulated_and_finalized(self):
        samples = np.array([[[2.0, 4.0], [6.0, 8.0]], [[4.0, 8.0], [12.0, 16.0]]])
        plan = width_plan(10 * np.eye(4, 2))
        with tempfile.TemporaryDirectory() as root:
            with patch.object(widths, "intensities", side_effect=samples[:, None]):
                run = api.save(api.sample(plan, indices=(1, 2), workers=1), store=root)
            np.testing.assert_array_equal(run.intensity[:, 0], samples)
            for state, channel, values, mean in (
                (0, 0, [2.0, 4.0], 3.0),
                (1, 0, [6.0, 12.0], 9.0),
                (1, 1, [8.0, 16.0], 12.0),
                (0, "total", [6.0, 12.0], 9.0),
                (1, "total", [14.0, 28.0], 21.0),
            ):
                raw_edges = np.geomspace(1.0e-5, 100, 61)
                result = estimate(
                    run, state=state, channel=channel, edges=raw_edges / mean
                )
                expected = np.histogram(values, bins=raw_edges)[0]
                np.testing.assert_array_equal(result.values["counts"], expected)
                np.testing.assert_allclose(result.edges, raw_edges / mean)
                np.testing.assert_allclose(
                    result.values["density"], expected / (2 * np.diff(result.edges))
                )
                self.assertEqual(result.retained, 2)
                self.assertEqual(result.values["mean"][0], mean)

    def test_invalid_average_width_is_terminal_and_does_not_rescale_bins(self):
        plan = width_plan()
        for invalid in (np.nan, np.inf):
            with (
                self.subTest(invalid=invalid),
                patch.object(
                    widths,
                    "intensities",
                    return_value=np.full(plan.intensity_shape, invalid),
                ),
                self.assertRaises(ValueError),
            ):
                api.sample(plan, indices=[1], workers=1)
        zero = width_plan(multipliers=(0.0,))
        edges = np.array([0.0, 1.0, 2.0])
        with tempfile.TemporaryDirectory() as root:
            run = api.save(api.sample(zero, indices=[1, 2], workers=1), store=root)
            for channel in (0, "total"):
                normalized = estimate(run, state=0, channel=channel, edges=edges)
                self.assertEqual(normalized.details["reason"], "zero_mean")
                np.testing.assert_array_equal(normalized.edges, edges)
                self.assertTrue(np.isnan(normalized.values["density"]).all())
                raw = estimate(run, state=0, channel=channel, edges=edges, scale="raw")
                self.assertEqual(raw.details["zeros"], 2)
                np.testing.assert_array_equal(raw.values["counts"], [2, 0])
                np.testing.assert_array_equal(raw.values["density"], [1.0, 0.0])
