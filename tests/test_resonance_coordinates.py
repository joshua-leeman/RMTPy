import tempfile
import unittest

import numpy as np

from rmtpy import api, solves
from rmtpy.ensembles import GUE
from rmtpy.families import pole_statistics, resonances

C = 2**53
ORDERED = [C + 2, C, C - 1, C + 2]
UNSUPPORTED = "represent|precision"


def saved_run(store):
    ensemble = GUE(num_majoranas=6, seed=231, dtype="float64")
    plan = api.plan(
        ensemble,
        "resonances",
        sequence=ensemble.sequence,
        measurements=dict(
            fields=("poles",), coordinate="raw", contacts=np.eye(4, 2), multipliers=[1.0]
        ),
    )
    parent = api.save(api.sample(plan, indices=(1, 2, 3), workers=1), store=store)
    return api.load(parent.id, store=store)


def estimate(run, kind, **options):
    return api.estimate(
        run, statistic=dict(kind=kind, opening=0, **options), uncertainty="delete_draw"
    )


class ResonanceCoordinates(unittest.TestCase):
    def test_shifted_trace_and_per_channel_delay(self):
        expected = np.array([4 / 17, 4, 4 / 5, 4 / 17])
        w = np.eye(2)
        for dtype in (np.int64, np.uint64, np.float32, np.float64):
            with self.subTest(dtype=dtype):
                center = 32 if dtype == np.float32 else C
                h = np.eye(2, dtype=dtype) * center
                energies = np.array([center + 2, center, center - 1, center + 2], dtype)
                p = resonances.solve(h, w)
                self.assertTrue(p.valid, p.reason)
                np.testing.assert_allclose(p.trace(energies), 2 * expected, rtol=2e-15)
                np.testing.assert_allclose(
                    p.delay(energies, channel_count=2), expected, rtol=2e-15
                )
                self.assertEqual(
                    [int(x) for x in pole_statistics.grid(energies)], energies.tolist()
                )
                gram = solves.open_response(h, w, energies=energies, delay=True).gram
                np.testing.assert_allclose(gram[:, 0, 0].real, expected, rtol=2e-15)

    def test_unsupported_integer_probe(self):
        p = resonances.solve(np.eye(2) * C, np.eye(2))

        def delay(energies):
            return p.delay(energies, channel_count=2)

        for energies in (
            np.array([C + 1], np.int64),
            np.array([C + 1], np.uint64),
            np.array([-(C + 1)], np.int64),
            np.array([2**63 - 1], np.int64),
            np.array([2**64 - 1], np.uint64),
            [C + 1, 0.0],
            [np.array(C + 1), 0.25],
            [np.uint64(C + 1), np.int64(-1)],
        ):
            for operation in (p.trace, delay, pole_statistics.grid):
                with (
                    self.subTest(energies=energies, operation=operation.__name__),
                    self.assertRaisesRegex(ValueError, UNSUPPORTED),
                ):
                    operation(energies)
        limits = np.array([2**63, 2**63 + 2048, 2**64 - 2048], np.uint64)
        self.assertEqual([int(x) for x in pole_statistics.grid(limits)], limits.tolist())

    def test_hamiltonian_and_mapped_centers(self):
        for dtype in (np.int64, np.uint64):
            levels = np.array([C, C + 1], dtype)
            p = resonances.solve(np.diag(np.array([C, C + 2], dtype)), np.eye(2))
            np.testing.assert_array_equal(p.gaps(), [2.0])
            self.assertEqual(p.multiplicity, 1)
            with (
                self.subTest(dtype=dtype, entry="matrix"),
                self.assertRaisesRegex(ValueError, UNSUPPORTED),
            ):
                resonances.solve(np.diag(levels), np.eye(2))
            with (
                self.subTest(dtype=dtype, entry="levels"),
                self.assertRaisesRegex(ValueError, UNSUPPORTED),
            ):
                p.gaps(levels)
        for h in ([[C, 0.0], [0.0, C + 1]], [[0.0, C + 1], [C + 1, 0.0]]):
            with self.subTest(h=h), self.assertRaisesRegex(ValueError, UNSUPPORTED):
                resonances.solve(h, np.eye(2))

    def test_extended_coordinates(self):
        w = np.eye(2) * 2.0**-26
        h = np.eye(2, dtype=np.longdouble)
        p = resonances.solve(h, w)
        grid = np.array([1.0, 1.0 + 2.0**-52], dtype=np.longdouble)
        np.testing.assert_allclose(p.delay(grid, channel_count=2) * 2.0**-52, [4, 0.8])
        if np.finfo(np.longdouble).nmant > 52:
            z = np.longdouble(1) + np.longdouble(2) ** -53
            with self.assertRaisesRegex(ValueError, UNSUPPORTED):
                p.delay([z], channel_count=2)
            with self.assertRaisesRegex(ValueError, UNSUPPORTED):
                pole_statistics.grid([z])
            h[1, 1] = z
            with self.assertRaisesRegex(ValueError, UNSUPPORTED):
                resonances.solve(h, w)
            h = np.eye(2, dtype=np.clongdouble)
            h[0, 1] = 1j * z
            h[1, 0] = -1j * z
            with self.assertRaisesRegex(ValueError, UNSUPPORTED):
                resonances.solve(h, w)
            with tempfile.TemporaryDirectory() as store:
                run = saved_run(store)
                with self.assertRaisesRegex(ValueError, UNSUPPORTED):
                    estimate(run, "visible_delay", energies=[z])
                with self.assertRaisesRegex(ValueError, UNSUPPORTED):
                    estimate(run, "delay_correlation", center=z, separations=[0.0])

    def test_endpoint_resolution_and_orientation(self):
        ensemble = GUE(num_majoranas=6, seed=231, dtype="float64")
        center = 0.5
        axis = np.array([0.125, -0.125, 0.0, 0.125])
        mid, spacing, probes = pole_statistics.endpoints(ensemble, center, axis)
        self.assertEqual(mid, center)
        step = spacing / 16
        np.testing.assert_array_equal(
            probes, center + np.array([-step, step, 0, -step, step, -step, 0, step, 0])
        )
        _, _, near = pole_statistics.endpoints(ensemble, center, np.array([2.0**-54]))
        self.assertLess(near[0], center)
        self.assertGreater(near[1], center)
        for value in (C + 1, np.uint64(2**64 - 1)):
            with (
                self.subTest(center=value),
                self.assertRaisesRegex(ValueError, UNSUPPORTED),
            ):
                pole_statistics.endpoints(ensemble, value, axis)
        for tiny in (2.0**-80, -(2.0**-80), 2.0**-55):
            with (
                self.subTest(separation=tiny),
                self.assertRaisesRegex(ValueError, "midpoint|collapse"),
            ):
                pole_statistics.endpoints(ensemble, center, np.array([0.0, tiny]))
        with self.assertRaisesRegex(ValueError, UNSUPPORTED):
            pole_statistics.endpoints(ensemble, center, np.array([C + 1]))

    def test_saved_axes_membership_and_sources(self):
        with tempfile.TemporaryDirectory() as store:
            run = saved_run(store)
            for dtype in (np.int64, np.uint64, np.float32, np.float64):
                with self.subTest(dtype=dtype):
                    energies = np.array(
                        [2, 0, 1, 2] if dtype == np.float32 else ORDERED, dtype
                    )
                    result = estimate(run, "visible_delay", energies=energies)
                    reopened = api.load(api.attach(run, result), store=store)
                    self.assertEqual(reopened.parent_id, run.id)
                    self.assertEqual(reopened.membership, run.membership)
                    self.assertEqual(reopened.retained, 3)
                    for axis in (reopened.values["probes"], reopened.times):
                        self.assertEqual([int(x) for x in axis], energies.tolist())
                    traces = np.stack(
                        [resonances.opening(row, 0).trace(energies) for row in run.rows]
                    )
                    np.testing.assert_array_equal(reopened.values["trace"], traces)
                    np.testing.assert_allclose(
                        reopened.values["delay"], traces.mean(0) / 2, rtol=2e-15, atol=0
                    )
            axis = np.array([0.25, -0.25, 0.0, -0.25], np.float32)
            result = estimate(run, "delay_correlation", center=0.5, separations=axis)
            reopened = api.load(api.attach(run, result), store=store)
            self.assertEqual(reopened.parent_id, run.id)
            np.testing.assert_array_equal(reopened.times, axis)
            shift = axis.astype(float) * reopened.details["spacing"] / 2
            np.testing.assert_array_equal(
                reopened.values["probes"], np.r_[0.5 - shift, 0.5 + shift, 0.5]
            )

    def test_saved_rejections(self):
        with tempfile.TemporaryDirectory() as store:
            run = saved_run(store)
            bad = np.array([C + 1, C + 4], np.uint64)
            for kind, options in (
                ("visible_delay", dict(energies=bad)),
                ("visible_delay", dict(energies=[0.0, C + 1])),
                ("delay_correlation", dict(center=C + 1, separations=[0])),
                ("delay_correlation", dict(separations=bad)),
                ("resonance_histogram", dict(observable="centers", edges=bad)),
                ("complex_histogram", dict(edges=[-1, 1], width_edges=bad)),
            ):
                with (
                    self.subTest(kind=kind, options=options),
                    self.assertRaisesRegex(ValueError, UNSUPPORTED),
                ):
                    estimate(run, kind, **options)
            with self.assertRaisesRegex(ValueError, "midpoint|collapse"):
                estimate(run, "delay_correlation", center=0.5, separations=[0, 2.0**-80])
