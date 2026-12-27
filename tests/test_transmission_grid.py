from fractions import Fraction
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from rmtpy import api, transmission_grid
from rmtpy.channel_grid import Curves
from rmtpy.draws import draw
from rmtpy.ensembles import GUE
from rmtpy.transmission_moments import Quadratic, _display
from tests.test_transmission_measurement import direct, experiment


def channel_plan(**changes):
    h = GUE(num_majoranas=6, seed=231)
    w = np.eye(4, 3, dtype=complex) * [0.75, 1.0, 1.25]
    w[3, 0] = 0.25j
    options = dict(
        energies=(0.125, -0.375, 0.125),
        multipliers=(0.5, 1.0),
        pairs=((0, 1, 1, 0),),
        columns=(1,),
    )
    return experiment(h, w, **(options | changes))


def estimate(x, correction):
    n = len(x)
    traces = np.sum(abs(x) ** 2, axis=0)
    return (correction * traces - abs(np.sum(x, axis=0)) ** 2) / (n * (n - correction))


def omit(x, f):
    values = np.array([f(np.delete(x, i, axis=0)) for i in range(len(x))])
    return np.std(values, axis=0) * sqrt(len(x) - 1)


class TransmissionGrid(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.store, self.work = root / "store", root / "work"
        self.store.mkdir()
        self.work.mkdir()

    def result(self, p, count=7, **stat):
        return api.ensemble(
            p,
            count=count,
            scratch=self.work,
            store=self.store,
            statistic=dict(kind="transmission", **stat),
        ).values

    def test_affine_deletions_against_direct_scattering_and_literal_omissions(self):
        plan = channel_plan()
        z = self.result(plan, contrast=[1, 0])
        x = np.array(
            [
                [
                    [
                        direct(
                            draw(plan.sequence, index=i).matrix,
                            plan.contacts.matrix,
                            m,
                            e,
                        )
                        for e in plan.energies
                    ]
                    for m in plan.multipliers
                ]
                for i in range(1, 8)
            ]
        )
        for c, suffix in ((1, ""), (0, "_plugin")):

            def total(y, c=c):
                return 3 + estimate(np.diagonal(y, axis1=-2, axis2=-1), c).sum(-1)

            def flux(y, c=c):
                return 1 + estimate(y[:, 0, :, :, 1], c).sum(-1)

            def delta(y, total=total):
                return total(y)[1] - total(y)[0]

            def cov(y, c=c):
                u, v = y[:, 0, :, 0, 1], y[:, 0, :, 1, 0]
                return ((u - u.mean(0)) * (v - v.mean(0)).conj()).sum(0) / (len(y) - c)

            fields = [("delta_sum_T" + suffix, delta), ("m0_flux" + suffix + "_0", flux)]
            for part in ("real", "imag"):
                fields.append(
                    (
                        f"m0_cov{suffix}_0_{part}",
                        lambda y, part=part, cov=cov: getattr(cov(y), part),
                    )
                )
            for name, stat in fields:
                for key, expected in (("estimate", stat(x)), ("se", omit(x, stat))):
                    np.testing.assert_allclose(
                        z[name][key], expected, atol=2e-11, rtol=2e-10
                    )
                    self.assertEqual(z[name][key][0], z[name][key][2])
            self.assertGreater(
                np.max(abs(np.hypot(*omit(x, total)) - omit(x, delta))), 1.0e-4
            )

    def test_matched_and_disjoint_reference_errors(self):
        p = channel_plan()
        name = "delta_T_0"
        same = self.result(p, contrast=[1, 1])[name]
        self.assertEqual(same["estimate"], [0.0] * 3)
        self.assertEqual(same["se"], [0.0] * 3)
        conditional = self.result(p, contrast=[1, 1], conditional=True)[name]
        self.assertTrue(all(x > 0 for x in conditional["se"]))
        disjoint = self.result(
            p, contrast=[1, 1], indices=[1, 2, 3], reference=[4, 5, 6, 7]
        )[name]
        self.assertTrue(all(x > 0 for x in disjoint["se"]))

    def test_unbiased_covariance_on_prescribed_amplitudes(self):
        rows = [(2, 1, -1, 3), (3, -2, 1, 1), (-2, 0, 4, 2), (0, 2, 2, 1), (1, -4, -1, 0)]
        for flip in (False, True):
            table = Quadratic.empty(6)
            for a, b, c, d in reversed(rows):
                x = [complex(a, b) / 8, complex(c, d) / 8]
                table = table.merge(
                    transmission_grid._features("cov", (1, 0) if flip else (0, 1), (x,))
                )
            for imag, point, variance in (
                (False, Fraction(-3, 160), Fraction(5173, 1843200)),
                (True, Fraction(43, 1280), Fraction(553, 204800)),
            ):
                actual = transmission_grid._estimate(table, "cov", 1, imag, False, False)
                self.assertEqual(actual, (-point if flip and imag else point, variance))

    def test_point_and_error_have_separate_exponent_screens(self):
        u = 2.0**-1074
        table = Quadratic.empty(6)
        for a, b in ((u, 1.0), (0.0, 0.0), (0.0, -1.0)):
            table = table.merge(transmission_grid._features("cov", (0, 1), ([a, b],)))
        point, v = transmission_grid._estimate(table, "cov", 1, False, False, False)
        self.assertEqual(point, Fraction(u) / 2)
        self.assertEqual(v, Fraction(u) ** 2 / 3)
        curves = Curves()
        curves.add("c", 0.0, "E", 3, _display(point), se=_display(v, root=True))
        self.assertEqual(curves.values["c"]["estimate"], [None])
        self.assertEqual(curves.values["c"]["se"], [u])
        self.assertEqual(transmission_grid._scaled(2 * point, 3 * v, 8.0), (u, u))
        self.assertEqual(transmission_grid._scaled(2 * point, 3 * v, 1.0), (None, None))

    def test_mean_and_phase_keep_channel_order(self):
        p = channel_plan(tile=1)
        z = self.result(p)
        mean = np.mean(
            [
                direct(draw(p.sequence, index=i).matrix, p.contacts.matrix, 0.5, 0.125)
                for i in range(1, 8)
            ],
            axis=0,
        )
        for j, slot in enumerate(p.slots):
            self.assertAlmostEqual(
                z[f"m0_phase_{j}"]["estimate"][0], np.angle(mean[slot]), places=10
            )
            for part in ("real", "imag"):
                self.assertAlmostEqual(
                    z[f"m0_mean_{j}_{part}"]["estimate"][0],
                    getattr(mean[slot], part),
                    places=11,
                )
