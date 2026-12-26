import json
import unittest
from fractions import Fraction
from math import inf, isclose, nan, sqrt

import numpy as np

from rmtpy.transmission_moments import TransmissionMoments, status


def moments(rows):
    state = TransmissionMoments()
    for x, y in rows:
        state = state.merge(TransmissionMoments.pair(x, y))
    return state


class TransmissionReduction(unittest.TestCase):
    def test_joint_deletions_distinguish_two_pairings_of_the_same_endpoints(self):
        z = [1, 1j, -1, 0]
        same = moments(zip(z, z, strict=True))
        swapped = moments(zip(z, z[::-1], strict=True))
        for corrected in (True, False):
            self.assertEqual(same.exact(corrected), (0, 0))
            point, variance = swapped.exact(corrected)
            self.assertEqual(point, 0)
            self.assertGreater(variance, 0)

    def test_sign_and_phase_both_precisions(self):
        for dtype in (np.complex64, np.complex128):
            x = np.asarray([1, -1j, -1, 1j], dtype=dtype)
            y = np.ones(4, dtype=dtype)
            forward = moments(zip(x, y, strict=True))
            reverse = moments(zip(y, x, strict=True))
            self.assertEqual(forward.exact(True), (Fraction(4, 3), 0))
            self.assertEqual(forward.exact(False), (1, 0))
            self.assertEqual(reverse.exact(True), (Fraction(-4, 3), 0))
            self.assertEqual(reverse.exact(False), (-1, 0))
            for state in (forward, reverse):
                self.assertEqual(state.estimates()[1]["status"], "outside_contrast_range")

    def test_no_clipping_of_single_level(self):
        state = moments([(2, 0)] * 3)
        values, support = state.estimates(single=True)
        self.assertEqual(values, dict(estimate=-3, se=0, plugin=-3, plugin_se=0))
        self.assertEqual(support["status"], "outside_unit_interval")

    def test_exact_signal_survives_endpoint_rounding_and_variance_underflow(self):
        for exponent in (-84, -400):
            scale = 2.0**exponent
            x = [complex(0.5, j * scale) for j in range(1, 4)]
            paired = moments((z, 0.5) for z in x)
            left = moments((z, 0) for z in x).estimates(single=True)[0]
            right = moments([(0.5, 0)] * 3).estimates(single=True)[0]
            self.assertEqual(left["estimate"], right["estimate"])
            unit = Fraction(scale) ** 2
            self.assertEqual(paired.exact(True), (-11 * unit / 3, 52 * unit**2 / 9))
            self.assertEqual(paired.exact(False), (-4 * unit, 193 * unit**2 / 36))
            values, support = paired.estimates()
            self.assertEqual(support["status"], "ok")
            self.assertEqual(values["estimate"], float(-11 * unit / 3))
            self.assertEqual(values["plugin"], float(-4 * unit))
            self.assertTrue(isclose(values["se"], sqrt(52) / 3 * unit, rel_tol=2e-15))
            self.assertTrue(
                isclose(values["plugin_se"], sqrt(193) / 6 * unit, rel_tol=2e-15)
            )

    def test_unrepresentable_signals_do_not_become_exact_zeros(self):
        for exponent in (-600, 600):
            state = moments((j * 2.0**exponent, 0) for j in range(1, 4))
            values, support = state.estimates()
            self.assertEqual(support["status"], "range")
            self.assertTrue(all(x is None for x in values.values()))

    def test_exact_availability(self):
        statuses = (
            "no_usable_draws",
            "insufficient_draws",
            "insufficient_deletions",
            "ok",
        )
        for n, reason in enumerate(statuses):
            values, support = moments([(0.5, 0.5)] * n).estimates()
            self.assertEqual(support, dict(retained=n, sizes=[], status=reason))
            self.assertEqual(
                values,
                dict(
                    estimate=0.0 if n >= 2 else None,
                    se=0.0 if n >= 3 else None,
                    plugin=0.0 if n else None,
                    plugin_se=0.0 if n >= 2 else None,
                ),
            )

    def test_record_size_uneven_reverse_merge_and_restart(self):
        rows = [(complex(i / 11, 0.25), complex(i / 13, -i / 16)) for i in range(10)]
        state = TransmissionMoments()
        for part in (rows[3:], rows[1:3], rows[:1]):
            state = state.merge(moments(part))
            record = json.loads(json.dumps(state.record()))
            self.assertEqual(len(record), 21)
            state = TransmissionMoments.restore(record)
        self.assertEqual(state, moments(rows))

    def test_inconsistent_checkpoints(self):
        record = moments([(0.5, 0.25)]).record()
        for i, value in (
            (0, True),
            (0, -1),
            (0, 0),
            (1, "2/4"),
            (1, "1/0"),
            (5, "1"),
            (7, "1"),
        ):
            invalid = record.copy()
            invalid[i] = value
            with self.assertRaises(ValueError):
                TransmissionMoments.restore(invalid)
        for invalid in (record[:-1], record + ["0"], tuple(record)):
            with self.assertRaises(ValueError):
                TransmissionMoments.restore(invalid)

    def test_reject_nonfinite_amplitudes_and_impossible_fields(self):
        for z in (nan, inf, complex(1, -inf)):
            with self.assertRaises(ValueError):
                TransmissionMoments.pair(1, z)
        fields = dict(estimate=0.0, se=0.0, plugin=0.0, plugin_se=0.0)
        for bad, n in (
            (fields, 2),
            (dict(fields, extra=None), 4),
            (dict(fields, se=-1.0), 5),
            (dict(fields, plugin=nan), 3),
        ):
            with self.assertRaises(ValueError):
                status(bad, n)
