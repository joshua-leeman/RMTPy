from unittest import TestCase

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rmtpy.families.state_statistics import joint_statistics, score


def estimates(rows, *, initial=0, partner=None, prediction=None):
    calibration = {}
    if prediction is not None:
        calibration = dict(
            fixed=(np.array([1 / 16]), np.array([15 / 16])),
            predict=lambda *_: prediction[:, None],
        )
    return joint_statistics(
        rows[:, :, None],
        initial=initial,
        partner=partner,
        state_ids=range(len(rows)),
        **calibration,
    )


class StateContrasts(TestCase):
    def test_equal_nonseed_mass_per_component(self):
        rows = np.tile([1 - 3 / 64, 1 / 64, 1 / 64, 1 / 64], (31, 1))
        rows[0] = 0.25
        result = estimates(rows)
        for key in ("redistribution", "redistribution_se"):
            assert_array_equal(result[key], 0)

    def test_population_rounding_does_not_set_the_contrast(self):
        shift = 2.0**-54
        rows = np.full((4, 4), 0.25)
        rows[0, 1] += shift
        rows[0, 2] -= shift
        for data in (rows, rows[::-1]):
            result = estimates(data)
            expected = shift * np.array([0, 1, -1, 0]) / 4
            assert_array_equal(result["populations"], 0.25)
            assert_allclose(result["redistribution"][:, 0], expected, rtol=2e-12, atol=0)
            assert_allclose(
                result["redistribution_se"][:, 0], abs(expected), rtol=2e-12, atol=0
            )

    def test_allowed_components_include_leakage_in_escaped_mass(self):
        rows = np.tile([0.25, 0.5, 0.25, 0], (7, 1))
        shift = 2.0**-54
        rows[0, 0] += shift
        rows[0, 2] -= shift
        for leak in (0, 2.0**-53):
            rows[:, 1] = 0.5 - leak
            rows[:, 3] = leak
            values = estimates(rows, initial=1, partner=3)
            expected = np.array([shift / 7 - leak / 2, 0, -shift / 7 - leak / 2, 0])
            assert_allclose(
                values["allowed_redistribution"][:, 0], expected, rtol=2e-12, atol=0
            )
            assert_allclose(
                values["allowed_redistribution_se"][:, 0],
                [shift / 7, 0, shift / 7, 0],
                rtol=2e-12,
                atol=0,
            )

    def test_uniform_distance_excess_and_ratio(self):
        n = 31
        rows = np.full((n, 4), 0.25)
        rows[0, 1] += 2.0**-54
        rows[0, 2] -= 2.0**-54
        values = estimates(rows, prediction=rows[-1])
        x = 2.0**-54 / n
        for key in ("distance", "distance_se"):
            assert_allclose(values[key], x, rtol=2e-12, atol=0)
        for name, scale, raw in (("hs", 2, 0.75), ("kl", 4, np.log(4))):
            error = scale * x * x * n / (n - 1)
            assert_allclose(values[name + "_excess"], scale * x * x, rtol=2e-12, atol=0)
            assert_allclose(values[name + "_excess_se"], error, rtol=2e-12, atol=0)
            assert_allclose(values[name + "_ratio_se"], error / raw, rtol=2e-12, atol=0)
            assert_array_equal(values[name + "_se"], 0)

    def test_broad_cancellation_against_uniform_reference(self):
        rows = np.array(
            [
                [0.25, 0.375, 0.125, 0.25],
                [0.25, 0.125, 0.375, 0.25],
                [0.25, 0.25, 0.25, 0.25],
                [0.25, 0.25, 0.25, 0.25],
            ]
        )
        rows[2, 1] += 2.0**-54
        rows[2, 2] -= 2.0**-54
        result = estimates(rows, prediction=rows[-1])
        assert_array_equal(result["distance"], 2.0**-56)
        assert_array_equal(result["hs_excess"], 2.0**-111)

    def test_fixed_loss_is_constant_across_a_symmetric_transfer(self):
        rows = np.full((7, 4), 0.25)
        rows[0, 1] += 2.0**-40
        rows[0, 2] -= 2.0**-40
        values = estimates(rows, prediction=rows[-1])
        for name in ("hs", "kl", "hs_normalized", "kl_normalized"):
            assert_array_equal(values[name + "_se"], 0)

    def test_direct_comparison_of_normalized_populations(self):
        rows = np.full((4, 4, 1), 0.25)
        rows[0, 1] += 2.0**-54
        rows[0, 2] -= 2.0**-54
        values = score(rows, prediction=rows[-1])
        assert_array_equal(values["distance"], 2.0**-56)
        assert_array_equal(values["hs_excess"], 2.0**-111)

    def test_fixed_seed_contrast_preserves_whole_draw_error(self):
        rows = np.full((4, 4), 0.25)
        rows[0, 0] += 2.0**-54
        rows[0, 1] -= 2.0**-54
        result = estimates(rows, prediction=rows[-1])
        assert_array_equal(result["contrast"], 2.0**-56)
        assert_allclose(result["contrast_se"], 2.0**-56, rtol=2e-12, atol=0)

    def test_uniform_raw_loss_on_a_mixed_tile(self):
        rows = np.full((7, 4, 2), 0.25)
        rows[0, 1, 0] += 2.0**-54
        rows[0, 2, 0] -= 2.0**-54
        rows[1:, :, 1] = [0.625, 0.125, 0.125, 0.125]
        result = joint_statistics(
            rows,
            initial=0,
            partner=None,
            state_ids=range(7),
            fixed=(np.full(2, 1 / 16), np.full(2, 15 / 16)),
            predict=lambda *_: np.full((4, 2), 0.25),
        )
        for name in ("hs", "kl"):
            assert_array_equal(result[name + "_se"], 0)
            self.assertTrue((result[name + "_excess_se"] > 0).all())
