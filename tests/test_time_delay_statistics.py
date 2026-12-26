import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from rmtpy import api
from rmtpy.delay_coordinates import unfold
from rmtpy.families.delays import unpack
from tests import delay_views as delay
from tests.support import build_compound


class DelayUnfoldingTests(unittest.TestCase):
    def test_reciprocal_width_unfolding_and_sample_validation(self) -> None:
        data = unfold(
            np.array([2.0, 4.0, np.nan, np.inf, 0.0, -1.0]),
            energies=0.25,
            cdf=lambda x: x,
            support=(-1.0, 1.0),
            dimension=2,
        )
        np.testing.assert_allclose(data, [1.0, 2.0, np.nan, np.nan, np.nan, np.nan])
        spec = delay.plan(energies=(-0.1, 0.1))
        from dataclasses import replace

        sample = api.sample(spec, indices=[1], workers=1)
        broken = replace(sample.rows[0], packed=np.ones((2, 1)))
        with (
            patch("rmtpy.families.delays.measure", return_value=broken),
            self.assertRaises(ValueError),
        ):
            api.sample(spec, indices=[1], workers=1)


class DelaySamplingTests(unittest.TestCase):
    def test_seeded_sampling_and_unfolding_match_control(self) -> None:
        source = build_compound(max_degree=2, seed=314159)
        energies = np.array([-0.1, 0.1])
        with tempfile.TemporaryDirectory() as root:
            run = delay.saved(
                root,
                source=source.ensemble,
                contacts=source,
                energies=energies,
                indices=(1, 2),
            )
            control = list(source.wigner_smith_matrix_stream((1, 2), energies=energies))
            q = np.linalg.eigvalsh([matrices for matrices, _ in control])
            np.testing.assert_allclose(q, np.linalg.eigvalsh(unpack(run.packed))[:, 0])
            for coord, degree in (
                ("raw", None),
                ("ensemble", None),
                ("fit", 1),
                ("fit", 2),
            ):
                data = delay.estimate(run, coordinate=coord, degree=degree).values
                for e, energy in enumerate(energies):
                    for i, row in enumerate(run.rows):
                        if coord == "raw":
                            expected = q[i, e]
                        else:
                            density = source.ensemble.spectral_density
                            cdf = density.weight_cdf
                            if degree:
                                from rmtpy.simulations.unfolding import (
                                    TruncatedPolynomialCDFFactory,
                                )

                                coeff = density.compute_variate_coeffs(row.energies)
                                if (
                                    not np.isfinite(data["coefficients"][i]).all()
                                    or not np.isfinite(data["samples"][i, 0, e]).any()
                                ):
                                    self.assertTrue(data["mapping_failed"][i, 0, e].all())
                                    continue
                                np.testing.assert_allclose(
                                    data["coefficients"][i], coeff[: degree + 1]
                                )
                                (cdf,) = TruncatedPolynomialCDFFactory(
                                    density=density, degrees=[degree]
                                ).build_interpolators_from_coeffs(coeff)
                            expected = unfold(
                                q[i, e],
                                energies=energy,
                                cdf=cdf,
                                support=density.support,
                                dimension=2,
                            )
                        np.testing.assert_allclose(data["samples"][i, 0, e], expected)
                    self.assertEqual(
                        data["counts"][0, e].sum() + data["rejected"][0, e], 4
                    )


class DelayAccountingTests(unittest.TestCase):
    def test_boundaries_tail_mass_empty_and_rejected_samples(self):
        data = delay.distribution([[0.0, 1.0, 9.0, 10.0, 99.0, 100.0, np.nan, np.inf]])
        np.testing.assert_array_equal(data["counts"].ravel(), [1, 2, 3, 0])
        self.assertEqual(data["draw_retained"].item(), 6)
        self.assertAlmostEqual(np.sum(data["density"] * np.diff([1, 10, 100])), 5 / 6)
        self.assertAlmostEqual(data["mean"].item(), 219 / 6)
        tails = delay.distribution([[0.0, 1000.0]])
        np.testing.assert_array_equal(tails["density"], 0)
        joint = delay.distribution(
            [
                [0.0, 1.0, 9.0, 10.0, 99.0, 100.0],
                [0.0, 1000.0, np.nan, np.nan, np.nan, np.nan],
            ]
        )
        self.assertAlmostEqual(joint["mean"].item(), 1219 / 8)

    def test_mean_preserves_sample_filtering_and_weights_accepted_samples(self):
        data = delay.distribution([[-2.0, 0.0, np.nan], [4.0, 8.0, 12.0]])
        self.assertEqual(data["mean"].item(), 22 / 5)
        self.assertTrue(np.isnan(delay.distribution([[np.nan, np.nan]])["mean"].item()))

    def test_closed_channels_are_accounted_for_in_unfolding(self):
        with tempfile.TemporaryDirectory() as root:
            run = delay.saved(root, multipliers=[0.0], indices=[1, 2])
            raw = delay.estimate(run).values
            self.assertEqual(raw["counts"][0, 0, 0], 4)
            self.assertEqual(raw["mean"].item(), 0.0)
            mapped = delay.estimate(run, coordinate="ensemble").values
            self.assertEqual(mapped["rejected"].item(), 4)
            self.assertTrue(np.isnan(mapped["mean"].item()))
