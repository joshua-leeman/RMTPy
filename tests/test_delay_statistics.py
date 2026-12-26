from dataclasses import replace
from fractions import Fraction
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import PchipInterpolator

from rmtpy import api
from rmtpy.delay_coordinates import heisenberg_time, transmissions, unfold
from rmtpy.families.delay_statistics import _incident_weights, channel_contrast, modes
from rmtpy.families.delays import pack
from rmtpy.inference.delays import compare, contrast, distribution
from rmtpy.records import validate_result


def request(contacts, *, stream=0):
    return api.plan(
        experiment="delays",
        sequence=api.Sequence(231, stream=stream),
        ensemble=dict(
            law="GUE", num_majoranas=6, radius=6, energy_unit="E", precision="float64"
        ),
        measurements=dict(
            fields=("packed",),
            coordinate="raw",
            contacts=contacts,
            multipliers=(0.5, 1.0),
            energies=(-0.5, 0, 0.75),
        ),
    )


def estimate(run, observable="proper", **kwargs):
    if observable != "contrast":
        kwargs.setdefault("edges", [0.125, 0.5, 2.0, 8.0, 32.0])
    return api.estimate(
        run,
        statistic=dict(kind="delays", observable=observable, **kwargs),
        uncertainty="delete_draw",
    )


class Preparations(TestCase):
    def test_missing_negative_probability_blocks_only_affected_states(self):
        q = np.diag([-1e-16, 2.0])
        for state in (np.array([1.0, 1e-16]), np.array([1.0, 1.0]) / np.sqrt(2)):
            data = modes(q, incident=state)
            self.assertTrue(np.isnan(_incident_weights(data)).all())
            self.assertAlmostEqual(data["probabilities"].sum(), 1.0)
        available = modes(q, incident=[0.0, 1.0])
        np.testing.assert_allclose(_incident_weights(available), [np.nan, 1.0])

    def test_negative_evidence_is_not_a_physical_zero(self):
        q = np.diag([-1e-20, 0.0, 1.0])
        data = modes(q, transmission=[0.5, 0.5, 0.5])
        np.testing.assert_array_equal(data["negative"], [True, False, False])
        self.assertEqual(data["eigenvalues"][0], -1e-20)
        np.testing.assert_allclose(data["proper"], [np.nan, 0.0, 1.0])
        np.testing.assert_allclose(data["adjusted"], [np.nan, 0.0, 2.0])

    def test_small_transmission_split_survives_rotation(self):
        rotation = np.array([[1.0, -1.0], [1.0, 1.0]]) / np.sqrt(2)
        data = modes(
            2 * np.eye(2), transmission=[0.5, np.nextafter(0.5, 1.0)], basis=rotation
        )
        self.assertFalse(data["unique"].any())
        with self.assertRaises(ValueError):
            modes(np.diag([2.0, np.nextafter(2.0, 3.0)]), basis=rotation)

    def test_coherence_and_channel_modes(self):
        q = np.array([[2.0, 1j], [-1j, 2.0]])
        for incident, mean, p in (
            ([1.0, 0], 2.0, [0.5, 0.5]),
            (np.array([1.0, 1j]) / np.sqrt(2), 1.0, [1.0, 0.0]),
            (np.array([1.0, -1j]) / np.sqrt(2), 3.0, [0.0, 1.0]),
        ):
            data = modes(q, incident=incident)
            np.testing.assert_allclose(data["probabilities"], p, atol=1e-15)
            self.assertAlmostEqual(data["incident_mean"], mean)
            self.assertAlmostEqual(data["probabilities"] @ data["proper"], mean)

    def test_repeated_basis_quotients_are_diagnostic(self):
        q = 2 * np.eye(2)
        for basis, diagnostic in [
            (np.eye(2), [8.0, 2.0]),
            (np.array([[1, -1], [1, 1]]) / np.sqrt(2), [3.2, 3.2]),
        ]:
            data = modes(q, transmission=[0.25, 1], incident=[1, 0], basis=basis)
            np.testing.assert_allclose(data["probabilities"], [1.0, 0.0])
            np.testing.assert_allclose(data["diagnostic"], diagnostic)
            np.testing.assert_array_equal(data["basis"], basis)
            np.testing.assert_array_equal(data["adjustment_status"], [3, 3])
            self.assertFalse(data["unique"].any())
            self.assertTrue(np.isnan(data["adjusted"]).all())

    def test_scalar_restriction_and_distinct_split(self):
        q = np.diag([2.0, 2.0, 4.0])
        data = modes(q, transmission=[0.5, 0.5, 1.0])
        np.testing.assert_allclose(data["adjusted"], [4.0, 4.0, 4.0])
        np.testing.assert_array_equal(data["resolution"], [1, 1, 0])
        q[1, 1] = np.nextafter(2.0, 3.0)
        data = modes(q, transmission=[0.25, 0.5, 1.0])
        np.testing.assert_array_equal(data["resolution"], 0)
        self.assertTrue(data["unique"].all())
        self.assertGreater(data["adjusted"][1], 4.0)

    def test_unresolved_cluster_preserves_levels(self):
        data = modes(
            [[1.0, 1e-15], [1e-15, 1.0]], transmission=[0.25, 1.0], incident=[1, 0]
        )
        self.assertGreater(data["proper"][1], data["proper"][0])
        np.testing.assert_array_equal(data["resolution"], 2)
        self.assertFalse(data["unique"].any())
        self.assertAlmostEqual(data["probabilities"].sum(), 1.0)

    def test_channel_order_and_rotation(self):
        q = np.diag([2.0, 5.0])
        u = np.array([[1.0, -1.0], [1.0, 1.0]]) / np.sqrt(2)
        self.assertEqual(channel_contrast(pack(q), 0, 1), -3.0)
        self.assertEqual(channel_contrast(pack(q), 1, 0), 3.0)
        mixed = u.T @ q @ u
        self.assertEqual(channel_contrast(pack(mixed), 1, 0), 0.0)
        fixed = modes(q, incident=[1.0, 0.0])
        rotated = modes(mixed, incident=u.T @ [1.0, 0.0])
        np.testing.assert_allclose(
            fixed["probabilities"], rotated["probabilities"], atol=1e-29
        )

    def test_nonphysical_requests(self):
        for request in (
            dict(incident=[1, 1]),
            dict(incident=[1]),
            dict(basis=np.ones((2, 2))),
            dict(transmission=[1.1, 1.0]),
            dict(transmission=[-1.0, 1.0]),
            dict(transmission=[np.inf, 1.0]),
        ):
            with self.assertRaises(ValueError):
                modes(np.eye(2), **request)
        with self.assertRaises(ValueError):
            modes([[1, 2], [0, 1]])
        bad = modes(np.diag([2.0, 5.0]), transmission=[np.nan, 1.0])
        np.testing.assert_array_equal(bad["proper"], [2.0, 5.0])
        self.assertFalse(bad["unique"].any())


class SamplingErrors(TestCase):
    def test_zero_remaining_probability_is_not_a_draw(self):
        x = np.array([[np.nan, 3.0], [4.0, 5.0]])[:, None, None, :]
        weights = np.array([[1.0, 0.0], [1.0, 0.0]])[:, None, None, :]
        data = distribution(x, weights, np.array([1.0, 2.0, 4.0]), np.ones(x.shape[:-1]))
        np.testing.assert_array_equal(data["draw_retained"].ravel(), [0, 1])
        self.assertEqual(data["mean"].item(), 4.0)
        self.assertEqual(data["common_retained"].item(), 1)
        self.assertTrue(np.isnan(data["mean_se"]).all())

    def histogram(self, rows, reference=None, conditional=False):
        x = np.asarray(rows, float)[:, None, None, :]
        ref = (
            np.zeros(x.shape[:-1])
            if reference is None
            else np.asarray(reference, float)[:, None, None]
        )
        return distribution(
            x, np.ones_like(x), np.array([1.0, 2.0, 4.0]), ref, conditional=conditional
        )

    def test_zeros_edges_tails_and_densities(self):
        data = self.histogram([[0.0, 1.0, 2.0, 4.0, 20.0]] * 2)
        np.testing.assert_array_equal(data["counts"][0, 0], [2, 2, 4, 2])
        np.testing.assert_allclose(data["mass"][0, 0], [0.2, 0.2, 0.4, 0.2])
        np.testing.assert_array_equal(data["mass_se"], 0.0)
        np.testing.assert_allclose(data["density"][0, 0], [0.2, 0.2])
        np.testing.assert_allclose(
            data["log_density"][0, 0], np.array([0.2, 0.4]) / np.log(2)
        )
        self.assertEqual(data["mean"].item(), 5.4)
        self.assertEqual(data["mean_se"].item(), 0.0)

    def test_one_none_and_empty_bins(self):
        data = self.histogram([[np.nan, np.inf], [0.0, np.nan]])
        self.assertEqual(data["mean"].item(), 0.0)
        self.assertTrue(np.isnan(data["mean_se"]).all())
        self.assertTrue(np.isnan(data["mass_se"]).all())
        data = self.histogram([[np.inf, np.nan]])
        self.assertTrue(np.isnan(data["mean"]).all())
        self.assertTrue(np.isnan(data["mass"]).all())
        self.assertFalse(data["counts"].any())

    def test_ratio_uses_retained_counts_and_draw_deletions(self):
        data = self.histogram([[1.0, np.nan], [2.0, 3.0], [4.0, np.nan]])
        deleted = np.array([3.0, 2.5, 2.0])
        mass = np.array([1.0, 1 / 2, 2 / 3])
        self.assertEqual(data["mean"].item(), 2.5)
        self.assertAlmostEqual(
            data["mean_se"].item(),
            np.linalg.norm(deleted - deleted.mean()) * np.sqrt(2 / 3),
        )
        self.assertAlmostEqual(data["mass"][0, 0, 2], 3 / 4)
        self.assertAlmostEqual(
            data["mass_se"][0, 0, 2], np.linalg.norm(mass - mass.mean()) * np.sqrt(2 / 3)
        )

    def test_joint_and_conditional(self):
        data = self.histogram([[1.0], [2.0], [4.0]], [1.0, 2.0, 4.0])
        self.assertEqual(data["difference_se"].item(), 0.0)
        conditional = self.histogram([[1.0], [2.0], [4.0]], [1.0, 2.0, 4.0], True)
        self.assertAlmostEqual(
            conditional["difference_se"].item(), np.std([1, 2, 4], ddof=1) / np.sqrt(3)
        )
        self.assertAlmostEqual(
            conditional["reference_se"].item(), conditional["difference_se"].item()
        )

    def test_tiny_paired_change_after_rounded_contrasts(self):
        a = np.ones((4, 2, 1))
        b = np.full_like(a, 2.0**-64)
        b[0, 0, 0] *= 2
        b[1, 0, 0] = np.nan
        data = contrast(a, b, paired=(1, 0))
        np.testing.assert_array_equal(data["mean"], 1.0)
        self.assertEqual(data["paired_retained"].item(), 3)
        self.assertEqual(data["paired"].item(), 2.0**-64 / 3)
        self.assertAlmostEqual(data["paired_se"].item() / data["paired"].item(), 1.0)

    def test_large_identical_and_tiny_spread(self):
        for x in [np.finfo(float).max, 1e-300]:
            data = self.histogram([[x, x], [x, x]])
            self.assertEqual(data["mean"].item(), x)
            self.assertEqual(data["mean_se"].item(), 0.0)


class TimeCoordinates(TestCase):
    def test_tiny_intervals_across_and_inside_cubic_cells(self):
        def cdf(x):
            if x <= 0:
                return (3 * (x + 1) ** 2 - (x + 1) ** 3) / 8
            return (2 + 3 * x + 4 * x**2 - x**3) / 8

        interpolant = PchipInterpolator([-1, 0, 1], [0, 0.25, 1])
        times = [1, 7, 2**43, 2**52, 2**61]
        for center in (0.0, -0.375, 0.25, 2.0**-56):
            expected = []
            for time in times:
                z, half = Fraction(center), Fraction(1, 2 * time)
                expected.append(float(1 / (7 * (cdf(z + half) - cdf(z - half)))))
            mapped = unfold(
                times, energies=center, cdf=interpolant, support=(-1, 1), dimension=7
            )
            np.testing.assert_allclose(mapped, expected, rtol=2e-14)

    def test_flat_segment_with_a_rising_neighbor(self):
        cdf = PchipInterpolator([-1, 0, 1, 2], [0, 0.5, 0.5, 1])
        for center, time in [(0, 2**58), (0.125, np.nextafter(4.0, 0))]:
            span = Fraction(1, 2) / Fraction(time) - Fraction(center)
            expected = float(1 / (span**2 * (3 - span)))
            mapped = unfold(
                time, energies=[center, 0.5], cdf=cdf, support=(-1, 2), dimension=4
            )
            np.testing.assert_allclose(mapped, [expected, np.nan], rtol=2e-14)

        h = 2.1
        center = np.nextafter(h, 0)
        span = 2 * (h - center)
        p, q = 0.95, 0.05 / h
        tangent = 3 * (h + 1) / ((2 * h + 1) / p + (h + 2) / q)
        u = span / h
        mass = u**2 * ((3 - 2 * u) * 0.05 - (1 - u) * h * tangent)
        mapped = unfold(
            1 / span,
            energies=center,
            cdf=PchipInterpolator([-1, 0, h], [0, p, 1]),
            support=(-1, h),
            dimension=4,
        )
        np.testing.assert_allclose(mapped, 1 / (4 * mass), rtol=2e-14)

    def test_support_ties_and_opaque_subtraction(self):
        cdf = PchipInterpolator([-1, 0, 1], [0, 0.5, 1])
        options = dict(support=(-1, 1), dimension=4)
        for center in (0, 0.5, -0.5):
            time = 0.5 / (1 - abs(center))
            times = [np.nextafter(time, 0), time, 2.0**52]
            actual = unfold(times, energies=center, cdf=cdf, **options)
            np.testing.assert_array_equal(actual, [np.nan, time / 2, 2.0**51])
            opaque = unfold(times, energies=center, cdf=lambda x: cdf(x), **options)
            np.testing.assert_array_equal(opaque, [np.nan, time / 2, np.nan])
        for center in (-1, 1, 2.0**-64, -(2.0**-64)):
            time = 2**61 if abs(center) == 1 else 0.5
            self.assertTrue(np.isnan(unfold(time, energies=center, cdf=cdf, **options)))

    def test_multiple_knots_with_large_energy_origin(self):
        origin = 2.0**53
        grid = origin + np.arange(-16, 17, 4)
        cdf = PchipInterpolator(grid, np.linspace(0, 1, len(grid)))
        times = np.array([0.0625, 1 / 3, 1, 2.0**60])
        actual = unfold(
            times, energies=origin + 2, cdf=cdf, support=(grid[0], grid[-1]), dimension=8
        )
        np.testing.assert_allclose(actual, 4 * times, rtol=2e-14)


class StoredDelayAnalyses(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store = cls.enterClassContext(TemporaryDirectory())
        cls.frame = np.eye(4, 3) * [0.75, 1.0, 1.25]
        cls.parent = api.save(
            api.sample(request(cls.frame), indices=range(1, 11), workers=1),
            store=cls.store,
        )

    def test_physical_references_and_transmissions(self):
        plan = self.parent.plan
        h = heisenberg_time(plan, plan.energies)
        self.assertAlmostEqual(h[1], 2 * np.pi * 4 * 2 / (6 * np.pi))
        t = transmissions(plan, plan.energies, "semicircle")
        k = np.array([0.75, 1.0, 1.25]) ** 2 / 6
        np.testing.assert_allclose(t[1, 1], 4 * k / (1 + k) ** 2)
        data = estimate(self.parent, "adjusted", transmission="semicircle").values
        np.testing.assert_allclose(data["reference"], h / t.sum(axis=-1))
        proper = estimate(self.parent).values
        np.testing.assert_allclose(proper["reference"][0], h / 3)
        np.testing.assert_allclose(
            data["effective"], np.einsum("nmeja,mea->nmej", data["weights"], t)
        )

    def test_distinct_settings_for_equal_and_unequal_strengths(self):
        with patch("numpy.linalg.eigh", side_effect=AssertionError):
            data = estimate(
                self.parent, "adjusted", transmission=np.full((2, 3, 3), 0.5)
            ).values
        self.assertNotIn("weights", data)
        np.testing.assert_allclose(data["adjusted"], 2 * data["proper"])
        uniform = api.save(
            api.sample(request(np.eye(4, 3)), indices=[1], workers=1), store=self.store
        )
        T = np.broadcast_to([0.2, 0.4, 0.6], (2, 3, 3))
        unequal = estimate(uniform, "adjusted", transmission=T).values
        alternate = estimate(uniform, "adjusted", transmission=T, model="mean").values
        self.assertIn("weights", unequal)
        self.assertFalse(np.allclose(unequal["adjusted"], alternate["adjusted"]))

    def test_fresh_packed_contrast_and_incident_statistics(self):
        with (
            patch("numpy.linalg.eigh", side_effect=AssertionError),
            patch("numpy.linalg.eigvalsh", side_effect=AssertionError),
            patch("rmtpy.families.delay_statistics.unpack", side_effect=AssertionError),
            patch(
                "rmtpy.families.delay_statistics.heisenberg_time",
                side_effect=AssertionError,
            ),
        ):
            run = api.load(self.parent.id, store=self.store)
            result = estimate(run, "contrast", channels=(0, 2), paired=(1, 0))
            data = api.load(api.attach(run, result), store=self.store).values
        self.assertAlmostEqual(data["paired"][1], 0.22438102631713575)
        self.assertAlmostEqual(data["paired_se"][1], 0.3382289093414398)
        state = np.array([1.0, 1j, 0.0]) / np.sqrt(2)
        outcomes = estimate(run, "incident", incident=state)
        means = estimate(run, "incident_mean", incident=state)
        np.testing.assert_allclose(outcomes.values["mean"], means.values["mean"])
        self.assertFalse(np.array_equal(outcomes.values["mass"], means.values["mass"]))

    def test_paired_and_independent_streams(self):
        other = api.save(
            api.sample(request(self.frame, stream=1), indices=range(1, 6), workers=1),
            store=self.store,
        )
        first = estimate(self.parent, paired=(1, 0))
        second = estimate(other)
        repeated = compare(first, first, left=(1, 1), right=(0, 1))
        self.assertEqual(repeated["se"], first.values["paired_se"][1])
        standalone = compare(first, second, left=(1, 1), right=(0, 1))
        self.assertFalse(standalone["paired"])
        self.assertAlmostEqual(
            standalone["se"],
            np.hypot(first.values["mean_se"][1, 1], second.values["mean_se"][0, 1]),
        )

    def test_nonlinear_order_and_fitted_reference(self):
        t = np.full((2, 3, 3), 0.5)
        adjusted = estimate(
            self.parent, "adjusted", coordinate="ensemble", transmission=t
        ).values
        proper = estimate(self.parent, coordinate="ensemble").values
        self.assertGreater(
            np.nanmax(abs(adjusted["samples"] - 2 * proper["samples"])), 1e-4
        )
        fit = estimate(self.parent, coordinate="fit", degree=1)
        reopened = api.load(api.attach(self.parent, fit), store=self.store)
        np.testing.assert_array_equal(
            reopened.values["coefficients"], fit.values["coefficients"]
        )
        self.assertTrue(np.any(reopened.values["reference_se"] > 0))
        self.assertTrue(np.isnan(fit.values["samples"][0]).all())

    def test_spacing_input_is_joint_by_default(self):
        physical = estimate(self.parent)
        spacing = 2 * np.pi / (3 * physical.values["draw_mean"][:, 0, :])
        joint = estimate(self.parent, spacing=spacing)
        fixed = estimate(self.parent, spacing=spacing, conditional=True)
        self.assertLess(joint.values["difference_se"][0, 1], 1e-15)
        self.assertAlmostEqual(
            fixed.values["difference_se"][0, 1], physical.values["mean_se"][0, 1]
        )

    def test_adjusted_long_times_on_reopened_draws(self):
        t = 2.0**-55
        for coordinate, degree in (("ensemble", None), ("fit", 1)):
            with (
                patch("rmtpy.api.sample", side_effect=AssertionError),
                patch("rmtpy.families.delays.measure", side_effect=AssertionError),
            ):
                parent = api.load(self.parent.id, store=self.store)
                analysis = estimate(
                    parent,
                    "adjusted",
                    coordinate=coordinate,
                    degree=degree,
                    transmission=np.full((2, 3, 3), t),
                    paired=(1, 0),
                )
                result = api.load(api.attach(parent, analysis), store=self.store)
            data = result.values
            grid = data["cdf_grid"]
            energies = np.asarray(result.times)
            expected = np.full_like(data["samples"], np.nan)
            reference = np.full_like(data["draw_reference"], np.nan)
            for i, status in enumerate(result.details["map_status"]):
                if status != "ok":
                    continue
                pdf = data["cdf_weight"] * (data["coefficients"][i] @ data["cdf_basis"])
                cdf = PchipInterpolator(grid, cumulative_trapezoid(pdf, grid, initial=0))
                for source, target in (
                    (data["proper"][i] / t, expected[i]),
                    (data["physical_reference"][i, ..., None], reference[i, ..., None]),
                ):
                    h = 0.5 / source
                    z = energies[:, None]
                    self.assertLess(h.max(), np.min(abs(energies[:, None] - grid)))
                    density = (cdf(z - h, 1) + 4 * cdf(z, 1) + cdf(z + h, 1)) / 6
                    target[:] = source / (4 * density)
            np.testing.assert_allclose(data["samples"], expected, rtol=2e-12)
            np.testing.assert_allclose(data["draw_reference"], reference, rtol=2e-12)
            common = np.isfinite(expected).all(axis=(1, 2, 3))
            self.assertGreater(common.sum(), 1)
            delta = (expected[common, 1] - expected[common, 0]).mean(axis=-1)
            np.testing.assert_allclose(data["paired"], delta.mean(axis=0), rtol=2e-12)
            np.testing.assert_allclose(
                data["paired_se"],
                delta.std(axis=0, ddof=1) / np.sqrt(len(delta)),
                rtol=2e-12,
            )
            np.testing.assert_array_equal(data["mapping_failed"], ~np.isfinite(expected))

    def test_coordinate_and_payload_admission(self):
        for args in (
            dict(edges=[0, 1]),
            dict(edges=[2, 1]),
            dict(edges=[1, np.inf]),
            dict(edges=[1, 1]),
            dict(degree=2),
            dict(coordinate="fit"),
            dict(coordinate="fit", degree=999),
            dict(coordinate="fit", degree=True),
            dict(coordinate="raw", transmission="semicircle"),
        ):
            with self.assertRaises(ValueError):
                estimate(self.parent, **args)
        record = estimate(self.parent)
        for altered in (
            dict(unit="1"),
            dict(
                values=record.values | dict(counts=np.zeros_like(record.values["counts"]))
            ),
            dict(values=record.values | dict(valid=~record.values["valid"])),
        ):
            with self.assertRaises(ValueError):
                validate_result(replace(record, calculation_digest=None, **altered))

    def test_unsupported_basis_does_not_block_proper_delays(self):
        frame = self.frame.copy()
        frame[0, 1] += 0.5
        run = api.save(
            api.sample(request(frame), indices=[1], workers=1), store=self.store
        )
        with self.assertRaises(ValueError):
            estimate(run, "adjusted", transmission="semicircle")
        self.assertTrue(np.isfinite(estimate(run).values["proper"]).all())

    def test_affine_domain_and_zero(self):
        data = unfold(
            np.array([0.0, 0.1, 1.0, 4.0]),
            energies=0.0,
            cdf=lambda x: 0.5 + x / 4,
            support=(-2.0, 2.0),
            dimension=2,
        )
        np.testing.assert_allclose(data, [np.nan, np.nan, 2.0, 8.0])

    def test_fixed_singular_gap_and_unsupported_fit(self):
        p = api.plan(
            np.diag([0.0, 1.0]),
            "delays",
            sequence=api.Sequence(0),
            measurements=dict(
                fields=("packed",),
                coordinate="raw",
                multipliers=[1.0],
                energies=[-0.01, 0.0, 0.01],
                route="open",
                contacts=np.array([[0.0], [1.0]]),
            ),
        )
        run = api.save(api.sample(p, indices=[1], workers=1), store=self.store)
        for coordinate, degree in (("ensemble", None), ("fit", 1)):
            with self.assertRaises(ValueError):
                estimate(run, coordinate=coordinate, degree=degree)
        with self.assertRaises(ValueError):
            estimate(run, "adjusted", transmission="semicircle")
        result = estimate(run, spacing=0.5)
        data = result.values
        np.testing.assert_array_equal(data["retained"], [[1, 0, 1]])
        self.assertTrue(np.isnan(data["mean"][0, 1]))
        self.assertTrue(np.isnan(data["mass"][0, 1]).all())
        np.testing.assert_allclose(data["reference"], 4 * np.pi)
        for field in (
            "mean",
            "mean_se",
            "draw_mean",
            "mass",
            "density",
            "log_density",
            "difference",
        ):
            filled = np.nan_to_num(data[field], nan=0.8)
            changed = replace(
                result, values=data | {field: filled}, calculation_digest=None
            )
            with self.assertRaisesRegex(ValueError, "Unsupported delay value"):
                api.attach(run, changed)

    def test_unresolved_projector_mass_cannot_promote_leakage(self):
        plan = api.plan(
            np.diag([0.0, 1.0]),
            "delays",
            sequence=api.Sequence(0),
            measurements=dict(
                fields=("packed",),
                coordinate="raw",
                multipliers=[1.0],
                energies=[0.25, 0.5, 0.75],
                contacts=np.ones((2, 3)),
            ),
        )
        run = api.save(api.sample(plan, indices=[1], workers=1), store=self.store)
        state = np.array([1.0, -1.0, 0.0]) / np.sqrt(2)
        result = estimate(run, "incident", incident=state)
        data = api.load(api.attach(run, result), store=self.store).values
        np.testing.assert_allclose(data["probabilities"].sum(axis=-1), 1.0)
        self.assertTrue((data["resolution"] == 2).any())
        self.assertFalse(data["draw_retained"].any())
        self.assertFalse(data["counts"].any())
        self.assertTrue(np.isnan(data["mass"]).all())
        self.assertTrue(np.isnan(data["mean"]).all())
        np.testing.assert_allclose(data["incident_mean"], 0.0, atol=5e-14)

    def test_unfolding_cannot_promote_only_roundoff_scale_support(self):
        frame = np.eye(4, 2)
        frame[:, 1] = 0.0
        run = api.save(
            api.sample(request(frame), indices=[1], workers=1), store=self.store
        )
        state = [1e-10, 1.0]
        raw = estimate(run, "incident", incident=state).values
        mapped = estimate(run, "incident", incident=state, coordinate="ensemble").values
        self.assertTrue(np.all(raw["draw_retained"] == 2))
        self.assertTrue(np.all(raw["mean"] > 0))
        self.assertTrue(np.isnan(mapped["mean"]).all())
        self.assertFalse(mapped["draw_retained"].any())
        self.assertTrue(mapped["mapping_failed"].any())
