import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from rmtpy import api, multiplets, sampling, solves
from rmtpy.draws import matrix_fingerprint
from rmtpy.ensembles import GSE, Poisson
from rmtpy.families import resonances, spectra


def plan_for(model, contacts=None):
    settings = (
        dict(fields=("energies",))
        if contacts is None
        else dict(fields=("poles",), contacts=contacts, multipliers=[1.0])
    )
    return api.plan(
        model,
        "spectra" if contacts is None else "resonances",
        sequence=model.sequence,
        measurements=dict(coordinate="raw", **settings),
    )


def fixed(draw, h):
    return replace(draw, matrix=h.copy(order="F"), fingerprint=matrix_fingerprint(h))


class PhysicalMultiplets(unittest.TestCase):
    def setUp(self):
        self.model = GSE(num_majoranas=6, dtype="complex128", seed=716262)
        self.h = np.kron(np.eye(2), [[0.0, 0.5], [0.5, 0.0]]).astype(complex)

    def test_native_splits_remain_observations(self):
        for dtype in ("complex64", "complex128"):
            model = GSE(num_majoranas=6, dtype=dtype, seed=716261)
            plan = plan_for(model)
            draw = api.draw(model.sequence, index=2)
            h = draw.matrix.copy(order="F")
            raw = solves.eigensystem(h.copy(order="F"), vectors=False)
            row = spectra.measure(draw, plan=plan)
            multiplets.validate(row, plan.generation)
            np.testing.assert_array_equal(row.energies, raw.energies)
            center = h.trace(dtype=complex).real / 4
            radius = np.linalg.norm(h - center * np.eye(4)) / 2
            expected = np.repeat([center - radius, center + radius], 2)
            actual = multiplets.levels(row, plan.generation)
            np.testing.assert_allclose(actual, expected, atol=1e-15, rtol=2e-15)
            np.testing.assert_array_equal(actual[::2], actual[1::2])
            broken = row.evidence.copy()
            broken[-1] = 1.0
            with self.assertRaises(ValueError):
                multiplets.validate(replace(row, evidence=broken), plan.generation)

    def test_sub_ulp_roots_straddle_two_rounded_endpoints(self):
        model = GSE(num_majoranas=8, dtype="complex128", seed=619105)
        plan = plan_for(model)
        edge = 1.0
        for other, occupied in ((2.0, True), (0.0, False)):
            block = np.diag([-4.0, 1.0, other, 4.0])
            block[1, 2] = block[2, 1] = 2**-28
            h = np.kron(np.eye(2), block).astype(complex)
            draw = fixed(api.draw(model.sequence, index=1), h)
            row = spectra.measure(draw, plan=plan)
            self.assertIn(edge, row.evidence[:4])
            for closed in (True, False):
                window = dict(kind="hard", left=edge - 0.001, right=edge, closed=closed)
                values = multiplets.boundary_levels(row, plan.generation, window)
                self.assertEqual(
                    np.count_nonzero((values > edge - 0.001) & (values < edge)),
                    2 if occupied else 0,
                )

    def test_label_and_distance_cannot_establish_kramers_pairs(self):
        draw = api.draw(self.model.sequence, index=1)
        plan = plan_for(self.model)
        broken = self.h.copy()
        broken[0, 0] = 2**-49
        accidental = np.diag([0.0, 1.0, 2**-49, 1.0 + 2**-49]).astype(complex)
        for matrix in (broken, accidental, np.eye(4, dtype=complex)):
            row = spectra.measure(fixed(draw, matrix), plan=plan)
            self.assertTrue(row.valid)
            self.assertIsNone(multiplets.levels(row, plan.generation))
        a = np.nextafter(1.0, 2.0)
        exact = np.diag([1.0, a, 1.0, a]).astype(complex)
        row = spectra.measure(fixed(draw, exact), plan=plan)
        np.testing.assert_array_equal(
            multiplets.levels(row, plan.generation), [1.0, 1.0, a, a]
        )

    def test_uncertain_structure_withholds_windows_without_dropping_draws(self):
        h = self.h.copy()
        h[0, 0] = 2**-49

        def fixture(sequence, *, index, **kwargs):
            return fixed(api.draw(sequence, index=index, **kwargs), h)

        for contact, kind, reason in (
            (None, "power", "unresolved_multiplets"),
            (np.eye(4), "open_powers", "mixed_or_unresolved_multiplicity"),
        ):
            with patch.object(sampling, "draw", side_effect=fixture):
                data = api.sample(
                    plan_for(self.model, contact), indices=[1, 2, 3], workers=1
                )
            store = Path(self.enterContext(tempfile.TemporaryDirectory()))
            run = api.save(data, store=store)
            for window in (
                dict(kind="hard", left=-2.0, right=2.0, closed=True),
                dict(kind="gaussian", center=0.0, width=1.0),
            ):
                result = api.estimate(
                    run,
                    statistic=dict(kind=kind, times=[0.0], window=window),
                    uncertainty="delete_draw",
                )
                self.assertEqual(result.retained, 3)
                for key in (
                    "ordinary",
                    "ordinary_se",
                    "connected",
                    "connected_se",
                    "plugin",
                ):
                    self.assertTrue(
                        np.all(result.point_status(key) == reason),
                        result.point_status(key),
                    )

    def test_analytic_preserving_and_lifted_openings(self):
        d = np.sqrt(0.25 - 1 / 256)
        times = np.array([0.0, 0.37, 1.5, 3.75])
        broad = dict(kind="hard", left=-1.0, right=1.0, closed=True)
        for amplitudes, g, roots, widths in (
            ([0.5] * 4, 2, [-0.5, -0.5, 0.5, 0.5], [0.25] * 4),
            ([0.5, 0, 0.5, 0], 2, [-d, -d, d, d], [0.125] * 4),
            ([0.5, 0, 0, 0], 1, [-0.5, -d, d, 0.5], [0, 0.125, 0.125, 0]),
        ):
            plan = plan_for(self.model, np.diag(amplitudes))

            def fixture(sequence, *, index, **kwargs):
                return fixed(api.draw(sequence, index=index, **kwargs), self.h)

            with patch.object(sampling, "draw", side_effect=fixture):
                data = api.sample(plan, indices=[1, 2], workers=1)
            store = Path(self.enterContext(tempfile.TemporaryDirectory()))
            run = api.save(data, store=store)
            solution = resonances.opening(run.rows[0], 0)
            self.assertEqual(solution.multiplicity, g)
            np.testing.assert_allclose(solution.centers, roots, atol=1e-15)
            np.testing.assert_allclose(solution.physical_widths, widths, atol=1e-15)
            np.testing.assert_allclose(
                solution.gaps(), np.diff(np.unique(roots)), atol=1e-15
            )
            if g == 2:
                np.testing.assert_array_equal(
                    solution.centers[::2], solution.centers[1::2]
                )
                np.testing.assert_array_equal(
                    solution.physical_widths[::2], solution.physical_widths[1::2]
                )
            for window in (None, broad):
                result = api.estimate(
                    run,
                    statistic=dict(kind="open_powers", times=times, window=window),
                    uncertainty="delete_draw",
                )
                divisor = g if window is not None else 1
                for mode, damping in enumerate((np.zeros(4), np.array(widths))):
                    z = np.exp(
                        np.outer(-1j * np.array(roots) - damping / 2, times / divisor)
                    )
                    expected = abs(z.sum(axis=0)) ** 2 / (16 * divisor)
                    np.testing.assert_allclose(
                        result.values["ordinary"][0, mode],
                        expected,
                        atol=2e-15,
                        rtol=2e-14,
                    )

    def test_paired_poisson_assigned_levels_and_projectors(self):
        model = Poisson(
            num_majoranas=8, dtype="complex128", seed=716264, eigvec_ensemble_flag="GSE"
        )
        draw = api.draw(model.sequence, index=3, frame=True)
        contact = np.eye(8) * 0.5
        row = resonances.measure(draw, plan=plan_for(model, contact))
        sol = resonances.opening(row, 0)
        self.assertEqual(sol.multiplicity, 2)
        np.testing.assert_array_equal(sol.centers, draw.levels)
        np.testing.assert_array_equal(sol.physical_widths, np.full(8, 0.25))
        contact = np.diag(np.arange(1, 9) / 8)
        row = resonances.measure(draw, plan=plan_for(model, contact))
        sol = resonances.opening(row, 0)
        self.assertEqual(sol.multiplicity, 1)
        frame = np.linalg.eigh(draw.matrix)[1]
        h = (frame * draw.levels) @ frame.conj().T
        expected = np.sort_complex(np.linalg.eigvals(h - 0.5j * contact @ contact.T))
        np.testing.assert_allclose(sol.poles, expected, atol=3e-14, rtol=3e-14)
        np.testing.assert_array_equal(sol.centers, sol.poles.real)
