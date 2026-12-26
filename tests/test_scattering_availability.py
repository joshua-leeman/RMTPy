from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from matplotlib.figure import Figure
from numpy.testing import assert_allclose, assert_array_equal

from rmtpy import api, solves
from rmtpy.draws import matrix_fingerprint
from rmtpy.ensembles import GOE, GUE, Poisson
from rmtpy.families import transmission
from tests.test_transmission_measurement import direct, experiment, prescribed


class ScatteringAvailability(TestCase):
    def test_reopened_whole_draw_transmission_includes_both_outliers(self):
        model = GOE(num_majoranas=16, seed=652141, dtype="complex128")
        plan = experiment(
            model, np.eye(128, 2), energies=(-0.45,), multipliers=(0.25,), columns=(0, 1)
        )
        sample = api.sample(plan, indices=range(1, 17), workers=1)
        root = Path(self.enterContext(TemporaryDirectory()))
        run = api.load(api.save(sample, store=root).id, store=root)
        estimate = api.estimate(
            run, statistic={"kind": "transmission"}, uncertainty="delete_draw"
        )
        saved = api.load(api.attach(run, estimate), store=root)
        assert_array_equal(saved.values["retained"], [[16]])
        self.assertAlmostEqual(
            saved.values["T"][0, 0, 0, 0], 0.24247091641365467, delta=1e-10
        )
        self.assertAlmostEqual(
            saved.values["T_se"][0, 0, 0, 0], 0.24203426400025, delta=1e-10
        )
        for index, expected in [
            (8, 0.9987709635503842 + 0.026318513541768947j),
            (15, -0.9373460403400773 - 0.21010939037826362j),
        ]:
            self.assertAlmostEqual(
                run.rows[index - 1].amplitudes[0, 0, 0], expected, delta=2e-10
            )
        axis = Figure().subplots()
        api.plot(saved, axes=axis, predictions=())
        self.assertIn("16/16 draws", axis.get_title())
        forged = replace(
            estimate,
            details=estimate.details | dict(reference_attempted=14),
            calculation_digest=None,
        )
        with self.assertRaises(ValueError):
            api.attach(run, forged)

    def test_spectator_and_true_singular_gap(self):
        for dtype in ("complex128", "complex64"):
            model = GOE(num_majoranas=16, seed=839, dtype=dtype)
            plan = experiment(
                model,
                np.eye(128, 2),
                energies=(0.0,),
                multipliers=(1.0, -1.0),
                columns=(0, 1),
            )
            for h in (1.0, 1 / 16, 1 / 64, 0.0):
                H = np.diag([1.0, -1.0, h] + [16.0] * 125)
                with (
                    self.subTest(dtype=dtype, h=h),
                    patch.object(solves, "exact_response", side_effect=AssertionError),
                ):
                    row = transmission.measure(prescribed(plan, H), plan=plan)
                    transmission.validate(row, plan)
                    if h:
                        assert_allclose(
                            row.amplitudes[:, 0],
                            [[0.6 + 0.8j, 0.6 - 0.8j, 0.0, 0.0]] * 2,
                            rtol=0,
                            atol=1e-13,
                        )
                    else:
                        self.assertTrue(np.isnan(row.amplitudes).all())
                        self.assertTrue(row.evidence[..., 0].all())

    def test_two_channel_geometry_and_bound_integrity(self):
        model = GUE(num_majoranas=14, seed=123, dtype="complex128")
        W = np.eye(64, 2)
        plan = experiment(
            model,
            W,
            energies=(-1.0, 1.0, 1.0),
            multipliers=(1.0,),
            columns=(0, 1),
            tile=1,
        )
        draw = api.draw(plan.sequence, index=2)
        with patch.object(
            transmission, "_closed_enclosure", wraps=transmission._closed_enclosure
        ) as enclosure:
            row = transmission.measure(draw, plan=plan)
        self.assertLessEqual(enclosure.call_count, 1)
        transmission.validate(row, plan)
        expected = direct(draw.matrix, W, 1.0, 1.0)
        assert_allclose(
            row.amplitudes[0, 1],
            [expected[a, b] for a, b in plan.slots],
            rtol=0,
            atol=2e-10,
        )
        assert_array_equal(row.amplitudes[0, 1], row.amplitudes[0, 2])
        for field, value in (
            ("amplitude_error", 0.0),
            ("physical_residual_bound", np.nan),
            ("closed_distance_lower", -1.0),
            ("response_scale", np.inf),
        ):
            forged = row.evidence.copy()
            forged[0, 1:, transmission.EVIDENCE.index(field)] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                transmission.validate(replace(row, evidence=forged), plan)

    def test_detuned_frame_uses_the_physical_levels(self):
        model = Poisson(
            num_majoranas=12, dtype="complex128", seed=393733, eigvec_ensemble_flag="GOE"
        )
        draw = api.draw(model.sequence, index=3, frame=True)
        energy = float(draw.levels[15]) + 2**-36
        plan = experiment(
            model,
            np.eye(32, 2),
            energies=(energy,),
            multipliers=(2**-25, 0.5, 1.0, 2.0, 3.0),
            columns=(0, 1),
        )
        row = transmission.measure(draw, plan=plan)
        transmission.validate(row, plan)
        self.assertTrue(np.isfinite(row.amplitudes).all())
        W = np.linalg.eigh(draw.matrix)[1][:2].conj().T * plan.multipliers[0]
        reaction = W.conj().T @ (W / (energy - draw.levels)[:, None])
        expected = 2 * np.linalg.inv(np.eye(2) + 0.5j * reaction) - np.eye(2)
        assert_allclose(
            row.amplitudes[0, 0],
            [expected[a, b] for a, b in plan.slots],
            rtol=0,
            atol=1e-13,
        )
        self.assertEqual(row.frame_fingerprint, draw.frame_fingerprint)
        self.assertTrue(np.isinf(transmission._channel_error(0.125, 1.0, 1.0, 1.0, 0.0)))

    def test_paired_pole_checks_coupling_and_preserves_a_dark_level(self):
        model = Poisson(
            num_majoranas=12, dtype="complex128", seed=393733, eigvec_ensemble_flag="GOE"
        )
        draw = api.draw(model.sequence, index=3, frame=True)
        energy = float(draw.levels[6])
        plan = experiment(
            model,
            np.eye(32, 2),
            energies=(energy,),
            multipliers=(2**-25, -1.0),
            columns=(0, 1),
        )
        row = transmission.measure(draw, plan=plan)
        transmission.validate(row, plan)
        W = np.linalg.eigh(draw.matrix)[1][:2].T
        q = np.array([-W[6, 1], W[6, 0]])
        other = draw.levels != energy
        background = np.sum((W[other] @ q) ** 2 / (energy - draw.levels[other]))
        for i, m in enumerate(plan.multipliers):
            expected = 2 * np.outer(q, q) / (q @ q + 0.5j * m**2 * background) - np.eye(2)
            assert_allclose(
                row.amplitudes[i, 0],
                [expected[a, b] for a, b in plan.slots],
                rtol=0,
                atol=1e-12,
            )
        forged = row.evidence.copy()
        forged[0, 0, transmission.EVIDENCE.index("pole_coupling_lower")] = 0
        with self.assertRaises(ValueError):
            transmission.validate(replace(row, evidence=forged), plan)
        frame = np.diag(np.linspace(-1.0, 1.0, 32)).astype(draw.matrix.dtype, order="F")
        dark = replace(draw, matrix=frame, frame_fingerprint=matrix_fingerprint(frame))
        missing = transmission.measure(dark, plan=plan)
        transmission.validate(missing, plan)
        self.assertTrue(np.isnan(missing.amplitudes).all())

    def test_forged_enhancement_contrast_cannot_change_support(self):
        model = GOE(num_majoranas=12, seed=811, dtype="complex128")
        plan = api.plan(
            model,
            "enhancement",
            sequence=model.sequence,
            measurements=dict(
                fields=("amplitudes",),
                coordinate="raw",
                contacts=np.eye(32, 2),
                multipliers=(0.25, 0.5),
                center=-0.45,
                directions=((0, 1), (1, 0)),
            ),
        )
        root = Path(self.enterContext(TemporaryDirectory()))
        run = api.save(api.sample(plan, indices=range(1, 7), workers=1), store=root)
        result = api.estimate(
            run,
            statistic=dict(kind="enhancement", groups=3, contrast=(0, 1)),
            uncertainty="delete_group",
        )
        api.load(api.attach(run, result), store=root)
        for k in ("difference_available", "difference_zero_denominator"):
            forged = replace(
                result,
                values=result.values | {k: ~result.values[k]},
                calculation_digest=None,
            )
            with self.subTest(field=k), self.assertRaises(ValueError):
                api.attach(run, forged)
        for k, bad in (("contrast", (1, 0)), ("reference_multipliers", (0.5, 0.25))):
            forged = replace(
                result, details=result.details | {k: bad}, calculation_digest=None
            )
            with self.subTest(field=k), self.assertRaises(ValueError):
                api.attach(run, forged)
