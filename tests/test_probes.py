import json
import tempfile
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from rmtpy import api, contacts, probes, sampling
from rmtpy.compounds import PoissonCompoundEnsemble
from rmtpy.ensembles import GOE, GUE, Poisson
from rmtpy.plans import generation_for
from rmtpy.theory import placement, transmission_closure
from rmtpy.theory.transmission import PreparedTransmission


def paired():
    e = Poisson(
        num_majoranas=8,
        eigvec_ensemble_flag="GSE",
        seed=3,
        max_spectral_polynomial_degree=0,
    )
    return PoissonCompoundEnsemble(
        ensemble=e,
        num_open_channels=2,
        couplings=np.sqrt(e.spectral_radius * np.array([0.25, 0.25])),
        symmetry_preserving_contacts=True,
    )


def plan(source, opening, **options):
    fields = dict(
        fields=("amplitudes",),
        coordinate="raw",
        multipliers=(1.0,),
        contacts=opening,
        gaps=(0.0, 0.5, 1.0),
        pairs=((0, 1, 0, 1),),
    )
    return api.plan(
        source, "correlations", sequence=source.sequence, measurements=fields | options
    )


GROUPED_FAILURE = "controlled poisson-groups failure"


def fail_grouped(solver, *, energies, channel_indices=None):
    assert solver.algebra.backend == "poisson-groups"
    np.testing.assert_array_equal(energies, [0.0])
    raise RuntimeError(GROUPED_FAILURE)


def check_center(p, *, forced):
    probes.validate(p)
    b = p.binding
    (trace,) = b["solvers"]
    assert b["law"] == "self_consistent" and b["units"] == "width"
    assert b["spacing"] == 2 and b["shift"] == b["center"] == 0
    assert trace["requested"] == "poisson-groups"
    assert trace["model"] == "ensemble-transmission-v5"
    eta = trace["validation"]["eta"]
    assert 0 < eta <= 1.0e-9
    if forced:
        assert trace["failure"] == GROUPED_FAILURE
    if trace["failure"]:
        assert trace["effective"] == "diagonal"
        stages = trace["stages"]
        assert len(stages) >= 2 and stages[-1]["eta"] == eta
        assert stages[0]["eta"] > eta
    else:
        assert trace["effective"] == "poisson-groups" and not trace["stages"]

    lo, hi = 0.0, 1.0
    for _ in range(70):
        z = (lo + hi) / 2
        g = np.arctan2(1.0, z)
        d = eta - z + 1 / g - g / 27
        u, v = (2 / (a + np.sqrt(a * a + 4 / 27)) for a in (d + 0.125, d))
        if (u + 3 * v) / 4 > g:
            hi = z
        else:
            lo = z
    assert abs((u + 3 * v) / 4 - g) < 1.0e-14
    t = 1 - (1 - u / 4) ** 2
    width = 2 * t / np.pi
    gaps = np.array([[0.0, width / 2, width]])
    for actual, expected in (
        (b["T"], [[t, t]]),
        (b["width"], [width]),
        (b["gaps"], gaps),
        (b["energies"], np.stack([-gaps / 2, gaps / 2], axis=-1)),
    ):
        np.testing.assert_allclose(actual, expected, atol=2.0e-13, rtol=0)
    return trace


class PlacementTests(unittest.TestCase):
    def test_natural_grouped_center_and_bound_energies(self):
        compound = paired()
        with patch.object(sampling, "draw", side_effect=AssertionError) as draw:
            try:
                direct = PreparedTransmission(compound).predict(energies=np.array([0.0]))
            except RuntimeError as error:
                self.assertTrue(str(error))
                direct = None
            p = plan(compound.ensemble, compound)
            trace = check_center(p, forced=False)
            if direct is not None:
                self.assertEqual(direct.backend, trace["requested"])
                np.testing.assert_allclose(
                    direct.transmission_coefficients.T,
                    p.binding["T"],
                    rtol=0,
                    atol=2.0e-13,
                )
            draw.assert_not_called()

    def test_grouped_failure_and_verified_full_continuation(self):
        compound = paired()
        with (
            patch.object(PreparedTransmission, "predict", fail_grouped),
            patch.object(sampling, "draw", side_effect=AssertionError) as draw,
        ):
            p = plan(compound.ensemble, compound)
            draw.assert_not_called()
        with patch.object(placement, "solve", side_effect=AssertionError):
            check_center(p, forced=True)
            b = p.binding
            b["solvers"][0]["stages"][-1]["residual"] = 0.05
            with self.assertRaises(ValueError):
                probes.validate(replace(p, probe_record=json.dumps(b)))

    def test_full_and_grouped_agree_on_overlap(self):
        c = paired()
        for e, w in (
            (c.ensemble, c),
            (GOE(num_majoranas=8, seed=3), np.eye(8, 2) * [0.7, 1.2]),
        ):
            for center in (-0.2, 0.7):
                with self.subTest(ensemble=e.initialism, center=center):
                    g = generation_for(e)
                    frame = contacts.prepare(w, ensemble=g)
                    args = (g, frame, 0.75, center, "self_consistent")
                    fast = placement.solve(*args)
                    self.assertIsNone(fast[3]["failure"])
                    with patch.object(
                        PreparedTransmission,
                        "predict",
                        side_effect=RuntimeError("force full"),
                    ):
                        full = placement.solve(*args)
                    for a, b in zip(fast[:2], full[:2], strict=True):
                        np.testing.assert_allclose(a, b, atol=2e-10, rtol=0)
                    self.assertEqual(fast[2][1], full[2][1])

    def test_spurious_success_and_unphysical_branch_fail_before_draws(self):
        compound = paired()
        original = transmission_closure._ClosureSolver.continue_solve
        for failure in ("branch", "residual", "normalization", "unavailable"):
            seen = []

            def corrupt(self, *args, mode=failure, seen=seen, **kwargs):
                vector, error = original(self, *args, **kwargs)
                if self.algebra.backend == "diagonal":
                    seen.append(mode)
                    vector = vector.copy()
                    if mode == "branch":
                        vector[-1] = vector[-1].conjugate()
                    elif mode == "residual":
                        vector[0] += 0.01
                    elif mode == "normalization":
                        vector[-1] *= 1.5
                    else:
                        raise RuntimeError("unavailable")
                    return vector, 0.0
                return vector, error

            with (
                self.subTest(failure=failure),
                patch.object(PreparedTransmission, "predict", fail_grouped),
                patch.object(
                    transmission_closure._ClosureSolver, "continue_solve", corrupt
                ),
                patch("rmtpy.draws.draw", side_effect=AssertionError),
                patch.object(sampling, "draw", side_effect=AssertionError) as draw,
            ):
                with self.assertRaises(RuntimeError) as raised:
                    plan(compound.ensemble, compound)
                self.assertIn(GROUPED_FAILURE, str(raised.exception))
                self.assertIn("Full solve", str(raised.exception))
                self.assertTrue(seen)
                draw.assert_not_called()

    def test_independent_physical_and_spacing_order(self):
        c = paired()
        x = (1.0, -0.25, 0.0, 1.0, -1.0)
        with patch.object(placement, "solve", side_effect=AssertionError) as solve:
            fixed = plan(c.ensemble, c, units="energy", gaps=x, center=0.2, loss=0.6)
            p = plan(c.ensemble, c, units="spacing", gaps=x, center=0.2, loss=0.6)
            solve.assert_not_called()
        for value, scale in ((fixed, 1.0), (p, 2.0)):
            b = value.binding
            np.testing.assert_array_equal(b["gaps"], [np.multiply(scale, x)])
            z = np.asarray(value.requests)[:, 1].reshape(-1, 2)
            np.testing.assert_allclose(z[:, 1] - z[:, 0], np.multiply(scale, x))
            np.testing.assert_allclose(z.mean(1), 0.2 + 0.6j * 2 / (4 * np.pi))
            self.assertEqual(len(value.probes), 5)
            self.assertIsNone(b["T"])

    def test_support_precision_and_scales(self):
        e = GUE(num_majoranas=6, seed=231)
        w = np.eye(4, 3) * [0.75, 1.0, 1.25]
        p = plan(e, w, multipliers=(0.5, 1.0), law="optical")
        np.testing.assert_allclose(
            p.binding["width"], [0.17724717676540197, 0.5471093337273437], rtol=1e-14
        )
        self.assertIsNone(
            plan(e, w, units="energy", center=e.spectral_radius).binding["spacing"]
        )
        for options in (
            dict(center=1.0, gaps=(1.0e-22,)),
            dict(gaps=(5.0e-324,)),
            dict(center=e.spectral_radius),
            dict(gaps=(1000.0,)),
            dict(multipliers=(0.0,)),
            dict(loss=-0.5),
            dict(loss=5.0e-324),
            dict(gaps=(np.inf,)),
            dict(units="spacing", center=e.spectral_radius),
            dict(units="energy", law="optical"),
            dict(units="energy", gaps=(2**53 + 1,)),
            dict(center=np.nan),
            dict(center=1.0, units="energy", gaps=(1.0, np.nextafter(1.0, 2.0))),
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                plan(e, w, **options)

    def test_frozen_grid_and_signed_theory(self):
        e = GUE(num_majoranas=6, seed=231)
        w = np.eye(4, 2) * [0.75, 1.25]
        pairs = ((0, 0, 1, 1), (1, 1, 0, 0))
        p = plan(e, w, law="optical", center=0.5, pairs=pairs)
        with tempfile.TemporaryDirectory() as directory:
            run = api.save(api.sample(p, indices=[1, 2], workers=1), store=directory)
            pred = api.predict(
                run,
                model=dict(
                    law="self_consistent",
                    branch="GUE",
                    gaps=(0.0, 0.5, 1.0, -0.5, 0.5, 400.0),
                ),
                reference=None,
            )
            values = api.load(api.attach(run, pred), store=directory).values
            np.testing.assert_array_equal(
                values["energies"][:, :3], p.binding["energies"]
            )
            np.testing.assert_array_equal(
                values["normal"][:, 3], values["normal"][:, 1, ::-1].conj()
            )
            np.testing.assert_array_equal(values["normal"][:, 4], values["normal"][:, 1])
            self.assertTrue(values["valid"][:, :5].all())
            self.assertFalse(values["valid"][:, 5].any())
            self.assertGreater(abs(values["width"][0] - p.binding["width"][0]), 1.0e-4)
