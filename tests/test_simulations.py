import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from rmtpy import api
from tests import delay_views as delay
from tests.resonance_support import estimate, saved
from tests.scattering_support import mock_references
from tests.support import (
    build_compound,
)
from tests.test_transmission_measurement import experiment


class SimulationWorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(mock_references())

    def test_every_family_runs_with_real_goe_and_syk_sources(self) -> None:
        from rmtpy import api
        from rmtpy.ensembles import GOE, SYK

        for source in (
            GOE(num_majoranas=8, seed=123),
            SYK(num_majoranas=8, q=4, seed=123),
        ):
            draws = []
            for family_name, measurements in (
                (
                    "delays",
                    dict(
                        fields=("packed",),
                        contacts=np.eye(8, 2),
                        energies=[-0.25, 0.25],
                        multipliers=[1.0],
                    ),
                ),
                (
                    "resonances",
                    dict(fields=("poles",), contacts=np.eye(8, 2), multipliers=(1.0,)),
                ),
                ("spectra", dict(fields=("energies",))),
                (
                    "transmission",
                    dict(
                        fields=("amplitudes",),
                        contacts=np.eye(8, 2),
                        multipliers=(1.0,),
                        energies=(0.0,),
                    ),
                ),
                (
                    "widths",
                    dict(
                        fields=("energies", "intensity"),
                        contacts=np.eye(8, 2),
                        states=(0, 1),
                        channels=(0, 1),
                        multipliers=(1.0,),
                        totals=True,
                    ),
                ),
                (
                    "states",
                    dict(fields=("energies", "populations"), initial=1, times=(0.0, 1.0)),
                ),
            ):
                spec = api.plan(
                    source,
                    family_name,
                    sequence=source.sequence,
                    measurements=dict(coordinate="raw", **measurements),
                )
                sample = api.sample(spec, indices=[1, 2, 3], workers=1)
                self.assertEqual(spec.sequence, source.sequence)
                self.assertEqual([row.index for row in sample.rows], [1, 2, 3])
                self.assertTrue(sample.valid.all())
                draws.append([row.fingerprint for row in sample.rows])
            self.assertEqual(draws[0], draws[1])
            self.assertEqual(draws[0], draws[2])
            self.assertEqual(draws[0], draws[3])
            self.assertEqual(draws[0], draws[4])
            self.assertEqual(len(set(draws[0])), 3)
            self.assertEqual(draws[0], draws[5])

    def test_lifecycle_rejects_unexecuted_and_failed_workflows(self) -> None:
        spec = delay.plan()
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(TypeError):
                api.save(spec, store=root)
            with (
                patch(
                    "rmtpy.families.delays.measure",
                    side_effect=RuntimeError("measurement"),
                ),
                self.assertRaises(RuntimeError),
            ):
                api.sample(spec, indices=[1], workers=1)
            self.assertFalse(list(Path(root).iterdir()))
            sample = api.sample(spec, indices=[1], workers=1)
            with self.assertRaises((TypeError, ValueError)):
                delay.estimate(sample)

    def test_degree_zero_and_window_fractions_control_buffers(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as root:
            run = saved(root)
            for fraction in (0.2, 0.0, -0.1, np.nan, np.inf):
                window = dict(
                    kind="gaussian", center=0.0, width=fraction * run.plan.dimension
                )
                if fraction == 0.2:
                    view = estimate(run, "open_powers", times=[0.0, 1.0], window=window)
                    self.assertEqual(view.details["window"], window)
                    self.assertIsNone(view.details["openings"][0]["degree"])
                else:
                    with self.assertRaises(ValueError):
                        estimate(run, "open_powers", times=[0.0, 1.0], window=window)

    def test_selection_and_energy_validation_preserve_input_ownership(self) -> None:
        compound = build_compound()

        def select(states, channels):
            return api.plan(
                compound.ensemble,
                "widths",
                sequence=compound.ensemble.sequence,
                measurements=dict(
                    fields=("energies", "intensity"),
                    coordinate="raw",
                    contacts=compound,
                    states=states,
                    channels=channels,
                    multipliers=(1.0,),
                    totals=False,
                ),
            )

        for states, channels in (
            ((), (0,)),
            ((0, 0), (0,)),
            ((0,), (0, 0)),
            ((2,), (0,)),
            ((0,), (2,)),
        ):
            with (
                self.subTest(states=states, channels=channels),
                self.assertRaises(ValueError),
            ):
                select(states, channels)
        states = [1, 0]
        selected = select(states, [0])
        states.clear()
        self.assertEqual(selected.states, (1, 0))
        self.assertEqual(selected.channels, (0,))
        for indices in ((0, 0), (-1,), (2,), True, 0.5, (0, 1.0)):
            with (
                self.subTest(channel_indices=indices),
                self.assertRaises((ValueError, TypeError)),
            ):
                experiment(compound.ensemble, compound, columns=indices)
        columns = np.array([1, 0])
        ordered = experiment(compound.ensemble, compound, columns=columns)
        columns.fill(0)
        self.assertEqual(ordered.columns, (1, 0))
        with self.assertRaises(ValueError):
            experiment(compound.ensemble, compound, energies=())
        with self.assertRaises(ValueError):
            api.sample(ordered, indices=[], workers=1)
        energies = np.array([-0.25, 0.25])
        delays = delay.plan(
            source=compound.ensemble, contacts=compound, energies=energies
        )
        energies[0] = -1.0
        np.testing.assert_array_equal(delays.energies, [-0.25, 0.25])
        repeated = delay.plan(energies=[0.1, 0.1])
        sampled = api.sample(repeated, indices=[1], workers=1)
        np.testing.assert_array_equal(sampled.packed[:, :, 0], sampled.packed[:, :, 1])
        for invalid in ((), ((0.1, 0.2),), (np.nan,), (np.inf,)):
            with self.subTest(energies=invalid), self.assertRaises(ValueError):
                delay.plan(energies=invalid)
        with self.assertRaises(ValueError):
            api.sample(delays, indices=[], workers=1)

    def test_malformed_scattering_stream_fails_execution(self) -> None:
        compound = build_compound()
        plan = experiment(compound.ensemble, compound, columns=(0,))
        matrices = np.zeros((1, 1, 1), complex)
        with (
            patch("rmtpy.solves.amplitudes", return_value=matrices),
            self.assertRaisesRegex(ValueError, "Malformed"),
        ):
            api.sample(plan, indices=(1,), workers=1)
