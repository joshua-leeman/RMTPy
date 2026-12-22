import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import attrs
import numpy as np

from rmtpy import api
from rmtpy.simulations import (
    TransmissionCoefficientsSimulation,
)
from rmtpy.simulations.enums import ExecutionState
from rmtpy.simulations.resonance_statistics import ResonanceStatisticsSimulation
from rmtpy.simulations.time_delay_statistics import TimeDelayStatisticsSimulation
from tests.scattering_support import mock_references
from tests.support import (
    FAMILIES,
    as_energy_argument,
    build_compound,
    build_simulation,
    fake_scattering_stream,
    simulation_ensemble,
)


class SimulationWorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(mock_references())
        self.enterContext(
            patch(
                "rmtpy.simulations.transmission_coefficients.transmission_coefficients_simulation.NUM_THEORY_POINTS",
                5,
            )
        )

    def test_every_family_runs_with_real_goe_and_syk_sources(self) -> None:
        from rmtpy import api
        from rmtpy.ensembles import GOE, SYK

        for source in (
            GOE(num_majoranas=8, seed=123),
            SYK(num_majoranas=8, q=4, seed=123),
        ):
            draws = []
            for experiment, measurements in (
                ("spectra", dict(fields=("energies",))),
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
                    experiment,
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
            self.assertEqual(len(set(draws[0])), 3)
        for family in FAMILIES:
            for source in ("GOE", "SYK"):
                with self.subTest(family=family, source=source):
                    simulation = build_simulation(family, source=source)
                    ensemble = simulation_ensemble(simulation)
                    sequence = deepcopy(ensemble.sequence)
                    self.assertEqual(simulation.execution_state, ExecutionState.NEW)
                    simulation.execute()
                    self.assertEqual(simulation.execution_state, ExecutionState.COMPLETE)
                    self.assertEqual(ensemble.sequence, sequence)
                    (record,) = simulation.manifest.rng["sequences"]
                    self.assertEqual(record["seed"], sequence.master_seed)
                    self.assertEqual(record["stream"], sequence.stream)
                    self.assertEqual(
                        [draw["index"] for draw in record["draws"]], [1, 2, 3]
                    )
                    self.assertEqual(
                        len({draw["fingerprint"] for draw in record["draws"]}), 3
                    )
                    self.assertTrue(all(data.realizs == 3 for data in simulation))
                    if isinstance(
                        simulation,
                        (
                            ResonanceStatisticsSimulation,
                            TimeDelayStatisticsSimulation,
                        ),
                    ):
                        self.assertEqual(
                            tuple(
                                buffers.polynomial_degree
                                for buffers in (
                                    simulation.results[1.0]
                                    if isinstance(
                                        simulation, TimeDelayStatisticsSimulation
                                    )
                                    else simulation
                                ).var_unfolded_buffers
                            ),
                            (1, 2),
                        )
                        self.assertEqual(
                            {data.unfolding for data in simulation},
                            {"raw", "weight", "variate"},
                        )
                    with self.assertRaises(RuntimeError):
                        simulation.execute()

    def test_lifecycle_rejects_unexecuted_and_failed_workflows(self) -> None:
        for family in FAMILIES:
            with self.subTest(family=family):
                simulation = build_simulation(family, max_degree=0)
                with self.assertRaises(RuntimeError):
                    _ = simulation.save()
                with self.assertRaises(RuntimeError):
                    simulation.plot(Path("unused"))
                with (
                    patch.object(
                        type(simulation),
                        "_execute",
                        side_effect=RuntimeError("sampling failed"),
                    ),
                    self.assertRaises(RuntimeError),
                ):
                    simulation.execute()
                self.assertEqual(simulation.execution_state, ExecutionState.FAILED)
                for action in (
                    simulation.execute,
                    simulation.save,
                    lambda current=simulation: current.plot(Path("unused")),
                ):
                    with self.assertRaises(RuntimeError):
                        _ = action()

    def test_degree_zero_and_window_fractions_control_buffers(self) -> None:
        from rmtpy.simulations.resonance_statistics._form_factors import FormFactorsData

        for family in ("resonance",):
            simulation = build_simulation(family, max_degree=0)
            assert isinstance(simulation, (ResonanceStatisticsSimulation))
            simulation.execute()
            self.assertEqual(simulation.var_unfolded_buffers, ())
            self.assertEqual(simulation.coefficient_buffers, ())
            self.assertEqual({data.unfolding for data in simulation}, {"raw", "weight"})
            ensemble = simulation_ensemble(simulation)
            for data in simulation:
                if isinstance(data, FormFactorsData):
                    self.assertEqual(data.degeneracy, ensemble.eigval_degeneracy)
                    if data.gaussian_window_width is not None:
                        self.assertAlmostEqual(
                            data.gaussian_window_width, 0.2 * ensemble.dimension
                        )
            for fraction in (0.0, -0.1, np.nan, np.inf):
                with self.assertRaises(ValueError):
                    _ = attrs.evolve(simulation, gaussian_window_width_fraction=fraction)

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
        for indices in ((), (0, 0), (-1,), (2,)):
            with self.subTest(channel_indices=indices), self.assertRaises(ValueError):
                _ = TransmissionCoefficientsSimulation(
                    correlation_indices=((0, 0, 0, 0),),
                    coupling_multipliers=(1.0,),
                    compound=compound,
                    channel_indices=indices,
                    realizs=1,
                )
        for indices in (True, 0.5, (0, 1.0)):
            with self.subTest(channel_indices=indices), self.assertRaises(TypeError):
                _ = TransmissionCoefficientsSimulation(
                    correlation_indices=((0, 0, 0, 0),),
                    coupling_multipliers=(1.0,),
                    compound=compound,
                    channel_indices=indices,
                    realizs=1,
                )
        ordered = TransmissionCoefficientsSimulation(
            correlation_indices=((0, 0, 0, 0),),
            coupling_multipliers=(1.0,),
            compound=compound,
            channel_indices=np.array([1, 0]),
            realizs=1,
        )
        self.assertEqual(ordered.channel_indices, (1, 0))
        energies = np.array([-0.25, 0.25])
        delays = TimeDelayStatisticsSimulation(
            coupling_multipliers=(1.0,), compound=compound, energies=energies, realizs=1
        )
        energies[0] = -1.0
        np.testing.assert_array_equal(delays.energies, [-0.25, 0.25])
        for invalid in ((), ((0.0, 0.1),), (np.nan,), (np.inf,), (0.1, 0.1)):
            with self.subTest(energies=invalid), self.assertRaises(ValueError):
                _ = TimeDelayStatisticsSimulation(
                    coupling_multipliers=(1.0,),
                    compound=compound,
                    energies=as_energy_argument(invalid),
                    realizs=1,
                )
        for family in FAMILIES:
            with self.subTest(family=family), self.assertRaises(ValueError):
                _ = build_simulation(family, realizs=0)

    def test_malformed_scattering_stream_fails_execution(self) -> None:
        simulation = TransmissionCoefficientsSimulation(
            correlation_indices=((0, 0, 0, 0),),
            coupling_multipliers=(1.0,),
            compound=build_compound(),
            channel_indices=(0,),
            realizs=1,
        )
        matrices = np.zeros((len(simulation.energies), 1, 1), dtype=np.complex128)
        with (
            fake_scattering_stream(return_value=iter(((matrices, np.empty(0)),))),
            self.assertRaises(ValueError),
        ):
            simulation.execute()
        self.assertEqual(simulation.execution_state, ExecutionState.FAILED)
