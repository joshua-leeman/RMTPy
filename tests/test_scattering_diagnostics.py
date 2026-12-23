"""Accuracy diagnostics survive projection, saving, reset, and theory reuse."""

import tempfile
import unittest
import warnings
from pathlib import Path

import attrs
import numpy as np

from rmtpy.scattering import AccuracyStatus
from rmtpy.simulations.base_data import Data
from rmtpy.simulations.theory_lifecycle import (
    _copy_theory_fields,
    prepare_transmission_theory,
    theory_fields,
)
from tests.scattering_support import build_scattering_simulation
from tests.test_elastic_enhancement_factor import build as enhancement
from tests.test_wigner_time_delay import correlation_data
from tests.transmission_support import predict, retained, saved


class SavedScatteringAccuracyTests(unittest.TestCase):
    def roundtrip(self, data):
        names = [
            name
            for name in data._statistics
            if name.endswith(
                (
                    "inner_error_estimate",
                    "accuracy_status",
                    "inner_order_used",
                    "inner_evaluations",
                )
            )
        ]
        self.assertTrue(names)
        for name in names:
            self.assertIn(name, theory_fields(data))
        with tempfile.TemporaryDirectory() as directory:
            data.save(directory=directory)
            restored = Data.load(Path(directory) / data.to_path)
        for name in names:
            np.testing.assert_array_equal(getattr(restored, name), getattr(data, name))
        target = attrs.evolve(data)
        _copy_theory_fields(target, data, theory_fields(data))
        for name in names:
            np.testing.assert_array_equal(getattr(target, name), getattr(data, name))
        restored.reset_statistics()
        for name in names:
            value = getattr(restored, name)
            if name.endswith("inner_error_estimate"):
                self.assertTrue(np.isnan(value).all())
            else:
                np.testing.assert_array_equal(value, 0)

    def test_new_fields_roundtrip_for_all_four_data_families(self):
        scatter = build_scattering_simulation()
        items = [next(iter(scatter)), enhancement().data, correlation_data()]
        with tempfile.TemporaryDirectory() as root:
            run = saved(root, multipliers=(0.5, 1.0), energies=(0.0,))
            attachments = []
            for opening in (0, 1):
                with warnings.catch_warnings(record=True):
                    prediction = predict(
                        run,
                        opening=opening,
                        zero_gap=True,
                        inner_order=8,
                        max_inner_order=8,
                    )
                restored = retained(run, prediction)
                for field in (
                    "inner_error_estimate",
                    "accuracy_status",
                    "inner_order_used",
                    "outer_error",
                ):
                    np.testing.assert_array_equal(
                        restored.values[field], prediction.values[field]
                    )
                    self.assertFalse(restored.values[field].flags.writeable)
                self.assertTrue(
                    np.any(
                        restored.values["accuracy_status"] == AccuracyStatus.NOT_CONVERGED
                    )
                )
                self.assertTrue(np.all(np.asarray(restored.details["evaluations"]) > 0))
                self.assertEqual(restored.details["opening"], opening)
                self.assertIn("unverified", str(restored.details["messages"]))
                attachments.append(restored.id)
            self.assertEqual(len(items) + len(set(attachments)), 5)
        for data in items:
            with self.subTest(data=type(data).__name__):
                for name in data._statistics:
                    if name.endswith("inner_error_estimate"):
                        getattr(data, name).fill(1e-10)
                    elif name.endswith("accuracy_status"):
                        getattr(data, name).fill(AccuracyStatus.NOT_CONVERGED)
                    elif name.endswith("inner_order_used"):
                        getattr(data, name).fill(128)
                    elif name.endswith("inner_evaluations"):
                        getattr(data, name).fill(12345)
                self.roundtrip(data)

    def test_actual_scattering_computation_saves_assessments(self):
        simulation = build_scattering_simulation()
        prepare_transmission_theory(simulation)
        simulation._compute_theory()
        data = next(iter(simulation))
        self.assertTrue(np.all(data.theory_accuracy_status == AccuracyStatus.CONVERGED))
        self.assertTrue(np.all(np.isfinite(data.theory_inner_error_estimate)))
        self.assertTrue(
            np.all(data.theory_inner_order_used >= simulation.theory_inner_order)
        )
        self.assertTrue(np.all(data.theory_inner_evaluations > 0))
        self.assertTrue(
            np.all(data.theory_inelastic_accuracy_status == AccuracyStatus.CONVERGED)
        )
        self.roundtrip(data)

    def test_actual_work_limit_failure_is_saved(self):
        simulation = attrs.evolve(build_scattering_simulation(), theory_max_inner_order=8)
        prepare_transmission_theory(simulation)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            simulation._compute_theory()
        self.assertTrue(caught)
        data = next(iter(simulation))
        self.assertTrue(
            np.any(data.theory_accuracy_status == AccuracyStatus.NOT_CONVERGED)
        )
        self.assertTrue(
            any(
                "unverified" in note
                for theory in data.theory_messages
                for row in theory
                for note in row
            )
        )
        self.roundtrip(data)

    def test_slurm_forwards_accuracy_controls(self):
        from slurm.configuration import ScientificSpec

        spec = ScientificSpec.create(
            simulation="scattering-correlations",
            ensemble={"name": "GOE", "N": 8, "seed": 123},
            compound={"name": "compound", "num_free_complex_fermions": 1},
            simulation_arguments={
                "correlation_indices": [[0, 1, 0, 1]],
                "epsilon_over_gamma_w": [0.0, 0.2],
                "theory_inner_mode": "fixed",
                "theory_max_inner_order": 128,
                "theory_on_nonconvergence": "raise",
            },
            realizs=1,
            tasks=1,
        )
        child = ScientificSpec.from_json(spec.to_json()).create_simulation(rank=0)
        self.assertEqual(child.theory_inner_mode, "fixed")
        self.assertEqual(child.theory_max_inner_order, 128)
        self.assertEqual(child.theory_on_nonconvergence, "raise")

    def test_accuracy_controls_are_validated_and_retained_without_path_nesting(self):
        simulation = build_scattering_simulation()
        variants = [
            simulation,
            attrs.evolve(simulation, theory_inner_mode="fixed"),
            attrs.evolve(simulation, theory_max_inner_order=64),
            attrs.evolve(simulation, theory_atol=1e-12),
            attrs.evolve(simulation, theory_on_nonconvergence="raise"),
        ]
        self.assertEqual(len({item.to_path for item in variants}), 1)
        self.assertFalse(
            any(part.startswith("inner_") for part in simulation.to_path.parts)
        )
        self.assertIn("contacts_basis_state", simulation.to_path.parts)
        configurations = [item.manifest.aggregation_configuration for item in variants]
        for index, configuration in enumerate(configurations):
            self.assertNotIn(configuration, configurations[:index])
        self.assertEqual(
            simulation.manifest.configuration["parameters"]["compound"]["parameters"][
                "channel_model"
            ],
            "basis-state",
        )
        for cap in (True, 0, 7, 8.5):
            with self.assertRaises((TypeError, ValueError)):
                attrs.evolve(simulation, theory_max_inner_order=cap)
