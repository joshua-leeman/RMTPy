"""Accuracy diagnostics survive projection, saving, reset, and theory reuse."""

import tempfile
import unittest
import warnings
from pathlib import Path

import attrs
import numpy as np

from rmtpy import api
from rmtpy.scattering import AccuracyStatus
from rmtpy.simulations.base_data import Data
from rmtpy.simulations.theory_lifecycle import (
    _copy_theory_fields,
    theory_fields,
)
from tests.test_deterministic_scattering_theory import comparison, measured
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
        items = [correlation_data()]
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
            parent = measured(root)
            for kind in ("correlations", "enhancement"):
                with warnings.catch_warnings(record=True):
                    prediction = comparison(parent, kind=kind, max_inner_order=8)
                restored = retained(parent, prediction)
                for field in (
                    "inner_error_estimate",
                    "accuracy_status",
                    "inner_order_used",
                    "inner_evaluations",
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
                self.assertTrue(np.all(restored.values["inner_evaluations"] > 0))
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
        with tempfile.TemporaryDirectory() as root:
            run = measured(root)
            for kind in ("correlations", "enhancement"):
                for branch in ("GOE", "GUE"):
                    prediction = comparison(run, branch, kind=kind)
                    data = retained(run, prediction)
                    values = data.values
                    self.assertTrue(
                        np.all(values["accuracy_status"] == AccuracyStatus.CONVERGED)
                    )
                    self.assertTrue(np.all(np.isfinite(values["inner_error_estimate"])))
                    self.assertTrue(
                        np.all(
                            values["inner_order_used"]
                            >= data.details["accuracy"]["inner_order"]
                        )
                    )
                    self.assertTrue(np.all(values["inner_evaluations"] > 0))
                    self.assertTrue(values["valid"].all())
                    self.assertEqual(
                        data.calculation_digest, prediction.calculation_digest
                    )

    def test_actual_work_limit_failure_is_saved(self):
        with tempfile.TemporaryDirectory() as root:
            run = measured(root)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                prediction = comparison(run, max_inner_order=8)
            self.assertTrue(caught)
            data = retained(run, prediction)
            failed = data.values["accuracy_status"] == AccuracyStatus.NOT_CONVERGED
            self.assertTrue(np.any(failed))
            self.assertIn("unverified", str(data.details["messages"]))
            self.assertTrue(np.isnan(data.values["normal"][failed]).all())
            self.assertTrue(np.isfinite(data.values["quadrature"][failed]).all())

    def test_slurm_forwards_accuracy_controls(self):
        from slurm.configuration import ScientificSpec

        spec = ScientificSpec.create(
            simulation="correlations",
            ensemble={"name": "GOE", "N": 8, "seed": 123},
            simulation_arguments=dict(
                fields=["amplitudes"],
                coordinate="raw",
                contacts=np.eye(8, 2).tolist(),
                multipliers=[1.0],
                pairs=[[0, 1, 0, 1]],
                gaps=[0.0, 0.2],
            ),
            realizs=1,
            tasks=1,
        )
        plan = ScientificSpec.from_json(spec.to_json()).manifest.plan()
        self.assertEqual(plan.binding, spec.manifest.plan().binding)
        controls = dict(
            inner_mode="fixed", max_inner_order=128, on_nonconvergence="raise"
        )
        with tempfile.TemporaryDirectory() as root:
            parent = api.save(api.sample(plan, indices=[1], workers=1), store=root)
            prediction = retained(parent, comparison(parent, **controls))
            for key, value in controls.items():
                self.assertEqual(prediction.details["accuracy"][key], value)

    def test_accuracy_controls_are_validated_and_retained_without_path_nesting(self):
        with tempfile.TemporaryDirectory() as root:
            parent = measured(root)
            variants = [
                comparison(parent, **options)
                for options in (
                    {},
                    dict(inner_mode="fixed"),
                    dict(max_inner_order=64),
                    dict(atol=1e-12),
                    dict(on_nonconvergence="raise"),
                )
            ]
            self.assertEqual({result.parent_id for result in variants}, {parent.id})
            self.assertEqual(
                len({result.calculation_digest for result in variants}), len(variants)
            )
            self.assertFalse(any("inner_" in str(path) for path in Path(root).rglob("*")))
            self.assertEqual(parent.plan.contacts.record["model"], "basis-state")
            for i, result in enumerate(variants):
                self.assertNotIn(
                    result.details["accuracy"],
                    [other.details["accuracy"] for other in variants[:i]],
                )
            for cap in (True, 0, 7, 8.5):
                with self.assertRaises((TypeError, ValueError)):
                    comparison(parent, max_inner_order=cap)
