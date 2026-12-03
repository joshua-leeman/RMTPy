"""Legacy baseline provenance plus refinement and signed-frequency reuse."""

import json
import math
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from rmtpy.scattering import (
    VWZ,
    EricsonCorrelation,
    GUECorrelation,
    _canonical_separations,
)

REFERENCE_PATH = Path(__file__).parent / "fixtures" / "scattering_reference.json"


class ScatteringAccuracyTests(unittest.TestCase):
    def test_frozen_baseline_is_preserved_as_evidence(self):
        # These intentionally retain the inaccurate old outputs; never regenerate
        # them from production. Scientific accuracy has independent references.
        records = json.loads(REFERENCE_PATH.read_text())
        self.assertTrue(records)
        self.assertEqual({r["model"] for r in records}, {"VWZ", "GUECorrelation"})
        for record in records:
            self.assertTrue(np.isfinite(record["densities"]).all())
            self.assertTrue(np.isfinite(record["value"]).all())

    def test_explicit_order_128_convergence(self):
        for record in json.loads(REFERENCE_PATH.read_text()):
            with self.subTest(case=record["label"], model=record["model"]):
                cls = VWZ if record["model"] == "VWZ" else GUECorrelation
                means = np.array(record["mean_s"])
                model = cls(
                    transmissions=record["transmissions"],
                    absorption=record["absorption"],
                    mean_s=means[:, 0] + 1j * means[:, 1],
                    inner_order=128,
                )
                result = model.correlations(
                    [0.0, 0.4], record["components"], atol=1e-9, rtol=1e-9
                )
                control = cls(
                    transmissions=model.transmissions,
                    absorption=model.absorption,
                    mean_s=model.mean_s,
                    inner_order=64,
                ).correlations([0.0, 0.4], record["components"], atol=1e-9, rtol=1e-9)
                np.testing.assert_allclose(
                    result.value, control.value, atol=1e-9, rtol=1e-9
                )

    def test_roundoff_frequency_reuse_and_phase_order(self):
        mc = np.linspace(-4, 4, 21)
        union = np.unique(np.r_[mc, np.linspace(-4, 4, 51)])
        for grid, expected_count in ((mc, 11), (union, 31)):
            original = grid.copy()
            for cls in (VWZ, GUECorrelation):
                means = np.sqrt([0.8, 0.5]) * np.exp(1j * np.array([0.3, -0.7]))
                model = cls(transmissions=[0.2, 0.5], mean_s=means)
                with patch.object(
                    cls, "_transform", autospec=True, return_value=(1 - 2j, 1e-12, ())
                ) as transform:
                    result = model.correlations(grid, [(0, 0, 1, 1)])
                self.assertEqual(transform.call_count, 3 * expected_count)
                signed = np.where(grid < 0, 1 + 2j, 1 - 2j)
                np.testing.assert_allclose(
                    result.value[0], means[0] * means[1].conjugate() * signed
                )
            model = EricsonCorrelation(transmissions=[0.2, 0.5], dyson_index=1)
            with patch.object(
                EricsonCorrelation, "_spectral_transform", return_value=(1 - 2j, 0.01, ())
            ) as transform:
                model.correlations(grid, [(0, 0, 1, 1)])
            self.assertEqual(transform.call_count, expected_count)
            np.testing.assert_array_equal(grid, original)

    def test_frequency_clusters_do_not_chain_or_absorb_zero(self):
        ulp = math.ulp(1.0)
        grid = np.array([1 + 16 * ulp, -(1 + 8 * ulp), 1.0, 0.0, 1e-20, -1e-20])
        actual = _canonical_separations(grid)
        np.testing.assert_array_equal(
            actual, [1 + 16 * ulp, -1.0, 1.0, 0.0, 1e-20, -1e-20]
        )
        tiny = np.nextafter(0.0, 1.0)
        np.testing.assert_array_equal(
            _canonical_separations(np.array([tiny, 0.0])), [tiny, 0.0]
        )
