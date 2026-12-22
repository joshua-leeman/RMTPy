"""Regression coverage for the retained resonance form-factor family."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.special import jn_zeros

from rmtpy.simulations.base_plot import Plot
from rmtpy.simulations.resonance_statistics._form_factors import FormFactorsData
from rmtpy.simulations.resonance_statistics.resonance_form_factors import (
    ResonanceFormFactorsPlot,
    UnfoldedResonanceFormFactorsPlot,
)
from tests.support import (
    PlotTestCase,
    assert_data_equal,
    build_compound,
    build_resonance_simulation,
)


class SpectrumIntegrationTests(unittest.TestCase):
    def test_restored_configuration_times_and_individual_form_factor_archive(self):
        simulation = build_resonance_simulation(
            compound=build_compound(max_degree=1), realizs=2
        )
        ensemble = simulation.compound.ensemble
        self.assertEqual(simulation.gaussian_window_width_fraction, 0.2)
        self.assertFalse(
            any(
                k.startswith("dsff_")
                for k in simulation.manifest.configuration["parameters"]
            )
        )
        raw = simulation.raw_buffers.form_factors
        np.testing.assert_allclose(
            raw.times,
            jn_zeros(1, 1)[0]
            / ensemble.spectral_radius
            * ensemble.dimension ** np.linspace(-0.5, 1.5, raw.num_times),
        )
        unfolded = simulation.wgt_unfolded_buffers.form_factors
        np.testing.assert_allclose(
            unfolded.times,
            2 * np.pi * ensemble.dimension ** np.linspace(-1.5, 0.5, unfolded.num_times),
        )
        self.assertEqual(
            simulation.wgt_unfolded_buffers.gaussian_windowed_form_factors.gaussian_window_width,
            0.2 * ensemble.dimension,
        )
        with tempfile.TemporaryDirectory() as root:
            raw.save(directory=root)
            assert_data_equal(self, raw, FormFactorsData.load(Path(root) / raw.to_path))


class SpectrumPlotTests(PlotTestCase):
    def test_restored_form_factor_plot_classes(self):
        simulation = build_resonance_simulation(compound=build_compound(), realizs=3)
        for buffers, cls in (
            (simulation.raw_buffers, ResonanceFormFactorsPlot),
            (simulation.wgt_unfolded_buffers, UnfoldedResonanceFormFactorsPlot),
        ):
            for sample in ([-0.2, 0.3], [-0.1, 0.4], [0.0, 0.5]):
                buffers.form_factors.compute_moment_contributions(np.array(sample))
            buffers.form_factors.compute_statistics()
            plot = cls(data=buffers.form_factors, context=simulation.manifest)
            with patch.object(Plot, "finish_plot"):
                plot.plot("unused")
            self.assertIn("RFFs", plot.axes.title)
