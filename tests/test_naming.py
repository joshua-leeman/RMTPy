import math
import tempfile
import unittest
from pathlib import Path

import attrs
import numpy as np

from rmtpy import api
from rmtpy.compounds import CompoundEnsemble, SYKCompoundEnsemble
from rmtpy.ensembles import GUE, SYK
from rmtpy.naming import format_number, grid_label, indices_label, number_token
from rmtpy.simulations import ScatteringCorrelationsSimulation
from rmtpy.simulations.base_data import Data
from rmtpy.simulations.base_plot import format_coupling_label
from tests.scattering_support import build_scattering_simulation


class NamingTests(unittest.TestCase):
    def test_syk_paths_encode_q_and_parity_only_in_the_model_name(self) -> None:
        paths: dict[str, set[Path]] = {}
        for q in (2, 4, 6, 8, 10):
            for even_parity in (False, True):
                with self.subTest(q=q, even_parity=even_parity):
                    ensemble = SYK(
                        seed=123,
                        num_majoranas=12,
                        q=q,
                        is_even_parity=even_parity,
                        max_spectral_polynomial_degree=0,
                    )
                    parity = "even" if even_parity else "odd"
                    expected = Path(f"SYK_{q}_{parity}/Nm_12/J_p1/max_polydeg_0")
                    self.assertEqual(ensemble.to_path, expected)
                    compound = SYKCompoundEnsemble(ensemble=ensemble, num_open_channels=2)
                    spec = api.plan(
                        ensemble,
                        "spectra",
                        sequence=ensemble.sequence,
                        measurements=dict(fields=("energies",), coordinate="raw"),
                    )
                    paths.setdefault("spectral", set()).add(Path(spec.id))
                    scattering = ScatteringCorrelationsSimulation(
                        compound=compound,
                        realizs=3,
                        coupling_multipliers=(1.0,),
                        correlation_indices=((0, 1, 0, 1),),
                        epsilon_over_gamma_w=np.array([0.0, 1.0]),
                        theory_epsilon_over_gamma_w=np.array([0.0, 1.0]),
                    )
                    for name, path in (
                        ("ensemble", ensemble.to_path),
                        ("compound", compound.to_path),
                        ("scattering", scattering.to_path),
                    ):
                        self.assertIn(expected.as_posix(), path.as_posix())
                        self.assertFalse(
                            any(part.startswith("q_") for part in path.parts)
                        )
                        paths.setdefault(name, set()).add(path)
        for name, configurations in paths.items():
            with self.subTest(path_type=name):
                self.assertEqual(len(configurations), 10)

    def test_numeric_labels_are_compact_and_path_friendly(self) -> None:
        examples = (
            (0.0, "p0"),
            (-0.0, "p0"),
            (1.0, "p1"),
            (0.31622776601683794, "p0d31623"),
            (-12.345678, "n12d34568"),
            (-2.0, "n2"),
            (1e-7, "p0"),
            (-1e-7, "p0"),
            (0.000006, "p0d00001"),
            (-0.000006, "n0d00001"),
            (999.9999999, "p1000"),
            (1e20, "p100000000000000000000"),
            (1e-16, "p0"),
            (math.inf, "pinf"),
            (-math.inf, "ninf"),
        )
        for value, expected in examples:
            with self.subTest(value=value):
                self.assertEqual(number_token(value), expected)
                self.assertRegex(expected, r"^[np](?:\d+(?:d\d{1,5})?|inf)$")
                self.assertFalse(any(char in expected for char in ".+-"))
        with self.assertRaises(ValueError):
            number_token(math.nan)
        self.assertEqual(format_number(-0.0), "0")
        self.assertEqual(format_number(0.31622776601683794), "0.31623")

    def test_alpha_normalizes_roundoff_without_changing_couplings(self) -> None:
        compound = CompoundEnsemble(
            num_free_complex_fermions=1, ensemble=GUE(seed=123, num_majoranas=8)
        )
        original = compound.couplings.copy()
        self.assertEqual(compound.coupling_alpha, 0.0)
        self.assertEqual(compound.to_path.name, "alpha_p0")
        self.assertEqual(format_coupling_label(compound), r"$\alpha = {0.00}$")
        np.testing.assert_array_equal(compound.couplings, original)
        for alpha, expected in ((1e-13, 0.0), (-1e-13, 0.0), (1e-8, 1e-8)):
            perturbed = attrs.evolve(compound, couplings=original * 10 ** (alpha / 2))
            self.assertAlmostEqual(perturbed.coupling_alpha, expected, delta=1e-14)
        scaled = attrs.evolve(compound, couplings=original * math.sqrt(0.1))
        self.assertEqual(scaled.to_path.name, "alpha_n1")
        self.assertEqual(format_coupling_label(scaled), r"$\alpha = {-1.00}$")

    def test_zero_and_tiny_physical_couplings_remain_distinct(self) -> None:
        compound = CompoundEnsemble(
            num_free_complex_fermions=1, ensemble=GUE(seed=123, num_majoranas=8)
        )
        zero = attrs.evolve(compound, couplings=np.zeros(compound.num_open_channels))
        tiny = attrs.evolve(compound, couplings=1e-200)
        large = attrs.evolve(compound, couplings=1e200)
        self.assertEqual(zero.coupling_alpha, -math.inf)
        self.assertEqual(zero.to_path.name, "alpha_ninf")
        self.assertEqual(format_coupling_label(zero), r"$\alpha = -\infty$")
        self.assertTrue(math.isfinite(tiny.coupling_alpha))
        self.assertTrue(math.isfinite(large.coupling_alpha))
        self.assertNotEqual(tiny.to_path, zero.to_path)
        self.assertNotEqual(large.to_path, zero.to_path)

    def test_linear_and_logarithmic_grids_are_descriptive(self) -> None:
        examples = (
            (np.linspace(-4, 4, 21), "epsilon_over_d_n4_p4_21"),
            (np.linspace(0, 4, 21), "epsilon_over_d_p0_p4_21"),
            (np.logspace(-2, 2, 21), "epsilon_over_d_log_n2_p2_21"),
            (np.geomspace(0.01, 100, 21), "epsilon_over_d_log_n2_p2_21"),
            (
                np.linspace(-0.12345678, 0.34567891, 21),
                "epsilon_over_d_n0d12346_p0d34568_21",
            ),
        )
        for grid, expected in examples:
            with self.subTest(expected=expected):
                before = grid.copy()
                self.assertEqual(grid_label(grid, name="epsilon_over_d"), expected)
                np.testing.assert_array_equal(grid, before)

    def test_irregular_and_perturbed_grids_keep_distinct_hashes(self) -> None:
        for grid in (np.linspace(-4, 4, 21), np.logspace(-2, 2, 21)):
            perturbed = grid.copy()
            perturbed[7] += 1e-7
            first = grid_label(perturbed, name="epsilon_over_d")
            self.assertTrue(first.startswith("epsilon_over_dID_"))
            self.assertEqual(first, grid_label(perturbed.copy(), name="epsilon_over_d"))
            perturbed[7] += 1e-7
            self.assertNotEqual(first, grid_label(perturbed, name="epsilon_over_d"))

    def test_index_selections_only_need_hashes_when_the_label_gets_long(self) -> None:
        short = np.array([[0, 1, 0, 1], [0, 0, 1, 1]], dtype=np.int64)
        self.assertEqual(
            indices_label(short, name="correlation_indices"),
            "correlation_indices_0_1_0_1_0_0_1_1",
        )
        self.assertEqual(
            indices_label(np.array([[1, 23, 4, 56], [12, 3, 45, 6]]), name="indices"),
            "indices_1_23_4_56_12_3_45_6",
        )
        self.assertEqual(
            indices_label(np.empty((0, 2), dtype=np.int64), name="pairs"), "pairs_none"
        )
        long = np.arange(160, dtype=np.int64).reshape(40, 4)
        label = indices_label(long, name="correlation_indices")
        self.assertLessEqual(len(label), 100)
        self.assertTrue(label.startswith("correlation_indices_40_ID_"))
        long[-1, -1] += 1
        self.assertNotEqual(label, indices_label(long, name="correlation_indices"))

    def test_float_parameters_use_the_shared_rule_without_rounding_data(self) -> None:
        strength, width = 1.23456789, 0.23456789
        ensemble = GUE(
            seed=123,
            num_majoranas=8,
            interaction_strength=strength,
            max_spectral_polynomial_degree=2,
        )
        spec = api.plan(
            ensemble,
            "spectra",
            sequence=ensemble.sequence,
            measurements=dict(fields=("energies",), coordinate="raw"),
        )
        self.assertIn("J_p1d23457", ensemble.to_path.parts)
        self.assertEqual(number_token(width), "p0d23457")
        for component in ("Nm_8", "max_polydeg_2"):
            self.assertIn(component, ensemble.to_path.parts)
        self.assertEqual(ensemble.interaction_strength, strength)
        with tempfile.TemporaryDirectory() as root:
            run = api.save(api.sample(spec, indices=range(1, 8), workers=1), store=root)
            power = api.estimate(
                run,
                statistic=dict(
                    kind="power",
                    times=[0.0],
                    window=dict(kind="gaussian", center=0.0, width=width),
                ),
                uncertainty="delete_draw",
            )
            self.assertEqual(power.details["window"]["width"], width)
        self.assertEqual(format_number(strength), "1.2346")

    def test_subdirectory_is_saved_separately_from_the_filename(self) -> None:
        data = Data(file_name="example", output_subdirectory="alpha_n1")
        self.assertEqual(data.to_path, Path("alpha_n1/example/example_data.npz"))
        with tempfile.TemporaryDirectory() as root:
            data.save(directory=root)
            restored = Data.load(Path(root) / data.to_path.parent)
            self.assertEqual(restored.file_name, "example")
            self.assertEqual(restored.output_subdirectory, "alpha_n1")
            self.assertEqual(restored.to_path, data.to_path)
        for invalid in ("../other", "/absolute", "alpha_-1", "alpha_0.1"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                _ = Data(output_subdirectory=invalid)

    def test_scattering_paths_omit_selection_jackknife_and_grid_levels(self) -> None:
        simulation = attrs.evolve(
            build_scattering_simulation(), inelastic_indices=((0, 1),)
        )
        parts = simulation.to_path.parts
        self.assertIn("center_energy_p0", parts)
        self.assertIn("absorption_p0", parts)
        self.assertIn("inelastic_indices_0_1", parts)
        self.assertFalse(any(part.startswith("jackknife_blocks_") for part in parts))
        self.assertFalse(any(part.startswith("correlation_indices_") for part in parts))
        self.assertFalse(any(part.startswith("epsilon_over_d_") for part in parts))
        self.assertFalse(any(part.startswith("theory_epsilon_over_d_") for part in parts))
        self.assertFalse(
            any(
                part.startswith("center_") and not part.startswith("center_energy_")
                for part in parts
            )
        )
        different = attrs.evolve(
            simulation,
            jackknife_blocks=3,
            correlation_indices=((0, 0, 0, 0),),
            epsilon_over_gamma_w=np.array([0.0, 0.25, 0.5]),
            theory_epsilon_over_gamma_w=np.array([0.0, 0.01, 0.1, 0.25, 0.5]),
        )
        self.assertEqual(simulation.to_path, different.to_path)
        self.assertNotEqual(
            simulation.manifest.configuration, different.manifest.configuration
        )
