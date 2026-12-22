import json
import pickle
import tempfile
import unittest
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import cast
from unittest.mock import patch

import attrs
import numpy as np

import rmtpy.simulations as simulations
from rmtpy.conversion import AttrsFields
from rmtpy.ensembles import GOE
from rmtpy.serialization import json_value, unwrap_json_value
from rmtpy.simulations import PartialWidthsStatisticsSimulation, Simulation
from rmtpy.simulations.base_data import MODULE_KEY, QUALNAME_KEY
from rmtpy.simulations.base_simulation import SimulationManifest
from rmtpy.simulations.enums import ExecutionState
from rmtpy.simulations.histograms import Histogram
from rmtpy.simulations.partial_widths_statistics.mean_scaled_histogram import (
    MeanScaledHistogram,
)
from rmtpy.simulations.resonance_statistics._form_factors import FormFactorsData
from rmtpy.simulations.transmission_coefficients.transmission_coefficients import (
    TransmissionCoefficientsData,
)
from tests.scattering_support import mock_references
from tests.support import (
    FAMILIES,
    NumericArray,
    SimulationFamily,
    StatisticsSimulation,
    archive_fields,
    assert_data_equal,
    build_simulation,
    json_mapping,
    manifest_section,
    no_references,
    no_sampling,
    simulation_ensemble,
)
from tests.test_elastic_enhancement_factor import build as build_enhancement

RUNNERS: dict[SimulationFamily, Callable[..., StatisticsSimulation]] = {
    "resonance": simulations.run_resonance_statistics_simulation,
    "widths": simulations.run_partial_widths_statistics_simulation,
    "delays": simulations.run_time_delay_statistics_simulation,
    "transmission": simulations.run_transmission_coefficients_simulation,
    "correlations": simulations.run_scattering_correlations_simulation,
}
LOADERS: dict[SimulationFamily, Callable[..., StatisticsSimulation]] = {
    "resonance": simulations.load_resonance_statistics_simulation,
    "widths": simulations.load_partial_widths_statistics_simulation,
    "delays": simulations.load_time_delay_statistics_simulation,
    "transmission": simulations.load_transmission_coefficients_simulation,
    "correlations": simulations.load_scattering_correlations_simulation,
}


class PersistenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(mock_references())
        self.enterContext(
            patch(
                "rmtpy.simulations.transmission_coefficients.transmission_coefficients_simulation.NUM_THEORY_POINTS",
                5,
            )
        )

    def test_nondefault_form_factor_state_round_trips(self) -> None:
        data = FormFactorsData(
            dimension=4,
            degeneracy=2,
            num_times=5,
            gaussian_window_width=0.8,
            unfolding="variate",
            polynomial_degree=2,
        )
        for shift in (0.0, 0.1, -0.2, 0.3):
            data.compute_moment_contributions(np.array([-1.0, -1.0, 0.5, 0.5]) + shift)
        data.compute_statistics()
        with tempfile.TemporaryDirectory() as root:
            data.save(directory=root)
            with no_sampling():
                restored = FormFactorsData.load(Path(root) / data.to_path)
            assert_data_equal(self, data, restored)

    def test_syk_round_trips_with_and_without_the_former_q_directory(self) -> None:
        for family in ("correlations",):
            with self.subTest(family=family), tempfile.TemporaryDirectory() as root:
                simulation = build_simulation(
                    family, source="SYK", realizs=3, max_degree=0
                )
                simulation.execute()
                directory = simulation.save(root)
                parts = directory.relative_to(root).parts
                self.assertFalse(any(part.startswith("q_") for part in parts))
                with no_sampling(), no_references():
                    restored = Simulation.load(directory)
                self.assertEqual(restored.manifest, simulation.manifest)
                for original, loaded in zip(simulation, restored, strict=True):
                    assert_data_equal(self, original, loaded)

                split = parts.index("max_polydeg_0") + 1
                legacy_directory = Path(root, *parts[:split], "q_4", *parts[split:])
                legacy_directory.parent.mkdir(parents=True)
                _ = directory.rename(legacy_directory)
                with no_sampling(), no_references():
                    restored = Simulation.load(legacy_directory)
                self.assertEqual(restored.to_path, simulation.to_path)
                self.assertEqual(restored.manifest, simulation.manifest)
                parameters = manifest_section(
                    restored.manifest.configuration, "parameters"
                )
                if family == "correlations":
                    parameters = manifest_section(parameters, "compound", "parameters")
                self.assertEqual(
                    manifest_section(parameters, "ensemble", "parameters")["q"], 4
                )
                for original, loaded in zip(simulation, restored, strict=True):
                    assert_data_equal(self, original, loaded)

    def test_public_run_and_load_helpers_round_trip_every_family(self) -> None:
        fingerprints = []
        for family in (*FAMILIES, "enhancement"):
            with self.subTest(family=family), tempfile.TemporaryDirectory() as root:
                if family == "enhancement":
                    configuration = build_enhancement(degree=2, realizs=3, seed=123)
                    run = simulations.run_elastic_enhancement_factor_simulation
                    load = simulations.load_elastic_enhancement_factor_simulation
                else:
                    configuration = build_simulation(
                        family, coupling_multipliers=(0.5, 1.0)
                    )
                    run = RUNNERS[family]
                    load = LOADERS[family]
                arguments = {
                    field.name: getattr(configuration, field.name)
                    for field in cast(AttrsFields, attrs.fields(type(configuration)))
                    if field.init
                }
                arguments["indices"] = (1, 7, 2**32 + 9)
                simulation = run(**arguments, directory=root)
                (sequence,) = simulation.manifest.rng["sequences"]
                draws = sequence["draws"]
                self.assertEqual(
                    tuple(draw["index"] for draw in draws), arguments["indices"]
                )
                self.assertEqual(simulation.manifest.rng["failures"], [])
                fingerprints.append(tuple(draw["fingerprint"] for draw in draws))
                manifest_paths = tuple(Path(root).rglob("manifest.json"))
                self.assertEqual(len(manifest_paths), 1)
                directory = manifest_paths[0].parent
                with no_sampling(), no_references():
                    restored = load(directory=directory)
                    generic = Simulation.load(directory)
                for clone in (deepcopy(restored), pickle.loads(pickle.dumps(restored))):
                    for original, copied in zip(simulation, clone, strict=True):
                        assert_data_equal(self, original, copied)
                self.assertEqual(restored.manifest, simulation.manifest)
                self.assertEqual(
                    simulation_ensemble(restored).sequence,
                    simulation_ensemble(simulation).sequence,
                )
                self.assertEqual(restored.execution_state, ExecutionState.COMPLETE)
                self.assertIs(type(generic), type(simulation))
                for original, loaded in zip(simulation, restored, strict=True):
                    assert_data_equal(self, original, loaded)
                    payload = archive_fields(directory / original.to_path)
                    self.assertEqual(
                        set(payload),
                        {
                            field.name
                            for field in cast(AttrsFields, attrs.fields(type(original)))
                        }
                        | {MODULE_KEY, QUALNAME_KEY},
                    )
                    self.assertFalse(
                        any(value.dtype.hasobject for value in payload.values())
                    )
                self.assertFalse(tuple(directory.rglob("*.png")))
                with self.assertRaises(FileExistsError):
                    _ = simulation.save(root)

        from rmtpy import api

        source = GOE(num_majoranas=8, seed=123)
        for family, fields in (
            ("spectra", dict(fields=("energies",))),
            ("states", dict(fields=("energies", "populations"), initial=0, times=[1, 0])),
        ):
            with tempfile.TemporaryDirectory() as root:
                spec = api.plan(
                    source,
                    family,
                    sequence=source.sequence,
                    measurements=dict(coordinate="raw", **fields),
                )
                saved = api.save(
                    api.sample(spec, indices=arguments["indices"], workers=1), store=root
                )
                with no_sampling(), no_references():
                    loaded = api.load(saved.id, store=root)
                self.assertEqual(
                    tuple(r.index for r in loaded.rows), arguments["indices"]
                )
                self.assertTrue(loaded.valid.all())
                fingerprints.append(tuple(r.fingerprint for r in loaded.rows))
        self.assertEqual(len(fingerprints), 8)
        self.assertEqual(len(set(fingerprints)), 1)

    def test_unequal_jobs_aggregate_and_round_trip_every_family(self) -> None:
        for family in FAMILIES:
            with self.subTest(family=family), tempfile.TemporaryDirectory() as root:
                sources: list[StatisticsSimulation] = []
                directories: list[Path] = []
                for index, (seed, realizs) in enumerate(((101, 1), (202, 3))):
                    simulation = build_simulation(
                        family,
                        seed=seed,
                        realizs=realizs,
                        coupling_multipliers=(0.5, 1.0),
                    )
                    simulation.execute()
                    directories.append(
                        simulation.save(Path(root) / f"job_{index}_outputs")
                    )
                    sources.append(simulation)
                with no_sampling():
                    combined = cast(StatisticsSimulation, Simulation.aggregate(root))
                    saved = combined.save(Path(root) / "combined")
                    restored = cast(StatisticsSimulation, Simulation.load(saved))
                self.assertEqual(combined.realizs, 4)
                self.assertEqual(combined.execution_state, ExecutionState.COMPLETE)
                sequences = combined.manifest.rng["sequences"]
                self.assertEqual(len(sequences), 2)
                self.assertEqual(simulation_ensemble(combined).seed, sequences[0]["seed"])
                self.assertEqual(
                    manifest_section(combined.manifest.execution, "aggregation")[
                        "source_realizs"
                    ],
                    [1, 3],
                )
                self.assertEqual(
                    {s["seed"]: [d["index"] for d in s["draws"]] for s in sequences},
                    {101: [1], 202: [1, 2, 3]},
                )
                for first, second, pooled, loaded in zip(
                    sources[0], sources[1], combined, restored, strict=True
                ):
                    self.assertEqual(pooled.realizs, 4)
                    for name in (
                        "counts",
                        "sample_sum",
                        "sample_count",
                        "underflow",
                        "overflow",
                        "first_moment",
                        "second_moment",
                        "scattering_diagonal_sum",
                        "diagonal_weight_sum",
                    ):
                        if hasattr(pooled, name):
                            np.testing.assert_allclose(
                                cast(NumericArray | float, getattr(pooled, name)),
                                cast(NumericArray | float, getattr(first, name))
                                + cast(NumericArray | float, getattr(second, name)),
                            )
                    if isinstance(pooled, MeanScaledHistogram):
                        np.testing.assert_allclose(
                            pooled.average_width, pooled.sample_sum / 4
                        )
                    if isinstance(pooled, FormFactorsData):
                        assert isinstance(first, FormFactorsData)
                        assert isinstance(second, FormFactorsData)
                        normalization = (
                            1.0
                            if pooled.gaussian_window_width is None
                            else pooled.diagonal_weight_sum / 4
                        )
                        np.testing.assert_allclose(
                            pooled.form_factor,
                            (first.second_moment + second.second_moment)
                            / (4 * normalization),
                        )
                        np.testing.assert_array_equal(
                            pooled.fourier_amplitude_reference,
                            first.fourier_amplitude_reference,
                        )
                    if isinstance(pooled, TransmissionCoefficientsData):
                        assert isinstance(first, TransmissionCoefficientsData)
                        self.assertEqual(
                            len(pooled.theory_energies), len(first.theory_energies)
                        )
                        np.testing.assert_allclose(
                            pooled.theory_transmission_coefficients,
                            first.theory_transmission_coefficients,
                        )
                        self.assertTrue(
                            np.all(np.isfinite(pooled.theory_transmission_coefficients))
                        )
                    assert_data_equal(self, pooled, loaded)
                self.assertTrue(all(directory.is_dir() for directory in directories))

    def test_invalid_saved_data_and_manifest_fields_are_rejected(self) -> None:
        simulation = build_simulation("widths", max_degree=0)
        simulation.execute()
        with tempfile.TemporaryDirectory() as root:
            directory = simulation.save(root)
            manifest_path = directory / "manifest.json"
            original_text = manifest_path.read_text()
            for kind in ("missing", "extra", "state", "rng"):
                manifest = json_mapping(original_text)
                if kind == "missing":
                    del manifest_section(manifest, "configuration", "parameters")[
                        "width_indices"
                    ]
                elif kind == "extra":
                    manifest_section(manifest, "configuration", "parameters")[
                        "unexpected"
                    ] = 1
                elif kind == "state":
                    manifest_section(manifest, "execution")["execution_state"] = "unknown"
                else:
                    del manifest_section(manifest, "rng")["sequences"]
                _ = manifest_path.write_text(json.dumps(manifest))
                with self.subTest(kind=kind), self.assertRaises(ValueError):
                    _ = Simulation.load(directory)
            _ = manifest_path.write_text(original_text)
            data_path = directory / next(iter(simulation)).to_path
            payload = archive_fields(data_path)
            for kind in ("missing", "extra", "class"):
                malformed = dict(payload)
                if kind == "missing":
                    del malformed["counts"]
                elif kind == "extra":
                    malformed["unexpected"] = np.array(1)
                else:
                    malformed[QUALNAME_KEY] = np.array("Simulation")
                    malformed[MODULE_KEY] = np.array("rmtpy.simulations.base_simulation")
                np.savez(data_path, allow_pickle=False, **malformed)
                with self.subTest(kind=kind), self.assertRaises((ValueError, TypeError)):
                    _ = Simulation.load(directory)
            data_path.unlink()
            with self.assertRaises(ValueError):
                _ = Simulation.load(directory)
        with tempfile.TemporaryDirectory() as root, self.assertRaises(ValueError):
            _ = Simulation.load(root)

    def test_changed_energy_grid_is_rejected_when_loading_transmission(self) -> None:
        simulation = build_simulation("transmission")
        simulation.execute()
        with tempfile.TemporaryDirectory() as root:
            directory = simulation.save(root)
            path = directory / next(iter(simulation)).to_path
            payload = archive_fields(path)
            for field in ("energies", "theory_energies"):
                malformed = dict(payload)
                changed = np.array(payload[field], dtype=float)
                changed[1:-1] += 0.0001
                malformed[field] = changed
                np.savez(path, allow_pickle=False, **malformed)
                with self.subTest(field=field), self.assertRaises(ValueError):
                    _ = Simulation.load(directory)

    def test_aggregation_rejects_incompatible_and_incomplete_outputs(self) -> None:
        for mismatch in ("configuration", "dtype", "state", "missing", "ambiguous"):
            with self.subTest(mismatch=mismatch), tempfile.TemporaryDirectory() as root:
                for index in range(2):
                    simulation = build_simulation(
                        "widths",
                        seed=10 + index,
                        max_degree=index if mismatch == "configuration" else 0,
                        dtype="complex64"
                        if mismatch == "dtype" and index
                        else "complex128",
                    )
                    simulation.execute()
                    directory = simulation.save(Path(root) / f"job_{index}_outputs")
                    if index:
                        if mismatch == "state":
                            path = directory / "manifest.json"
                            manifest = json_mapping(path.read_text())
                            manifest_section(manifest, "execution")["execution_state"] = (
                                "failed"
                            )
                            _ = path.write_text(json.dumps(manifest))
                        elif mismatch == "missing":
                            (directory / next(iter(simulation)).to_path).unlink()
                        elif mismatch == "ambiguous":
                            other = build_simulation("widths", seed=88, max_degree=0)
                            other.execute()
                            _ = other.save(Path(root) / "job_1_outputs")
                with no_sampling(), self.assertRaises(ValueError):
                    _ = PartialWidthsStatisticsSimulation.aggregate(root)
        with tempfile.TemporaryDirectory() as root, self.assertRaises(ValueError):
            _ = Simulation.aggregate(root)

    def test_all_manifests_are_validated_before_loading_data(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            for index in range(2):
                simulation = build_simulation(
                    "widths", seed=index, max_degree=index, realizs=1
                )
                simulation.execute()
                _ = simulation.save(Path(root) / f"job_{index}_outputs")
            with (
                patch.object(
                    Simulation, "load", side_effect=AssertionError("Early load")
                ) as load,
                self.assertRaisesRegex(ValueError, "incompatible configuration"),
            ):
                _ = PartialWidthsStatisticsSimulation.aggregate(root)
            load.assert_not_called()

    def test_restore_invalidates_caches_and_checks_data_compatibility(self) -> None:
        source = Histogram(support=(0.0, 1.0), num_bins=2)
        source.add_histogram_contribution(np.array([0.1]))
        target = Histogram(support=(0.0, 1.0), num_bins=2)
        previous = target.histogram
        target.restore(source)
        self.assertIsNot(target.histogram, previous)
        np.testing.assert_array_equal(target.histogram, source.histogram)
        with self.assertRaises(ValueError):
            target.restore(Histogram(support=(0.0, 2.0), num_bins=2))
        with self.assertRaises(TypeError):
            target.restore(FormFactorsData(dimension=2, num_times=2))

    def test_manifest_conversion_preserves_rng_dtypes_and_detaches_values(self) -> None:
        for seed in (
            np.random.SeedSequence(17),
            np.random.default_rng(17),
            np.random.PCG64(17),
            b"seed",
            (17, 23),
        ):
            with self.subTest(seed=type(seed).__name__):
                restored = unwrap_json_value(json_value(seed))
                if isinstance(
                    seed,
                    (np.random.Generator, np.random.BitGenerator, np.random.SeedSequence),
                ):
                    self.assertIs(type(restored), type(seed))
                    assert isinstance(
                        restored,
                        (
                            np.random.Generator,
                            np.random.BitGenerator,
                            np.random.SeedSequence,
                        ),
                    )
                    original_rng = np.random.default_rng(seed)
                    restored_rng = np.random.default_rng(restored)
                    np.testing.assert_array_equal(
                        original_rng.integers(0, 100, 10),
                        restored_rng.integers(0, 100, 10),
                    )
                else:
                    self.assertEqual(restored, seed)
        ensemble = GOE(num_majoranas=4, seed=19, stream=17, dtype="complex64")
        from rmtpy.compounds import CompoundEnsemble

        simulation = PartialWidthsStatisticsSimulation(
            compound=CompoundEnsemble(ensemble=ensemble, num_open_channels=1),
            width_indices=((0,),),
            realizs=2,
        )
        simulation.execute()
        with tempfile.TemporaryDirectory() as root:
            directory = simulation.save(root)
            with no_sampling():
                restored = PartialWidthsStatisticsSimulation.load(directory)
            self.assertEqual(
                restored.manifest.dtype, {"real": "float32", "complex": "complex64"}
            )
            self.assertEqual(restored.compound.ensemble.sequence, ensemble.sequence)
            configuration = deepcopy(restored.manifest.configuration)
            detached = SimulationManifest(
                configuration=configuration,
                rng=restored.manifest.rng,
                dtype=restored.manifest.dtype,
            )
            manifest_section(configuration, "parameters")["realizs"] = 99
            self.assertEqual(
                manifest_section(detached.configuration, "parameters")["realizs"], 2
            )
