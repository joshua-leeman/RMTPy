import json
import os
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import cast
from unittest.mock import patch

import attrs
import numpy as np

from rmtpy import api
from rmtpy.conversion import AttrsFields
from rmtpy.simulations import (
    Simulation,
    TimeDelayStatisticsSimulation,
)
from rmtpy.simulations.base_simulation import MANIFEST_FILE_NAME
from rmtpy.simulations.coupling_sweep import CouplingSweepSimulation
from rmtpy.simulations.enums import ExecutionState
from slurm.cli import SlurmArguments, build_parser, generate_from_arguments
from slurm.cluster import (
    GENERIC_PROFILE,
    PROFILE_ENVIRONMENT_VARIABLE,
    ClusterProfile,
    PartitionLimits,
    ProfileDefaults,
    SlurmConfig,
    load_selected_profile,
    wall_time_seconds,
)
from slurm.configuration import ScientificSpec, parse_mapping
from slurm.runtime import (
    COMPLETE_MARKER,
    PRODUCTION_DIRECTORY_NAME,
    SPEC_FILE_NAME,
    WORKSPACE_MARKER,
    load_spec,
    merge_production,
    prepare_workspace,
    run_production_rank,
)
from slurm.script import render_job_script, write_job_script
from tests.scattering_support import mock_references
from tests.support import json_mapping, manifest_section, no_sampling
from tests.test_indexed_scheduler import generated_job

SIMULATION_ARGUMENTS: dict[str, dict[str, object]] = {
    "resonances": dict(
        fields=["poles"],
        coordinate="raw",
        contacts=np.eye(8, 2).tolist(),
        multipliers=[1.0],
    ),
    "time-delay-statistics": {"energies": [-0.25, 0.0, 0.25]},
    "transmission": dict(
        fields=["amplitudes"],
        coordinate="raw",
        contacts=np.eye(8, 2).tolist(),
        multipliers=[1.0],
        energies=[-0.25, 0.0, 0.25],
        pairs=[[0, 0, 0, 0]],
    ),
}


def create_spec(
    directory: Path,
    *,
    family: str = "time-delay-statistics",
    ensemble: str = "GOE",
    max_degree: int = 2,
    plot: bool = False,
) -> ScientificSpec:
    source: dict[str, object] = {
        "name": ensemble,
        "N": 8,
        "max_degree": max_degree,
        "seed": 123,
        "stream": 456,
    }
    if ensemble == "SYK":
        source.update(q=4, parity=family != "transmission")
    return ScientificSpec.create(
        simulation=family,
        ensemble=source,
        compound=None
        if family in ("resonances", "transmission")
        else {
            "Nf": 2,
            "v": 0.5,
        },
        simulation_arguments=SIMULATION_ARGUMENTS[family],
        realizs=4,
        tasks=2,
        directory=directory,
        plot=plot,
    )


def run_ranks(workspace: Path) -> tuple[Path, ...]:
    destinations: list[Path] = []
    for rank in (1, 0):
        with patch.dict(os.environ, SLURM_PROCID=str(rank), SLURM_NTASKS="2"):
            destinations.append(run_production_rank(workspace))

    return tuple(destinations)


class ClusterProfileTests(unittest.TestCase):
    def test_generic_defaults_and_example_profile(self) -> None:
        config = GENERIC_PROFILE.create_config(job_name="test")
        self.assertEqual((config.nodes, config.tasks, config.cpus_per_task), (1, 1, 1))
        self.assertEqual(config.seconds, 3600)
        self.assertEqual(config.modules, ())
        self.assertIsNone(config.partition)
        self.assertIsNone(config.conda_env)
        profile = ClusterProfile.from_path("slurm/profile.example.toml")
        self.assertEqual(profile.create_config(job_name="test").tasks, 4)

    def test_profile_selection_and_explicit_clearing(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "profile.toml"
            _ = path.write_text('schema_version = 1\nname = "private"\n')
            environment = {PROFILE_ENVIRONMENT_VARIABLE: str(path)}
            self.assertEqual(
                load_selected_profile(None, environment=environment).name, "private"
            )
            self.assertEqual(
                load_selected_profile(
                    path, environment={PROFILE_ENVIRONMENT_VARIABLE: "missing"}
                ).name,
                "private",
            )
            self.assertIs(load_selected_profile(None, environment={}), GENERIC_PROFILE)
            self.assertIs(
                load_selected_profile(
                    None, environment={PROFILE_ENVIRONMENT_VARIABLE: ""}
                ),
                GENERIC_PROFILE,
            )

        profile = ClusterProfile(
            defaults=ProfileDefaults(
                partition="compute",
                modules=("python/3.14",),
                module_purge=True,
                conda_env="rmtpy-env",
                cpu_bind="cores",
                numa_policy="0-1",
            ),
            partitions={"compute": PartitionLimits(use_numactl=True)},
        )
        self.assertTrue(profile.create_config(job_name="test").use_numactl)
        cleared = profile.create_config(
            job_name="test",
            clear_partition=True,
            clear_conda=True,
            clear_cpu_bind=True,
            modules=[],
            module_purge=False,
            use_numactl=False,
        )
        self.assertEqual(cleared.modules, ())
        self.assertFalse(cleared.module_purge)
        self.assertFalse(cleared.use_numactl)
        self.assertIsNone(cleared.partition)
        self.assertIsNone(cleared.conda_env)
        self.assertIsNone(cleared.cpu_bind)

    def test_partition_limits_and_second_precision(self) -> None:
        profile = ClusterProfile(
            defaults=ProfileDefaults(partition="compute", memory="64G"),
            partitions={
                "compute": PartitionLimits(
                    cores_per_node=8, max_nodes=2, max_seconds=3601, requires_memory=True
                )
            },
        )
        _ = profile.create_config(job_name="test", wall_time="01:00:01")
        for overrides in (
            {"wall_time": "01:00:02"},
            {"nodes": 3},
            {"tasks_per_node": 3, "cpus_per_task": 3},
            {"partition": "unknown"},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                _ = cast(Callable[..., SlurmConfig], profile.create_config)(
                    job_name="test", **overrides
                )
        with self.assertRaises(ValueError):
            _ = ClusterProfile(
                defaults=ProfileDefaults(partition="compute"),
                partitions={"compute": PartitionLimits(requires_memory=True)},
            )
        self.assertEqual(wall_time_seconds("1-02:03:04"), 93784)
        self.assertEqual(wall_time_seconds("00:00:01"), 1)
        for value in (
            "00:00:00",
            "0-24:00:00",
            "01:60:00",
            "01:00:60",
            "1:00",
            "-01:00:00",
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                _ = wall_time_seconds(value)

    def test_profiles_reject_unknown_keys_and_invalid_values(self) -> None:
        for mapping in (
            {"schema_version": True, "name": "test"},
            {"schema_version": 2, "name": "test"},
            {"schema_version": 1, "name": "test", "unknown": 1},
            {"schema_version": 1, "name": "test", "defaults": {"nodes": True}},
            {"schema_version": 1, "name": "test", "defaults": {"module_purge": 1}},
            {
                "schema_version": 1,
                "name": "test",
                "partitions": {"compute": {"max_nodes": 0}},
            },
            {"schema_version": 1, "name": "test", "defaults": {"mail-user": "private"}},
        ):
            with (
                self.subTest(mapping=mapping),
                self.assertRaises((TypeError, ValueError)),
            ):
                _ = ClusterProfile.from_dict(mapping)
        for log_directory in (
            "logs with spaces",
            'logs"quote',
            "logs#comment",
            "logs\nline",
        ):
            with self.subTest(log_directory=log_directory), self.assertRaises(ValueError):
                _ = SlurmConfig(log_directory=Path(log_directory))
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "bad.toml"
            _ = path.write_text("[unterminated")
            with self.assertRaises(ValueError):
                _ = ClusterProfile.from_path(path)
            with self.assertRaises(FileNotFoundError):
                _ = ClusterProfile.from_path(path.with_name("missing.toml"))


class ScientificSpecificationTests(unittest.TestCase):
    def test_supported_ensembles_and_compound_inference(self) -> None:
        for name in ("GOE", "GUE", "GSE", "BdGC", "BdGD", "Poisson", "SYK"):
            with self.subTest(ensemble=name), no_sampling():
                ensemble: dict[str, object] = {
                    "name": name,
                    "N": 8,
                    "max_degree": 0,
                    "seed": 123,
                    "dtype": "complex64",
                }
                if name == "SYK":
                    ensemble.update(q=4, parity=True)
                for family in ("spectra", "resonances", "time-delay-statistics"):
                    spec = ScientificSpec.create(
                        simulation=family,
                        ensemble=ensemble,
                        compound=None
                        if family in ("spectra", "resonances")
                        else {"Nf": 2},
                        simulation_arguments={}
                        if family == "spectra"
                        else SIMULATION_ARGUMENTS[family],
                        realizs=4,
                        tasks=2,
                        plot=False,
                    )
                    restored = ScientificSpec.from_json(spec.to_json())
                    if family in ("spectra", "resonances"):
                        self.assertEqual(restored.manifest.plan(), spec.manifest.plan())
                        self.assertEqual(
                            restored.manifest.plan().generation.precision, "float32"
                        )
                        self.assertEqual(restored.assigned_indices(0), (1, 2))
                        continue
                    simulation = restored.create_simulation(rank=0)
                    self.assertEqual(
                        simulation.manifest.dtype,
                        {"real": "float32", "complex": "complex64"},
                    )
                    self.assertEqual(
                        simulation.manifest.configuration,
                        spec.create_simulation(rank=0).manifest.configuration,
                    )

    def test_literal_mappings_and_alias_collisions(self) -> None:
        self.assertEqual(parse_mapping('{"name": "GOE"}', label="test"), {"name": "GOE"})
        self.assertEqual(
            parse_mapping("{'name': 'SYK', 'parity': True}", label="test")["parity"], True
        )
        for value in ("[1,2]", "{1: 2}", "dict(name='GOE')", "__import__('os').getcwd()"):
            with self.subTest(value=value), self.assertRaises((TypeError, ValueError)):
                _ = parse_mapping(value, label="test")
        ensembles: tuple[dict[str, object], ...] = (
            {"name": "GOE", "type": "GOE", "N": 8},
            {"name": "GOE", "N": 8, "num_majoranas": 8},
            {"name": "GOE", "N": 8, "seed": True},
            {"name": "GOE", "N": 8, "seed": -1},
            {"name": "GOE", "N": 8, "seed": []},
        )
        for ensemble in ensembles:
            with (
                self.subTest(ensemble=ensemble),
                self.assertRaises((TypeError, ValueError)),
            ):
                _ = ScientificSpec.create(
                    simulation="spectra",
                    ensemble=ensemble,
                    simulation_arguments={},
                    realizs=4,
                    tasks=2,
                )

    def test_manifest_round_trips_and_partitions_one_sequence_without_sampling(
        self,
    ) -> None:
        for family in SIMULATION_ARGUMENTS:
            with self.subTest(family=family), no_sampling():
                spec = create_spec(Path("unused"), family=family, ensemble="SYK")
                restored = ScientificSpec.from_json(spec.to_json())
                self.assertEqual(restored, spec)
                self.assertEqual(restored.total_realizs, 4)
                if family in ("resonances", "transmission"):
                    plan = restored.manifest.plan()
                    self.assertEqual(plan.generation.precision, "float64")
                    self.assertEqual(plan.generation.law, "SYK")
                    self.assertEqual(plan.sequence, spec.manifest.plan().sequence)
                    for rank in (0, 1):
                        self.assertEqual(
                            restored.assigned_indices(rank), (1 + 2 * rank, 2 + 2 * rank)
                        )
                    for rank in (-1, 2, True):
                        with (
                            self.subTest(rank=rank),
                            self.assertRaises((TypeError, ValueError)),
                        ):
                            spec.assigned_indices(rank)
                    continue
                self.assertEqual(
                    restored.manifest.dtype, {"real": "float64", "complex": "complex128"}
                )
                initial = deepcopy(spec.manifest.rng)
                for rank in (0, 1):
                    simulation = restored.create_simulation(rank=rank)
                    self.assertEqual(simulation.manifest.rng, initial)
                    self.assertEqual(
                        simulation.manifest.configuration["parameters"]["indices"],
                        [1 + 2 * rank, 2 + 2 * rank],
                    )
                    self.assertEqual(simulation.realizs, 2)
                    self.assertEqual(simulation.execution_state, ExecutionState.NEW)
                self.assertEqual(spec.manifest.rng, initial)
                self.assertNotEqual(spec.assigned_indices(0), spec.assigned_indices(1))
                self.assertEqual(spec.create_simulation().realizs, 4)
            for rank in (-1, 2, True):
                with self.subTest(rank=rank), self.assertRaises((TypeError, ValueError)):
                    _ = spec.assigned_indices(rank)

    def test_explicit_seed_is_required_and_degree_zero_is_supported(self) -> None:
        with no_sampling():
            with self.assertRaises((TypeError, ValueError)):
                ScientificSpec.create(
                    simulation="spectra",
                    ensemble={"name": "GSE", "N": 8, "max_degree": 0},
                    simulation_arguments={},
                    realizs=1,
                    tasks=1,
                )
            spec = ScientificSpec.create(
                simulation="spectra",
                ensemble={"name": "GSE", "N": 8, "max_degree": 0, "seed": 0},
                simulation_arguments={},
                realizs=1,
                tasks=1,
                plot=False,
            )
            self.assertEqual(spec.manifest.plan().sequence.master_seed, 0)
            self.assertEqual(spec.manifest.ensemble["max_degree"], 0)
            self.assertEqual(spec.manifest.plan().coordinate, "raw")

    def test_invalid_scientific_inputs_fail_before_script_creation(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            cases: tuple[tuple[str, dict[str, object] | None, dict[str, object]], ...] = (
                ("spectra", None, {"unknown": 1}),
                ("time-delay-statistics", {"Nf": 2}, {}),
                (
                    "widths",
                    None,
                    dict(
                        fields=["energies", "intensity"],
                        coordinate="raw",
                        contacts=np.eye(8),
                        states=[0],
                        channels=[8],
                        multipliers=[1.0],
                        totals=False,
                    ),
                ),
                (
                    "transmission",
                    None,
                    SIMULATION_ARGUMENTS["transmission"] | {"columns": [0, 0]},
                ),
                ("resonance-statistics", {"Nf": 1}, {}),
                ("resonances", None, {}),
                (
                    "resonances",
                    None,
                    SIMULATION_ARGUMENTS["resonances"]
                    | {"power": {"times": [0.0, -1.0]}},
                ),
            )
            for family, compound, arguments in cases:
                with (
                    self.subTest(family=family),
                    self.assertRaises((TypeError, ValueError)),
                ):
                    _ = ScientificSpec.create(
                        simulation=family,
                        ensemble={
                            "name": "SYK",
                            "N": 8,
                            "q": 4,
                            "parity": True,
                            "seed": 123,
                        },
                        compound=compound,
                        simulation_arguments=arguments,
                        realizs=4,
                        tasks=2,
                        directory=directory,
                    )
            self.assertEqual(list(directory.iterdir()), [])

    def test_serialized_specification_rejects_inconsistent_records(self) -> None:
        spec = create_spec(Path("unused"))
        repartitioned = attrs.evolve(spec, tasks=3)
        self.assertEqual(repartitioned.manifest, spec.manifest)
        self.assertEqual(repartitioned.total_realizs, spec.total_realizs)
        mutations: tuple[Callable[[dict[str, object]], object], ...] = (
            lambda value: value.update(tasks=True),
            lambda value: value.update(tasks=0),
            lambda value: value.update(extra=1),
            lambda value: value.pop("plot"),
            lambda value: value.update(plot_arguments={"unexpected": 1}),
            lambda value: cast(dict[str, object], value["manifest"]).update(
                dtype={"real": "float32", "complex": "complex64"}
            ),
            lambda value: cast(dict[str, object], value["manifest"]).update(
                execution={"execution_state": "complete"}
            ),
            lambda value: cast(dict[str, object], value["manifest"]).update(
                rng={"seed": 789}
            ),
        )
        for mutate in mutations:
            value = spec.to_dict()
            _ = mutate(value)
            with self.subTest(value=value), self.assertRaises((TypeError, ValueError)):
                _ = ScientificSpec.from_dict(value)


class SlurmScriptTests(unittest.TestCase):
    def test_scripts_quote_arguments_and_resolve_optional_setup(self) -> None:
        spec = create_spec(Path("output's $directory; with spaces"))
        config = SlurmConfig(
            tasks_per_node=2,
            module_purge=True,
            modules=("python/3.14",),
            conda_env="rmtpy-env",
            cpu_bind="verbose,cores",
            use_numactl=True,
            numa_policy="0,1",
        )
        script = render_job_script(spec, config)
        self.assertIn("#SBATCH --ntasks=2", script)
        self.assertIn(
            "module purge\nmodule load python/3.14\nconda activate rmtpy-env", script
        )
        self.assertIn(
            "srun --cpu-bind=verbose,cores numactl --preferred-many=0,1", script
        )
        self.assertNotIn("--mail-user", script)
        self.assertIn("conda deactivate", script)
        _ = subprocess.run(
            ["bash", "-n"], input=script, text=True, check=True, capture_output=True
        )
        with self.assertRaises(ValueError):
            _ = render_job_script(spec, SlurmConfig())
        generic_script = render_job_script(spec, SlurmConfig(tasks_per_node=2))
        for command in (
            "module purge",
            "module load",
            "conda activate",
            "numactl",
            "--cpu-bind",
            "#SBATCH --partition",
        ):
            self.assertNotIn(command, generic_script)

    def test_cli_preserves_resource_layout_and_protects_scripts(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            arguments = build_parser().parse_args(
                [
                    "--simulation",
                    "spectra",
                    "--ensemble",
                    "{'name':'GOE','N':8,'max_degree':0,'seed':123}",
                    "--realizs",
                    "4",
                    "--nodes",
                    "16",
                    "--tasks-per-node",
                    "16",
                    "--cpus-per-task",
                    "6",
                    "--output",
                    str(directory / "jobs" / "test.slurm"),
                    "--log-directory",
                    str(directory / "logs"),
                    "--no-plot",
                ],
                namespace=SlurmArguments(),
            )
            with no_sampling():
                destination = generate_from_arguments(arguments)
            script = destination.read_text()
            self.assertIn("#SBATCH --ntasks=256", script)
            self.assertIn('"realizs":4', script)
            self.assertTrue(destination.stat().st_mode & 0o100)
            with self.assertRaises(FileExistsError):
                _ = write_job_script(
                    destination, "replacement", log_directory=directory / "logs"
                )
            self.assertEqual(destination.read_text(), script)
            _ = write_job_script(
                destination, "replacement\n", log_directory=directory / "logs", force=True
            )
            self.assertEqual(destination.read_text(), "replacement\n")

    def test_cli_assigns_explicit_sparse_indices_without_changing_seed(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            arguments = build_parser().parse_args(
                [
                    "--simulation",
                    "spectra",
                    "--ensemble",
                    "{'name':'GOE','N':8,'max_degree':0,'seed':123,'stream':9}",
                    "--indices",
                    "12",
                    "6",
                    "9",
                    "--tasks-per-node",
                    "2",
                    "--output",
                    str(directory / "explicit.slurm"),
                    "--no-plot",
                    "--log-directory",
                    str(directory / "logs"),
                ],
                namespace=SlurmArguments(),
            )
            with no_sampling():
                script = generate_from_arguments(arguments).read_text()
            spec = ScientificSpec.from_json(
                next(line for line in script.splitlines() if line.startswith("{"))
            )
            self.assertEqual(spec.assigned_indices(0), (6, 9))
            self.assertEqual(spec.assigned_indices(1), (12,))
            sequence = spec.manifest.plan().sequence
            self.assertEqual((sequence.master_seed, sequence.stream), (123, 9))

    def test_fresh_process_entrypoints_import_and_show_help(self) -> None:
        for module in ("slurm", "slurm.runtime"):
            result = subprocess.run(
                [sys.executable, "-m", module, "--help"],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("usage:", result.stdout)


class DistributedRuntimeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(mock_references())

    def test_generated_script_executes_all_three_stages(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            spec = create_spec(
                directory / "result's $directory; literal", ensemble="GSE", max_degree=0
            )
            destination = generated_job(spec, job_id="offline-test")
            restored = Simulation.load(destination)
            self.assertEqual(restored.realizs, 4)
            self.assertEqual(restored.manifest.configuration, spec.manifest.configuration)
            self.assertFalse(
                (Path(spec.directory) / ".rmtpy-slurm" / "offline-test").exists()
            )

    def test_families_merge_the_expected_sequence(self) -> None:
        self.enterContext(patch.dict(os.environ, SLURM_JOB_ID="offline-test"))
        for family in SIMULATION_ARGUMENTS:
            with self.subTest(family=family), tempfile.TemporaryDirectory() as root:
                directory = Path(root)
                spec = create_spec(directory / "results", family=family, ensemble="SYK")
                workspace = prepare_workspace(directory / "workspace", spec)
                self.assertEqual(load_spec(workspace), spec)
                _ = run_ranks(workspace)
                if family in ("resonances", "transmission"):
                    from tests.test_state_workers import compare_rows

                    serial = api.sample(
                        spec.manifest.plan(), indices=spec.indices, workers=1
                    )
                    with (
                        no_sampling(),
                        patch("rmtpy.sampling.draw", side_effect=AssertionError),
                        patch(
                            "rmtpy.families.resonances.solve", side_effect=AssertionError
                        ),
                    ):
                        destination = merge_production(workspace)
                        saved = api.load(destination.name, store=spec.directory)
                    self.assertFalse(workspace.exists())
                    self.assertEqual(saved.plan, spec.manifest.plan())
                    self.assertEqual(
                        saved.membership, tuple((123, 456, i) for i in range(1, 5))
                    )
                    self.assertTrue(saved.valid.all())
                    for receipt in saved.receipts:
                        self.assertEqual(
                            json.loads(receipt.attempt)["job_id"], "offline-test"
                        )
                    compare_rows(saved, serial)
                    if family == "transmission":
                        np.testing.assert_array_equal(saved.amplitudes, serial.amplitudes)
                    continue
                policy = cast(
                    dict[str, object], spec.manifest.configuration["parameters"]
                ).get("compute_theory")
                expected = Simulation.aggregate(
                    workspace / PRODUCTION_DIRECTORY_NAME,
                    compute_theory=cast(bool | None, policy),
                )
                with no_sampling():
                    destination = merge_production(workspace)
                    restored = Simulation.load(destination)
                self.assertFalse(workspace.exists())
                self.assertEqual(restored.realizs, 4)
                self.assertEqual(
                    restored.manifest.configuration, spec.manifest.configuration
                )
                self.assertEqual(restored.manifest.dtype, spec.manifest.dtype)
                (sequence,) = restored.manifest.rng["sequences"]
                self.assertEqual((sequence["seed"], sequence["stream"]), (123, 456))
                self.assertEqual(
                    [draw["index"] for draw in sequence["draws"]], [1, 2, 3, 4]
                )
                self.assertEqual(restored.execution_state, ExecutionState.COMPLETE)
                distributed = cast(
                    dict[str, object], restored.manifest.execution["distributed"]
                )
                self.assertEqual(distributed["job_id"], "offline-test")
                self.assertEqual(distributed["total_realizs"], 4)
                for original, loaded in zip(expected, restored, strict=True):
                    self.assertEqual(loaded.realizs, 4)
                    for field in cast(AttrsFields, attrs.fields(type(original))):
                        np.testing.assert_array_equal(
                            cast(object, getattr(loaded, field.name)),
                            cast(object, getattr(original, field.name)),
                        )

    def test_rank_environment_and_exclusive_claims_precede_sampling(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            workspace = prepare_workspace(
                Path(root) / "workspace",
                create_spec(Path(root) / "results", max_degree=0),
            )
            with self.assertRaises(FileExistsError):
                _ = prepare_workspace(workspace, load_spec(workspace))
            for environment in (
                {},
                {"SLURM_PROCID": "0", "SLURM_NTASKS": "1"},
                {"SLURM_PROCID": "2", "SLURM_NTASKS": "2"},
            ):
                with (
                    patch.dict(os.environ, environment, clear=True),
                    no_sampling(),
                    self.assertRaises((RuntimeError, ValueError)),
                ):
                    _ = run_production_rank(workspace)
            with patch.dict(os.environ, SLURM_PROCID="0", SLURM_NTASKS="2"):
                _ = run_production_rank(workspace)
                with no_sampling(), self.assertRaises(FileExistsError):
                    _ = run_production_rank(workspace)

    def test_missing_extra_and_incompatible_contributions_retain_workspace(self) -> None:
        for damage in ("missing", "extra", "configuration", "seed", "dtype", "count"):
            with self.subTest(damage=damage), tempfile.TemporaryDirectory() as root:
                directory = Path(root)
                workspace = prepare_workspace(
                    directory / "workspace",
                    create_spec(directory / "results", max_degree=0),
                )
                destinations = run_ranks(workspace)
                if damage == "missing":
                    (
                        workspace
                        / PRODUCTION_DIRECTORY_NAME
                        / "job_0_outputs"
                        / COMPLETE_MARKER
                    ).unlink()
                elif damage == "extra":
                    (workspace / PRODUCTION_DIRECTORY_NAME / "unexpected").mkdir()
                else:
                    manifest_path = destinations[0] / MANIFEST_FILE_NAME
                    manifest = json_mapping(manifest_path.read_text())
                    if damage == "configuration":
                        parameters = cast(
                            dict[str, object],
                            cast(dict[str, object], manifest["configuration"])[
                                "parameters"
                            ],
                        )
                        parameters["energies"] = [1.0, 2.0]
                    elif damage == "seed":
                        manifest["rng"]["sequences"][0]["seed"] = 7
                    elif damage == "dtype":
                        manifest["dtype"] = {"real": "float32", "complex": "complex64"}
                    else:
                        parameters = cast(
                            dict[str, object],
                            cast(dict[str, object], manifest["configuration"])[
                                "parameters"
                            ],
                        )
                        parameters["realizs"] = 1
                    _ = manifest_path.write_text(json.dumps(manifest))
                with self.assertRaises(ValueError):
                    _ = merge_production(workspace)
                self.assertTrue(workspace.exists())
                self.assertFalse((directory / "results").exists())

    def test_rank_validation_precedes_aggregation(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            workspace = prepare_workspace(
                directory / "workspace", create_spec(directory / "results", max_degree=0)
            )
            _ = run_ranks(workspace)
            (
                workspace / PRODUCTION_DIRECTORY_NAME / "job_1_outputs" / COMPLETE_MARKER
            ).unlink()
            with (
                patch.object(
                    Simulation, "aggregate", side_effect=AssertionError("Early merge")
                ) as aggregate,
                self.assertRaisesRegex(ValueError, "rank 1 did not complete"),
            ):
                _ = merge_production(workspace)
            aggregate.assert_not_called()
            self.assertTrue(workspace.is_dir())
            self.assertFalse((directory / "results").exists())

    def test_save_and_plot_failures_retain_contributions(self) -> None:
        for stage in ("save", "plot"):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as root:
                directory = Path(root)
                spec = create_spec(directory / "results", max_degree=0, plot=True)
                workspace = prepare_workspace(directory / "workspace", spec)
                _ = run_ranks(workspace)
                with (
                    patch.object(
                        spec.manifest.simulation_class,
                        "_save" if stage == "save" else stage,
                        side_effect=RuntimeError(stage),
                    ),
                    self.assertRaises(RuntimeError),
                ):
                    _ = merge_production(workspace)
                self.assertTrue(workspace.exists())
                self.assertEqual(
                    len(tuple((directory / "results").rglob(MANIFEST_FILE_NAME))),
                    int(stage == "plot"),
                )

    def test_time_delay_overlay_is_only_passed_to_plotting(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            spec = create_spec(
                directory / "results",
                family="time-delay-statistics",
                plot=True,
                max_degree=0,
            )
            overlay = {"store": str(directory / "spectral"), "estimates": ["a" * 64]}
            spec = attrs.evolve(spec, plot_arguments={"spectral_overlay": overlay})
            workspace = prepare_workspace(directory / "workspace", spec)
            _ = run_ranks(workspace)
            with (
                patch.object(TimeDelayStatisticsSimulation, "plot") as plot,
                no_sampling(),
            ):
                destination = merge_production(workspace)
            plot.assert_called_once_with(destination, spectral_overlay=overlay)

    def test_unmarked_workspace_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            _ = (directory / SPEC_FILE_NAME).write_text("{}")
            with self.assertRaises(ValueError):
                _ = load_spec(directory)
            self.assertFalse((directory / WORKSPACE_MARKER).exists())


class SweepConfigurationTests(unittest.TestCase):
    def test_transmission_requires_correlation_selection(self):
        for pair in ([0, 0, 1], [0, 1, 0, 2]):
            with self.assertRaises(ValueError):
                ScientificSpec.create(
                    simulation="transmission",
                    ensemble=dict(name="GOE", N=8, seed=4, max_degree=0),
                    simulation_arguments=SIMULATION_ARGUMENTS["transmission"]
                    | {"pairs": [pair]},
                    realizs=6,
                    tasks=2,
                )

    def test_slurm_registers_and_serializes_simulation_level_inputs(self):
        request = ScientificSpec.create(
            simulation="transmission",
            ensemble=dict(name="GUE", N=8, seed=4, max_degree=0),
            simulation_arguments=SIMULATION_ARGUMENTS["transmission"]
            | {"multipliers": [10, 1, 0.1], "tile": 2},
            realizs=6,
            tasks=2,
            plot=False,
        )
        plan = ScientificSpec.from_json(request.to_json()).manifest.plan()
        self.assertEqual(plan.multipliers, (10.0, 1.0, 0.1))
        self.assertEqual(plan.tile, 2)
        self.assertEqual(plan.pairs, ((0, 0, 0, 0),))
        for family, args in (
            (
                "time-delay-statistics",
                dict(
                    energies=[0.0],
                    raw_log_delay_range=[-3, 3],
                    delay_num_bins=40,
                ),
            ),
            (
                "scattering-correlations",
                dict(
                    correlation_indices=[[0, 0, 0, 0]],
                    epsilon_over_gamma_w=[0.0, 1.0],
                    absorption=0.2,
                    inelastic_indices=[],
                    jackknife_blocks=3,
                ),
            ),
        ):
            spec = ScientificSpec.create(
                simulation=family,
                ensemble=dict(name="GUE", N=8, seed=4, max_degree=0),
                compound=dict(Nf=1, v=0.8),
                simulation_arguments=dict(coupling_multipliers=[10, 1, 0.1], **args),
                realizs=6,
                tasks=2,
                plot=False,
            )
            simulation = spec.manifest.create_simulation()
            self.assertEqual(simulation.realizs, 6)
            assert isinstance(simulation, CouplingSweepSimulation)
            self.assertEqual(tuple(simulation.results), (10, 1, 0.1))
            if family == "time-delay-statistics":
                self.assertFalse(hasattr(simulation, "raw_linear_delay_range"))
                self.assertFalse(hasattr(simulation, "unfolded_linear_delay_range"))
            self.assertNotIn(
                "coupling_multipliers",
                manifest_section(
                    spec.manifest.configuration, "parameters", "compound", "parameters"
                ),
            )


if __name__ == "__main__":
    _ = unittest.main()
