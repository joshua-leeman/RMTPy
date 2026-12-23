import json
import logging
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from rmtpy import api, draws, solves
from rmtpy.draws import Sequence
from rmtpy.families import resonances
from rmtpy.sampling import partition
from rmtpy.simulations import Simulation
from rmtpy.simulations.elastic_enhancement_factor import ElasticEnhancementFactorData
from rmtpy.simulations.enums import ExecutionState
from slurm import runtime
from slurm.configuration import ScientificSpec

from .test_indexed_generation import reference_goe
from .test_indexed_scheduler import generated_job

POINTS = (
    "mean_s",
    "transmission_coefficients",
    "transmission_coefficients_plugin",
    "total_transmission",
    "total_transmission_plugin",
    "enhancement_factor",
    "enhancement_factor_plugin",
    "group_amplitude_mean",
    "group_diagonal_mean",
)
ERRORS = ("enhancement_standard_error", "total_transmission_standard_error")
STRENGTHS = (0.25, 0.7)
CONTROL_INDICES = range(1, 13)


def fixture(root, tasks=1, indices=CONTROL_INDICES, stream=0, strengths=STRENGTHS):
    return ScientificSpec.create(
        simulation="elastic-enhancement-factor",
        ensemble=dict(name="GOE", N=8, max_degree=0, seed=231, stream=stream),
        compound=dict(Nf=1, v=0.7),
        simulation_arguments=dict(
            coupling_multipliers=list(strengths),
            channel_pairs=[[0, 1]],
            jackknife_blocks=4,
            ericson_t=[0.0, 1.0, 2.0, 4.0],
            theory_coupling_multipliers=sorted(strengths),
            theory_inner_order=8,
            theory_inner_mode="fixed",
            compute_theory=False,
        ),
        indices=indices,
        tasks=tasks,
        directory=root,
        plot=False,
    )


def capture(simulation):
    matrices, scattering = [], []
    observe = Simulation._observe_draw
    accumulate = ElasticEnhancementFactorData.accumulate_realization

    def before_solve(run, draw):
        matrices.append(draw.matrix.copy())
        observe(run, draw)

    def record(data, amplitudes):
        values = [s.copy() for s in amplitudes]
        scattering.append(values)
        accumulate(data, values)

    with (
        patch.object(Simulation, "_observe_draw", before_solve),
        patch.object(ElasticEnhancementFactorData, "accumulate_realization", record),
    ):
        simulation.execute()
    return np.asarray(matrices), np.asarray(scattering)


def members(simulation):
    return [
        (s["seed"], s["stream"], draw)
        for s in simulation.manifest.rng["sequences"]
        for draw in s["draws"]
    ]


def direct_amplitudes(H, W):
    system = -H + 0.5j * W @ W.conj().T
    X = np.linalg.solve(system, W)
    residual = np.linalg.norm(system @ X - W) / (
        np.linalg.norm(system) * np.linalg.norm(X) + np.linalg.norm(W)
    )
    return np.eye(W.shape[1]) - 1j * W.conj().T @ X, np.linalg.cond(system), residual


def explicit_statistics(amplitudes):
    n = len(amplitudes)
    groups = np.arange(n) % 4
    sizes = np.bincount(groups, minlength=4)
    variances = []

    def estimates(rows):
        count = len(rows)
        diagonals = np.diagonal(rows, axis1=-2, axis2=-1)
        distinct = ~np.eye(count, dtype=bool)
        pairs = (diagonals[:, None] * diagonals[None, :].conj())[distinct]
        T = 1 - pairs.real.mean(axis=0)
        variance = np.var(rows, axis=0, ddof=1)
        variances.extend(variance[:, 0, 1])
        F = np.sqrt(variance[:, 0, 0] * variance[:, 1, 1]) / variance[:, 0, 1]
        return F, T

    plugin, T = estimates(amplitudes)
    leave = [estimates(amplitudes[groups != group]) for group in np.flatnonzero(sizes)]
    weights = sizes[sizes > 0, None] / n

    def jackknife(full, deleted):
        pseudo = (full - (1 - weights) * np.array(deleted)) / weights
        center = weights.T @ pseudo
        se = np.sqrt(weights.T @ ((pseudo - center) ** 2) / (len(deleted) - 1))
        return center[0], se[0], pseudo

    F, error, pseudo = jackknife(plugin, [f for f, _ in leave])
    _, total_error, _ = jackknife(T.sum(axis=1), [t.sum(axis=1) for _, t in leave])
    return (
        {
            "enhancement_factor": F[:, None],
            "enhancement_factor_plugin": plugin[:, None],
            "enhancement_standard_error": error[:, None],
            "transmission_coefficients": T,
            "total_transmission_standard_error": total_error,
            "group_counts": sizes,
        },
        min(variances),
        pseudo,
    )


def discrepancy(actual, expected, *, errors=False, dense=False):
    absolute, relative = (5e-11, 5e-12) if errors else (2e-11, 2e-12)
    factor = 100 if dense else 1
    np.testing.assert_array_equal(np.isfinite(actual), np.isfinite(expected))
    np.testing.assert_allclose(
        actual, expected, atol=absolute * factor, rtol=relative * factor
    )
    return float(np.nanmax(np.abs(actual - expected), initial=0.0))


def compare_results(actual, control):
    np.testing.assert_array_equal(actual.group_counts, control.group_counts)
    return [
        max(
            discrepancy(getattr(actual, key), getattr(control, key), errors=key in ERRORS)
            for key in keys
        )
        for keys in (POINTS, ERRORS)
    ]


class IndexedWorkerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def serial(self, **kwargs):
        simulation = fixture(self.root, **kwargs).create_simulation()
        H, amplitudes = capture(simulation)
        return simulation, H, amplitudes

    def test_complex_amplitudes_and_independent_reduction(self):
        run, H, amplitudes = self.serial()
        contacts = run.compound
        W = np.eye(8)[:, contacts._basis_contact_indices] * contacts.couplings
        np.testing.assert_array_equal(W, np.eye(8, 4) * np.sqrt(8))
        direct = np.empty_like(amplitudes)
        condition = residual = 0.0
        for i, matrix in enumerate(H):
            self.assertEqual(matrix.tobytes(), reference_goe(i + 1).tobytes())
            for j, a in enumerate(STRENGTHS):
                S, k, r = direct_amplitudes(matrix, a * W)
                self.assertLess(k, 1000)
                self.assertLess(r, 5e-14)
                self.assertTrue(np.isfinite(S).all())
                np.testing.assert_allclose(amplitudes[i, j], S, rtol=0, atol=2e-11)
                direct[i, j] = S
                condition, residual = max(condition, k), max(residual, r)
        expected, smallest, pseudo = explicit_statistics(direct)
        self.assertGreater(smallest, 1e-6)
        diffs = {
            key: discrepancy(
                getattr(run.data, key), value, errors=key in ERRORS, dense=True
            )
            for key, value in expected.items()
        }
        _, _, measured = explicit_statistics(amplitudes)
        contrast = np.diff(pseudo, axis=1)
        paired_se = contrast.std(ddof=1) / 2
        discrepancy(
            np.diff(measured, axis=1).std(ddof=1) / 2, paired_se, errors=True, dense=True
        )
        discrepancy(
            np.diff(run.data.enhancement_factor[:, 0]), contrast.mean(axis=0), dense=True
        )
        logging.info(
            "physics %s",
            json.dumps(
                dict(
                    draws=len(H),
                    amplitudes=direct.size,
                    contacts=W.tolist(),
                    condition=condition,
                    residual=residual,
                    smallest_variance=smallest,
                    max_amplitude_error=float(np.max(np.abs(direct - amplitudes))),
                    paired_difference=float(contrast.mean()),
                    paired_se=float(paired_se),
                    errors=diffs,
                    F=run.data.enhancement_factor.tolist(),
                    SE=run.data.enhancement_standard_error.tolist(),
                )
            ),
        )

    def test_hand_solved_sign_and_scale(self):
        H = np.diag([0.0, 0.0, 2.0, -3.0])
        H[0, 1] = H[1, 0] = 1
        W = np.eye(4, 2) * [1, 2]
        levels, V = np.linalg.eigh(H)
        columns = V.T @ W
        workspace = solves.ChannelWorkspace((1, 2, 2), np.dtype(complex))
        K = solves.reactions(levels, columns, energies=np.zeros(1), workspace=workspace)
        for a, x, y in [(0.5, 15, 8), (1, 0, 17), (2, -15, 8)]:
            expected = np.array([[x, 1j * y], [1j * y, x]]) / 17
            np.testing.assert_allclose(
                solves.amplitudes(K, workspace=workspace, multiplier=a)[0],
                expected,
                rtol=0,
                atol=5e-15,
            )
            np.testing.assert_allclose(
                direct_amplitudes(H, a * W)[0], expected, rtol=0, atol=5e-15
            )

    def test_seed_231_layouts(self):
        serial, H, _ = self.serial()
        for tasks in (1, 2, 3, 4):
            for route in ("local", "slurm"):
                with self.subTest(tasks=tasks, route=route):
                    spec = fixture(
                        self.root / route, tasks=tasks, indices=range(12, 0, -1)
                    )
                    path = (
                        runtime.run_local(spec, workspace=self.root / "workspace")
                        if route == "local"
                        else generated_job(spec)
                    )
                    result = Simulation.load(path)
                    self.assertEqual(members(result), members(serial))
                    self.assertEqual(result.manifest.rng, serial.manifest.rng)
                    self.assertEqual(
                        result.manifest.configuration, spec.manifest.configuration
                    )
                    allocation = result.manifest.execution["distributed"]
                    self.assertEqual(allocation["scheduler"], route)
                    ranks = allocation["receipts"]
                    self.assertEqual(len(ranks), tasks)
                    self.assertEqual(
                        [i for rank in ranks for i in rank["observed"]],
                        list(range(1, 13)),
                    )
                    point, error = compare_results(result.data, serial.data)
                    logging.info(
                        "layout %s",
                        json.dumps(
                            dict(
                                tasks=tasks,
                                route=route,
                                inputs=len(H),
                                ranks=[rank["assigned"] for rank in ranks],
                                point=point,
                                se=error,
                            )
                        ),
                    )

    def test_delivery_vectors_and_strength_order(self):
        serial, H, amplitudes = self.serial()
        reverse, other, swapped = self.serial(
            indices=range(12, 0, -1), strengths=STRENGTHS[::-1]
        )
        single, _, one = self.serial(strengths=(0.7,))
        self.assertEqual(members(serial), members(reverse))
        self.assertEqual(members(serial), members(single))
        self.assertNotEqual(
            serial.manifest.rng["measurement"], reverse.manifest.rng["measurement"]
        )
        np.testing.assert_array_equal(H, other)
        discrepancy(amplitudes, swapped[:, ::-1])
        discrepancy(one, amplitudes[:, 1:])
        observed = []

        def collect(item):
            observed.append((item.index, item.matrix.copy()))

        list(serial.compound.ensemble.eigvals_stream(range(12, 0, -1), observe=collect))
        for index, matrix in observed:
            self.assertEqual(H[index - 1].tobytes(), matrix.tobytes())

    def pool(self, name, *items):
        directory = self.root / name
        for i, item in enumerate(reversed(items)):
            item.save(directory / f"job_{i}_outputs")
        merged = Simulation.aggregate(directory)
        return Simulation.load(merged.save(directory / "pooled"))

    def test_continue_repartition_and_nested_pool(self):
        serial, _, _ = self.serial()
        prefix, _, amplitudes = self.serial(indices=range(1, 6))
        prefix = Simulation.load(prefix.save(self.root / "prefix"))
        A, B = Sequence(231), Sequence(231, stream=1)
        tail = prefix.continue_sequence(sequence=A, count=7)
        spec = fixture(self.root / "tail", tasks=3, indices=tail.indices)
        self.assertEqual(
            [spec.assigned_indices(r) for r in range(3)], [(6, 7, 8), (9, 10), (11, 12)]
        )
        completed = Simulation.load(
            runtime.run_local(spec, workspace=self.root / "workspace")
        )
        combined = self.pool("extension", prefix, completed)
        self.assertEqual(members(combined), members(serial))
        compare_results(combined.data, serial.data)
        second, _, b = self.serial(indices=range(1, 8), stream=1)
        mixed = self.pool("mixed", prefix, second)
        self.assertEqual(members(mixed), members(prefix) + members(second))
        expected, _, _ = explicit_statistics(np.concatenate((amplitudes, b)))
        for key, value in expected.items():
            discrepancy(getattr(mixed.data, key), value, errors=key in ERRORS)
        for seq, start in ((A, 6), (B, 8)):
            extension = mixed.continue_sequence(sequence=seq, count=2)
            self.assertEqual(extension.indices, (start, start + 1))
            _, more = capture(extension)
            nested = self.pool(f"nested-{start}", mixed, extension)
            ordered = (amplitudes, more, b) if seq == A else (amplitudes, b, more)
            expected, _, _ = explicit_statistics(np.concatenate(ordered))
            for key, value in expected.items():
                discrepancy(getattr(nested.data, key), value, errors=key in ERRORS)
        for name, parent in (("nested-overlap", mixed), ("same", prefix)):
            with self.assertRaisesRegex(ValueError, "Overlapping"):
                self.pool(name, parent, prefix)
        sparse, _, _ = self.serial(indices=[1, 7, 12])
        with self.assertRaisesRegex(ValueError, "prefix"):
            sparse.continue_sequence(sequence=A, count=3)
        with self.assertRaises(ValueError):
            prefix.continue_sequence(sequence=B, count=3)

    def test_unequal_groups_sparse_allocation_and_failure(self):
        for n, p, expected in [
            (11, 4, [(1, 2, 3), (4, 5, 6), (7, 8, 9), (10, 11)]),
            (3, 5, [(1,), (2,), (3,), (), ()]),
        ]:
            self.assertEqual(
                [partition(range(n, 0, -1), tasks=p, rank=j) for j in range(p)], expected
            )
        for bad in [(True,), (0,), (1, 1), (2**64,), (-1,), ()]:
            with self.assertRaises((TypeError, ValueError)):
                partition(bad, tasks=3, rank=1)
        for tasks, rank in ((False, 0), (1, True), (2, 2), (1, -1), (0, 0)):
            with self.assertRaises((TypeError, ValueError)):
                partition([1], tasks=tasks, rank=rank)
        prefix, _, a = self.serial(indices=range(1, 6))
        tail, _, b = self.serial(indices=range(6, 12))
        joined = self.pool("unequal", prefix, tail)
        expected, _, _ = explicit_statistics(np.concatenate((a, b)))
        for key, value in expected.items():
            discrepancy(getattr(joined.data, key), value, errors=key in ERRORS)
        run = fixture(self.root, indices=[2**32 - 1, 2**32 + 1]).create_simulation()
        with (
            patch.object(draws, "draw", wraps=draws.draw) as sampled,
            patch.object(solves, "dsyev", return_value=(np.arange(8.0), np.eye(8), 17)),
            self.assertRaises(solves.SolveError),
        ):
            run.execute()
        self.assertEqual(sampled.call_count, 1)
        self.assertEqual(run.data.realizs, 0)
        self.assertEqual(run.execution_state, ExecutionState.FAILED)
        self.assertEqual(len(members(run)), 1)
        (failure,) = run.manifest.rng["failures"]
        self.assertEqual((failure["index"], failure["status"]), (2**32 - 1, 17))
        self.assertTrue(failure["reason"])
        with self.assertRaises(RuntimeError):
            run.save(self.root)

    def test_reject_failed_pole_solve_and_changed_groups(self):
        run = fixture(self.root).create_simulation()
        compound = run.compound
        plan = api.plan(
            compound.ensemble,
            "resonances",
            sequence=compound.ensemble.sequence,
            measurements=dict(
                fields=["poles"], coordinate="raw", contacts=compound, multipliers=[1.0]
            ),
        )
        with patch.object(
            resonances,
            "zgeev",
            return_value=(np.arange(8, dtype=complex), None, None, 17),
        ):
            data = api.sample(plan, indices=[19, 23], workers=1)
        saved = api.save(data, store=self.root)
        self.assertEqual([item.index for item in saved.rows], [19, 23])
        for index, row in zip((19, 23), saved.rows, strict=True):
            self.assertEqual((row.index, row.status), (index, 17))
            self.assertFalse(row.valid)
            self.assertTrue(np.isnan(row.poles).all())
            self.assertEqual(resonances.opening(row, 0).reason, "solver_status")
        run.execute()
        run.data.group_counts[:2] = [2, 4]
        with self.assertRaisesRegex(ValueError, "group counts"):
            run.save(self.root)
        other = fixture(self.root).create_simulation()
        with (
            patch.dict("os.environ", OMP_NUM_THREADS="3"),
            self.assertRaisesRegex(ValueError, "environment"),
        ):
            other.execute()
        self.assertEqual(members(other), [])

    def test_preserve_environments_reject_substitution_and_copies(self):
        first, _, _ = self.serial(indices=(1, 2, 3))
        folder = self.root / "copies"
        source = first.save(folder / "job_0_outputs")
        shutil.copytree(source, folder / "job_99_outputs")
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            Simulation.aggregate(folder)
        with patch.dict("os.environ", OMP_NUM_THREADS="2"):
            second, _, _ = self.serial(indices=(4, 5, 6))
            independent, _, _ = self.serial(indices=(1, 2, 3), stream=4)
            with self.assertRaisesRegex(ValueError, "environment"):
                first.continue_sequence(sequence=Sequence(231), count=3)
        with self.assertRaisesRegex(ValueError, "environments"):
            self.pool("conflict", first, second)
        combined = self.pool("separate", independent, first)
        self.assertNotEqual(
            *[s["environment"] for s in combined.manifest.rng["sequences"]]
        )
        with self.assertRaisesRegex(ValueError, "environment"):
            combined.continue_sequence(sequence=Sequence(231, stream=4), count=1)
        with (
            patch.dict(
                first.manifest.configuration["parameters"], channel_pairs=[[1, 2]]
            ),
            self.assertRaisesRegex(ValueError, "original measurement"),
        ):
            first.continue_sequence(sequence=Sequence(231), count=1)
        draw = first.manifest.rng["sequences"][0]["draws"][0]
        with (
            patch.dict(draw, fingerprint="0" * 64),
            self.assertRaisesRegex(ValueError, "sample identity"),
        ):
            first.continue_sequence(sequence=Sequence(231), count=1)
        other = second.save(self.root / "other")
        shutil.copyfile(other / second.data.to_path, source / first.data.to_path)
        with self.assertRaisesRegex(ValueError, "payload"):
            Simulation.load(source)
