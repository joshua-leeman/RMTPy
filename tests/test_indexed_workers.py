import json
import logging
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from rmtpy import api, sampling, solves
from rmtpy.draws import Sequence
from rmtpy.families import resonances
from rmtpy.sampling import partition
from slurm import runtime
from slurm.configuration import ScientificSpec

from .test_indexed_generation import reference_goe
from .test_indexed_scheduler import generated_job

ERRORS = ("se", "sum_T_se")
STRENGTHS = (0.25, 0.7)
CONTROL_INDICES = range(1, 13)


def fixture(root, tasks=1, indices=CONTROL_INDICES, stream=0, strengths=STRENGTHS):
    return ScientificSpec.create(
        simulation="enhancement",
        ensemble=dict(name="GOE", N=8, max_degree=0, seed=231, stream=stream),
        simulation_arguments=dict(
            fields=["amplitudes"],
            coordinate="raw",
            contacts=np.eye(8, 4) * np.sqrt(8.0),
            multipliers=list(strengths),
            directions=[[0, 1]],
            slots=list(np.ndindex(4, 4)),
        ),
        indices=indices,
        tasks=tasks,
        directory=root,
        plot=False,
    )


def capture(spec):
    matrices = []
    original = sampling.draw

    def observe(*args, **kwargs):
        draw = original(*args, **kwargs)
        matrices.append(draw.matrix.copy())
        return draw

    with patch.object(sampling, "draw", side_effect=observe):
        run = api.save(
            api.sample(spec.manifest.plan(), indices=spec.indices, workers=1),
            store=spec.directory,
        )
    return (
        run,
        np.array(matrices),
        run.amplitudes[:, :, 0, 0].reshape(len(matrices), -1, 4, 4),
    )


def estimates(run):
    return api.estimate(
        run,
        statistic=dict(kind="enhancement", groups=4, contrast=(1, 0)),
        uncertainty="delete_group",
    ).values


def members(run):
    return [
        (key, row.fingerprint) for key, row in zip(run.membership, run.rows, strict=True)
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
            "F": F[:, None],
            "plugin": plugin[:, None],
            "se": error[:, None],
            "T": T,
            "sum_T_se": total_error,
            "sizes": np.broadcast_to(sizes[:, None, None], (4, amplitudes.shape[1], 1)),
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
    a, b = estimates(actual), estimates(control)
    np.testing.assert_array_equal(a["sizes"], b["sizes"])
    return [
        max(discrepancy(a[k], b[k], errors=k in ERRORS) for k in keys)
        for keys in (
            ("F", "mean", "T", "plugin", "sum_T", "T_plugin", "pseudovalues"),
            ERRORS,
        )
    ]


class IndexedWorkerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def serial(self, **kwargs):
        return capture(fixture(self.root, **kwargs))

    def test_complex_amplitudes_and_independent_reduction(self):
        run, H, amplitudes = self.serial()
        W = run.plan.contacts.matrix
        data = estimates(run)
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
            key: discrepancy(data[key], value, errors=key in ERRORS, dense=True)
            for key, value in expected.items()
        }
        _, _, measured = explicit_statistics(amplitudes)
        contrast = np.diff(pseudo, axis=1)
        paired_se = contrast.std(ddof=1) / 2
        discrepancy(
            np.diff(measured, axis=1).std(ddof=1) / 2, paired_se, errors=True, dense=True
        )
        discrepancy(np.diff(data["F"][:, 0]), contrast.mean(axis=0), dense=True)
        discrepancy(data["difference_se"], np.array([paired_se]), errors=True, dense=True)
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
                    F=data["F"].tolist(),
                    SE=data["se"].tolist(),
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
                    result = api.load(path.name, store=spec.directory)
                    self.assertEqual(members(result), members(serial))
                    self.assertEqual(result.plan, spec.manifest.plan())
                    ranks = result.receipts
                    self.assertEqual(len(ranks), tasks)
                    self.assertEqual(
                        [i for rank in ranks for i in rank.indices],
                        list(range(1, 13)),
                    )
                    point, error = compare_results(result, serial)
                    logging.info(
                        "layout %s",
                        json.dumps(
                            dict(
                                tasks=tasks,
                                route=route,
                                inputs=len(H),
                                ranks=[rank.indices for rank in ranks],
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
        self.assertNotEqual(serial.plan.measurement_id, reverse.plan.measurement_id)
        np.testing.assert_array_equal(H, other)
        discrepancy(amplitudes, swapped[:, ::-1])
        discrepancy(one, amplitudes[:, 1:])
        observed = []

        def collect(item):
            observed.append((item.index, item.matrix.copy()))

        from rmtpy.ensembles import GOE

        list(
            GOE(
                num_majoranas=8, seed=231, max_spectral_polynomial_degree=0
            ).eigvals_stream(range(12, 0, -1), observe=collect)
        )
        for index, matrix in observed:
            self.assertEqual(H[index - 1].tobytes(), matrix.tobytes())

    def pool(self, name, *items):
        return api.save(api.pool(reversed(items)), store=self.root / name)

    def test_continue_repartition_and_nested_pool(self):
        serial, _, _ = self.serial()
        prefix, _, amplitudes = self.serial(indices=range(1, 6))
        A, B = Sequence(231), Sequence(231, stream=1)
        tail = api.continue_sequence(prefix, sequence=A, count=7)
        spec = fixture(self.root / "tail", tasks=3, indices=tail.allocations[0].indices)
        self.assertEqual(
            [spec.assigned_indices(r) for r in range(3)], [(6, 7, 8), (9, 10), (11, 12)]
        )
        completed = api.load(
            runtime.run_local(spec, workspace=self.root / "workspace").name,
            store=spec.directory,
        )
        np.testing.assert_array_equal(completed.amplitudes, tail.amplitudes)
        combined = self.pool("extension", prefix, completed)
        self.assertEqual(members(combined), members(serial))
        compare_results(combined, serial)
        second, _, b = self.serial(indices=range(1, 8), stream=1)
        mixed = self.pool("mixed", prefix, second)
        self.assertEqual(members(mixed), members(prefix) + members(second))
        expected, _, _ = explicit_statistics(np.concatenate((amplitudes, b)))
        for key, value in expected.items():
            discrepancy(estimates(mixed)[key], value, errors=key in ERRORS)
        for seq, start in ((A, 6), (B, 8)):
            extension = api.continue_sequence(mixed, sequence=seq, count=2)
            self.assertEqual(extension.allocations[0].indices, (start, start + 1))
            more = extension.amplitudes[:, :, 0, 0].reshape(2, 2, 4, 4)
            nested = self.pool(f"nested-{start}", mixed, extension)
            ordered = (amplitudes, more, b) if seq == A else (amplitudes, b, more)
            expected, _, _ = explicit_statistics(np.concatenate(ordered))
            for key, value in expected.items():
                discrepancy(estimates(nested)[key], value, errors=key in ERRORS)
        for name, parent in (("nested-overlap", mixed), ("same", prefix)):
            with self.assertRaises(ValueError):
                self.pool(name, parent, prefix)
        sparse, _, _ = self.serial(indices=[1, 7, 12])
        with self.assertRaisesRegex(ValueError, "prefix"):
            api.continue_sequence(sparse, sequence=A, count=3)
        with self.assertRaises(ValueError):
            api.continue_sequence(prefix, sequence=B, count=3)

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
            discrepancy(estimates(joined)[key], value, errors=key in ERRORS)
        with patch.object(solves, "dsyev", return_value=(np.arange(8.0), np.eye(8), 17)):
            failed, _, _ = self.serial(indices=[2**32 - 1, 2**32 + 1])
        self.assertEqual([r.status for r in failed.rows], [17, 17])
        self.assertTrue(np.isnan(failed.amplitudes).all())
        self.assertFalse(failed.valid.any())

    def test_reject_failed_pole_solve_and_changed_groups(self):
        from rmtpy.compounds import CompoundEnsemble
        from rmtpy.ensembles import GOE

        compound = CompoundEnsemble(
            ensemble=GOE(num_majoranas=8, seed=231), num_free_complex_fermions=1
        )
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
        run, _, _ = self.serial()
        statistic = api.estimate(
            run, statistic=dict(kind="enhancement", groups=4), uncertainty="delete_group"
        )
        statistic.values["sizes"] = np.array([2, 4])
        with self.assertRaises(ValueError):
            api.attach(run, statistic)

    def test_preserve_environments_reject_substitution_and_copies(self):
        from dataclasses import replace

        first, _, _ = self.serial(indices=(1, 2, 3))
        with self.assertRaises(ValueError):
            self.pool("overlap", first, first)
        with patch.dict("os.environ", OMP_NUM_THREADS="2"):
            second, _, _ = self.serial(indices=(4, 5, 6))
            independent, _, _ = self.serial(indices=(1, 2, 3), stream=4)
            with self.assertRaisesRegex(ValueError, "environment"):
                api.continue_sequence(first, sequence=Sequence(231), count=3)
        with self.assertRaisesRegex(ValueError, "environment"):
            self.pool("conflict", first, second)
        combined = self.pool("separate", independent, first)
        self.assertNotEqual(*[r.environment for r in combined.receipts])
        with self.assertRaisesRegex(ValueError, "environment"):
            api.continue_sequence(combined, sequence=Sequence(231, stream=4), count=1)
        allocation = first.allocations[0]
        forged = replace(allocation, plan=replace(first.plan, directions=((1, 0),)))
        receipt = first.receipts[0]
        altered = replace(
            receipt,
            observations=(replace(first.rows[0], fingerprint="0" * 64), *first.rows[1:]),
        )
        for invalid in (
            replace(first, allocations=(forged,)),
            replace(first, receipts=(altered,)),
        ):
            with self.assertRaises(ValueError):
                api.continue_sequence(invalid, sequence=Sequence(231), count=1)
        source = self.root / "objects"
        shutil.copyfile(
            source / second.id / "amplitudes.npy", source / first.id / "amplitudes.npy"
        )
        with self.assertRaises(ValueError):
            api.load(first.id, store=self.root)
