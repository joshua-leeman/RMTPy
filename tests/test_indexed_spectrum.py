import math
import unittest
from dataclasses import replace
from hashlib import sha256
from itertools import combinations
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from rmtpy import api, draws, sampling
from rmtpy.draws import Sequence, draw
from rmtpy.families.spectra import measure
from rmtpy.plans import plan, validate_plan
from rmtpy.power import estimate_power, trace_amplitude
from rmtpy.solves import eigensystem
from rmtpy.theory.spectra import poisson_power

GUE_INPUT = dict(
    law="GUE", num_majoranas=8, radius=2.0, energy_unit="E", precision="float64"
)
PAIRED_INPUT = GUE_INPUT | dict(law="Poisson", frame="GSE")
RAW_LEVELS = dict(fields=("energies",), coordinate="raw")

GUE_BYTES = (
    b'{"basis":"canonical","dimension":{"u64":"8"},'
    b'"distribution":"normal-sigma=R/(2sqrt(2D))-diagonal-factor=sqrt(2)",'
    b'"energy_unit":"E","format_version":{"u64":"1"},"frame":null,'
    b'"generator":"SeedSequence-pool4-PCG64DXSM","law":"GUE",'
    b'"multiplicity":{"u64":"1"},"num_majoranas":{"u64":"8"},'
    b'"ordering":"column-diagonal-lower-real-lower-imaginary",'
    b'"precision":"float64","radius":{"f64":"0000000000000040"},'
    b'"sampler_version":{"u64":"1"},"sector":"single-parity","transform_version":{"u64":"1"}}'
)
PAIRED_BYTES = (
    b'{"basis":"canonical","dimension":{"u64":"8"},'
    b'"distribution":"iid-uniform[-R,R)-per-Kramers-pair",'
    b'"energy_unit":"E","format_version":{"u64":"1"},"frame":"GSE",'
    b'"generator":"SeedSequence-pool4-PCG64DXSM","law":"Poisson",'
    b'"multiplicity":{"u64":"2"},"num_majoranas":{"u64":"8"},'
    b'"ordering":"ascending-adjacent-pairs","precision":"float64",'
    b'"radius":{"f64":"0000000000000040"},"sampler_version":{"u64":"1"},'
    b'"sector":"single-parity","transform_version":{"u64":"1"}}'
)


def indexed_plan(ensemble, *, seed=231, stream=0):
    return plan(
        ensemble,
        "spectra",
        sequence=Sequence(seed, stream=stream),
        measurements=RAW_LEVELS,
    )


def reference_words(specification, seed, stream, index, component):
    digest = int.from_bytes(sha256(specification).digest(), "little")
    fields = ((1, 1), (seed, 4), (stream, 4), (digest, 8), (index, 2), (component, 1))
    return tuple(
        (value >> (32 * j)) & 0xFFFFFFFF for value, size in fields for j in range(size)
    )


def reference_generator(specification, index, component):
    words = reference_words(specification, 231, 0, index, component)
    seed = np.random.SeedSequence(words, spawn_key=(), pool_size=4)
    return np.random.Generator(np.random.PCG64DXSM(seed))


def reference_matrix(index):
    normal = reference_generator(GUE_BYTES, index, 1).standard_normal
    H = np.zeros((8, 8), np.complex128)
    for j in range(8):
        H[j, j] = normal() * math.sqrt(2) / 4
        for i in range(j + 1, 8):
            H[i, j] = normal() / 4
        for i in range(j + 1, 8):
            H[i, j] += 1j * normal() / 4
            H[j, i] = H[i, j].conjugate()
    return H


class IndexedInputTests(unittest.TestCase):
    def test_complete_native_spectra(self):
        for invalid in (
            dict(law="Poisson"),
            dict(law="other"),
            dict(frame="GSE"),
            dict(num_majoranas=True),
            dict(num_majoranas=7),
            dict(num_majoranas=2),
            dict(num_majoranas=34),
            dict(num_majoranas=8.0),
            dict(precision="float16"),
            dict(radius=0),
            dict(radius=-2),
            dict(radius=math.inf),
            dict(radius=math.nan),
            dict(radius=True),
            dict(energy_unit="time"),
            dict(dimension=6),
        ):
            with (
                self.subTest(invalid=invalid),
                self.assertRaises((TypeError, ValueError)),
            ):
                indexed_plan(GUE_INPUT | invalid)
        with self.assertRaises(ValueError):
            indexed_plan(PAIRED_INPUT | dict(frame="other"))
        for law in ("GOE", "GUE", "GSE", "BdGC", "BdGD"):
            for inputs in (GUE_INPUT | dict(law=law), PAIRED_INPUT | dict(frame=law)):
                for precision in ("float32", "float64"):
                    spec = indexed_plan(inputs | dict(precision=precision))
                    with self.subTest(inputs=inputs, precision=precision):
                        self.assertTrue(
                            api.sample(spec, indices=[1], workers=1).valid.all()
                        )
        for experiment, changes in (
            ("states", {}),
            ("spectra", dict(fields=())),
            ("spectra", dict(coordinate="unfolded")),
            ("spectra", dict(fields=("energies", "vectors"))),
            ("spectra", dict(times=(0, 1))),
        ):
            with self.assertRaises(ValueError):
                plan(
                    GUE_INPUT,
                    experiment,
                    sequence=Sequence(231),
                    measurements=RAW_LEVELS | changes,
                )
        spec = indexed_plan(GUE_INPUT)
        with self.assertRaises(ValueError):
            validate_plan(replace(spec, coordinate="unfolded"))
        with self.assertRaises(ValueError):
            replace(spec.sequence, generation=replace(spec.generation, basis="other"))
        with patch("rmtpy.plans.psutil.virtual_memory") as memory:
            memory.return_value.available = 1023
            with self.assertRaises(MemoryError):
                indexed_plan(GUE_INPUT)

    def test_widths_and_domains(self):
        for value in (None, -1, True, np.bool_(True), 1.0, 2**128):
            with self.assertRaises((ValueError, TypeError)):
                Sequence(value)
            with self.assertRaises((ValueError, TypeError)):
                Sequence(0, stream=value)
        with self.assertRaises(ValueError):
            draw(Sequence(0), index=1)
        sequence = indexed_plan(GUE_INPUT).sequence
        for invalid in (False, True, -1, 0, 2.5, 2**64):
            with self.assertRaises((ValueError, TypeError)):
                draw(sequence, index=invalid)
        for invalid in (True, 1.0, 0, 3, 4, 2**32 + 1):
            with self.assertRaises((ValueError, TypeError)):
                sequence.key(1, invalid)

    def test_canonical_generation_and_high_words(self):
        seed = (1 << 127) + (1 << 74) + (1 << 47) + 31
        stream = 2**128 - 1
        for ensemble, fixture, components in (
            (GUE_INPUT, GUE_BYTES, (1,)),
            (PAIRED_INPUT, PAIRED_BYTES, (3, 4)),
        ):
            spec = indexed_plan(
                dict(reversed(ensemble.items())), seed=seed, stream=stream
            )
            self.assertEqual(spec.generation.canonical, fixture)
            for component in components:
                for index in (1, 2**32 - 1, 2**32, 2**32 + 1, 2**64 - 1):
                    self.assertEqual(
                        spec.sequence.key(np.uint64(index), component),
                        reference_words(fixture, seed, stream, index, component),
                    )

    def test_first_raw_vectors(self):
        for ensemble, component, expected in (
            (
                GUE_INPUT,
                1,
                [
                    11879420914683545201,
                    15688620657207980053,
                    12372253881098018601,
                    15841714493462757352,
                ],
            ),
            (
                PAIRED_INPUT,
                3,
                [
                    8788689824714597249,
                    5162757951025733210,
                    14166973925088149959,
                    6650548388344490413,
                ],
            ),
            (
                PAIRED_INPUT,
                4,
                [
                    14353236470777839636,
                    4228400756903668460,
                    3322624770036539702,
                    3036091175774730896,
                ],
            ),
        ):
            key = indexed_plan(ensemble).sequence.key(1, component)
            raw = draws._generator(key).bit_generator.random_raw(4)
            self.assertEqual(raw.tolist(), expected)

    def test_reconstruct_gue_lower_triangle(self):
        spec = indexed_plan(GUE_INPUT)
        for index in range(1, 13):
            item = draw(spec.sequence, index=index)
            H = item.matrix
            self.assertTrue(H.flags.owndata)
            self.assertTrue(H.flags.f_contiguous)
            np.testing.assert_array_equal(H, H.conj().T)
            expected = reference_matrix(index)
            for actual, reference in ((H.real, expected.real), (H.imag, expected.imag)):
                np.testing.assert_allclose(
                    actual, reference, atol=0, rtol=4 * np.finfo(float).eps
                )
            lower = np.array(
                [H[i, j] for j in range(8) for i in range(j, 8)], dtype="<c16"
            )
            payload = b"lower\0<c16\0" + (8).to_bytes(8, "little") + lower.tobytes()
            self.assertEqual(item.fingerprint, sha256(payload).hexdigest())
            row = measure(item, plan=spec)
            H.fill(np.nan)
            self.assertTrue(np.isfinite(row.energies).all())
            self.assertEqual(row.fingerprint, item.fingerprint)
            self.assertEqual(row.status, 0)

    def test_pairs_are_independent_of_frame_consumption(self):
        spec = indexed_plan(PAIRED_INPUT)
        with patch("rmtpy.families.spectra.eigensystem", side_effect=AssertionError):
            for index in range(1, 13):
                item = draw(spec.sequence, index=index)
                generator = reference_generator(PAIRED_BYTES, index, 3)
                expected = [
                    4 * u - 2
                    for u in sorted(generator.random() for _ in range(4))
                    for _ in range(2)
                ]
                self.assertEqual(
                    item.frame_key, reference_words(PAIRED_BYTES, 231, 0, index, 4)
                )
                draws._generator(item.frame_key).standard_normal(8 * 8 * index)
                second = draw(spec.sequence, index=index)
                self.assertEqual(item.levels.tobytes(), second.levels.tobytes())
                self.assertEqual(item.levels.tobytes(), np.array(expected).tobytes())
                self.assertTrue(item.levels.flags.owndata)
                row = measure(item, plan=spec)
                item.levels.fill(np.nan)
                self.assertEqual(row.energies.tobytes(), second.levels.tobytes())
                self.assertIsNone(row.status)
                self.assertEqual(
                    row.frame_digest,
                    sha256(np.array(item.frame_key, "<u4").tobytes()).hexdigest(),
                )
                payload = (
                    b"levels\0<f8\0"
                    + (8).to_bytes(8, "little")
                    + np.array(expected, "<f8").tobytes()
                )
                self.assertEqual(row.fingerprint, sha256(payload).hexdigest())

    def test_independent_entry_and_level_moments(self):
        gue = indexed_plan(GUE_INPUT)
        paired = indexed_plan(PAIRED_INPUT)
        H = np.array([draw(gue.sequence, index=i).matrix for i in range(1, 257)])
        E = np.array([draw(paired.sequence, index=i).levels[::2] for i in range(1, 257)])
        lower = H[:, *np.tril_indices(8, -1)] * 4
        diagonal = H.diagonal(axis1=1, axis2=2).real * 4 / math.sqrt(2)
        for values, fourth in (
            (diagonal, 3),
            (lower.real, 3),
            (lower.imag, 3),
            (E * math.sqrt(3) / 2, 9 / 5),
        ):
            self.assertLess(abs(values.mean()), 6 / math.sqrt(values.size))
            self.assertLess(
                abs(np.mean(values**2) - 1), 6 * math.sqrt((fourth - 1) / values.size)
            )


class HermitianSolveTests(unittest.TestCase):
    def test_sorted_levels_and_vector_residuals(self):
        spec = indexed_plan(GUE_INPUT)
        D = spec.dimension
        error = 8 * D * np.finfo(float).eps
        for index in range(1, 13):
            H = draw(spec.sequence, index=index).matrix
            values = eigensystem(H.copy(order="F"), vectors=False)
            full = eigensystem(H.copy(order="F"), vectors=True)
            self.assertIsNone(values.vectors)
            for result in (values, full):
                self.assertEqual(result.status, 0)
                self.assertEqual(result.reason, "ok")
                self.assertTrue(np.all(np.diff(result.energies) >= 0))
            U = full.vectors
            norm = np.linalg.norm(H)
            self.assertLess(np.linalg.norm(H @ U - U * full.energies) / norm, error)
            self.assertLess(
                np.linalg.norm(U.conj().T @ U - np.eye(D)) / math.sqrt(D), error
            )
            bound = 2 * error * norm
            np.testing.assert_allclose(values.energies, full.energies, rtol=0, atol=bound)
            self.assertLess(
                abs(values.energies.sum() - np.trace(H)), math.sqrt(D) * bound
            )
            self.assertLess(
                abs(np.linalg.norm(values.energies) - norm), math.sqrt(D) * bound
            )

    def test_failed_solver_never_supplies_levels(self):
        spec = indexed_plan(GUE_INPUT)
        for status, energies, reason in (
            (1, np.full(8, 17.0), "solver_status"),
            (-1, np.full(8, 17.0), "solver_status"),
            (0, np.arange(8.0)[::-1], "unsorted"),
            (0, np.full(8, np.nan), "nonfinite"),
        ):
            item = draw(spec.sequence, index=2)
            with patch(
                "rmtpy.solves.zheev", return_value=(energies, item.matrix, status)
            ) as solve:
                row = measure(item, plan=spec)
                solve.assert_called_once()
            self.assertFalse(row.valid)
            self.assertEqual(row.index, 2)
            self.assertEqual(row.fingerprint, item.fingerprint)
            self.assertEqual((row.status, row.reason), (status, reason))
            self.assertTrue(np.isnan(row.energies).all())
        matrix = draw(spec.sequence, index=3).matrix
        with patch(
            "rmtpy.solves.zheev",
            return_value=(np.arange(8.0), np.full_like(matrix, np.nan), 0),
        ):
            result = eigensystem(matrix, vectors=True)
            self.assertIsNone(result.vectors)
            self.assertEqual(result.reason, "nonfinite")


class SpectrumLayoutTests(unittest.TestCase):
    def test_reject_invalid_indices_and_worker_counts(self):
        spec = indexed_plan(GUE_INPUT)
        for indices in ((), (1, 2, 1), (0,), (-1,), (True,), (1.0,), (2**64,)):
            with self.assertRaises((ValueError, TypeError)):
                sampling.sample(spec, indices=indices, workers=1)
        for workers in (False, True, -1, 0, 1.0, 2**32):
            with self.assertRaises((ValueError, TypeError)):
                sampling.sample(spec, indices=(1,), workers=workers)

    def test_fixed_inputs_across_layouts_and_execution_orders(self):
        for ensemble in (GUE_INPUT, PAIRED_INPUT):
            spec = indexed_plan(ensemble)
            expected = [draw(spec.sequence, index=i) for i in range(1, 13)]
            for lengths in (
                (12,),
                (6, 6),
                (4, 4, 4),
                (3, 3, 3, 3),
                (3, 3, 3, 2),
                (1, 1, 1, 0, 0),
            ):
                with self.subTest(
                    law=spec.generation.law, workers=len(lengths), count=sum(lengths)
                ):
                    indices = tuple(range(1, sum(lengths) + 1))
                    parallel = sampling.sample(
                        spec, indices=reversed(indices), workers=len(lengths)
                    )
                    tasks = sampling._assignments(indices, len(lengths))
                    with patch("rmtpy.sampling.draw", wraps=draw) as calls:
                        receipts = [
                            sampling._worker(spec, task) for task in reversed(tasks)
                        ]
                        self.assertEqual(calls.call_count, len(indices))
                    replay = sampling._collect(spec, tasks, receipts)
                    for data in (parallel, replay):
                        self.assertEqual(
                            tuple(len(r.observations) for r in data.receipts), lengths
                        )
                        self.assertEqual(
                            tuple(i for r in data.receipts for i in r.indices), indices
                        )
                        self.assertEqual(tuple(row.index for row in data.rows), indices)
                        for row in data.rows:
                            self.assertTrue(row.valid)
                            item = expected[row.index - 1]
                            self.assertEqual(row.fingerprint, item.fingerprint)
                            self.assertEqual(
                                row.key_digest,
                                sha256(np.array(item.key, "<u4").tobytes()).hexdigest(),
                            )
                            if item.frame_key is not None:
                                self.assertEqual(
                                    row.frame_digest,
                                    sha256(
                                        np.array(item.frame_key, "<u4").tobytes()
                                    ).hexdigest(),
                                )
                                self.assertEqual(
                                    row.energies.tobytes(), item.levels.tobytes()
                                )

    def test_nonzero_status_preserves_attempt_without_redraw(self):
        spec = indexed_plan(GUE_INPUT)
        failed = (np.full(8, 17.0), None, 1)
        with (
            patch("rmtpy.sampling.draw", wraps=draw) as calls,
            patch("rmtpy.solves.zheev", return_value=failed) as solve,
        ):
            result = sampling.sample(spec, indices=(4,), workers=1)
        calls.assert_called_once_with(spec.sequence, index=4, frame=False)
        solve.assert_called_once()
        (row,) = result.rows
        self.assertEqual(row.index, 4)
        self.assertEqual((row.reason, row.status), ("solver_status", 1))
        self.assertTrue(np.isnan(row.energies).all())


def scalar_powers(rows, time, *, old_multiplicity=None):
    count, dimension = rows.shape
    argument = time if old_multiplicity is None else time / old_multiplicity
    normalization = dimension**2 * (old_multiplicity or 1)
    ordinary = math.fsum(
        math.cos((a - b) * argument) for row in rows for a in row for b in row
    ) / (count * normalization)
    traces = [
        complex(
            math.fsum(math.cos(x * argument) for x in row),
            -math.fsum(math.sin(x * argument) for x in row),
        )
        for row in rows
    ]
    connected = math.fsum(abs(a - b) ** 2 for a, b in combinations(traces, 2)) / (
        count * (count - 1) * normalization
    )
    return np.array([ordinary, connected])


def literal_deletions(rows, time, *, old_multiplicity=None):
    full = scalar_powers(rows, time, old_multiplicity=old_multiplicity)
    n = len(rows)
    deleted = np.array(
        [
            scalar_powers(
                np.delete(rows, r, axis=0), time, old_multiplicity=old_multiplicity
            )
            for r in range(n)
        ]
    )
    deviations = deleted - deleted.mean(axis=0)
    errors = np.sqrt((n - 1) / n * np.sum(deviations**2, axis=0))
    return np.concatenate([full, errors])


class CompletePowerTests(unittest.TestCase):
    times = np.array([0.0, 0.3, 1.0, 2.0, 4.0])
    triplets = np.array([[-2, 0, 1], [-3, -1, 2], [-1, 1, 4], [-2, 2, 3], [0, 1, 3]])
    levels = np.repeat(triplets, 2, axis=1)
    tolerance = 64 * np.finfo(float).eps

    def calculate(self, rows, *parts, multiplicity=2):
        amplitudes = np.array(
            [
                trace_amplitude(
                    row,
                    times=self.times,
                    multiplicity=multiplicity,
                    window=None,
                    widths=None,
                )
                for part in (rows, *parts)
                for row in part
            ]
        ).reshape(-1, len(self.times))
        return estimate_power(
            amplitudes,
            dimension=rows.shape[1],
            multiplicity=multiplicity,
            window=None,
            uncertainty="delete_draw",
        )

    def test_complete_clock_normalization_and_deletion(self):
        for multiplicity, rows in ((1, self.triplets), (2, self.levels)):
            direct = np.array([literal_deletions(rows, t) for t in self.times])
            old = np.array(
                [
                    literal_deletions(
                        rows, multiplicity * t, old_multiplicity=multiplicity
                    )
                    for t in self.times
                ]
            )
            np.testing.assert_allclose(
                direct, multiplicity * old, rtol=0, atol=self.tolerance
            )
            first, last = np.split(rows, [2])
            for parts in ((rows,), (last, first)):
                power = self.calculate(*parts, multiplicity=multiplicity)
                actual = np.column_stack(
                    (
                        power.ordinary,
                        power.connected,
                        power.ordinary_se,
                        power.connected_se,
                    )
                )
                np.testing.assert_array_equal(actual[0], [1, 0, 0, 0])
                np.testing.assert_allclose(actual, direct, rtol=0, atol=self.tolerance)
                np.testing.assert_allclose(
                    power.plugin,
                    (len(rows) - 1) / len(rows) * direct[:, 1],
                    rtol=0,
                    atol=self.tolerance,
                )
                if multiplicity == 2:
                    np.testing.assert_allclose(
                        actual[2],
                        [0.16416411, 0.20300962, 0.05330257, 0.07410644],
                        rtol=0,
                        atol=5e-9,
                    )

    def test_trace_sign_and_time_tiles(self):
        row = self.levels[0]
        tiles = [
            trace_amplitude(row, times=times, multiplicity=2, window=None, widths=None)
            for times in np.split(self.times, [2])
        ]
        expected = [
            complex(
                math.fsum(math.cos(x * t) for x in row),
                -math.fsum(math.sin(x * t) for x in row),
            )
            for t in self.times
        ]
        np.testing.assert_allclose(
            np.concatenate(tiles), expected, atol=self.tolerance, rtol=0
        )

    def test_origin_shift_changes_only_connected_power(self):
        shifted = self.levels + np.arange(len(self.levels))[:, None]
        original = self.calculate(self.levels)
        moved = self.calculate(shifted)
        for field in ("ordinary", "ordinary_se"):
            np.testing.assert_allclose(
                getattr(original, field),
                getattr(moved, field),
                rtol=0,
                atol=self.tolerance,
            )
        self.assertGreater(
            np.max(abs(original.connected - moved.connected)), self.tolerance
        )

    def test_draw_count_for_each_field(self):
        for n in range(4):
            power = self.calculate(self.levels[:n])
            for field, minimum in (
                ("ordinary", 1),
                ("ordinary_se", 2),
                ("connected", 2),
                ("connected_se", 3),
                ("plugin", 1),
            ):
                check = np.isfinite if n >= minimum else np.isnan
                self.assertTrue(check(getattr(power, field)).all(), (n, field))

    def test_two_independent_uniform_energies(self):
        arguments = np.array([0.0, 1e-8, -1e-8, 1e-5, -0.5, 0.5, 1.0, np.pi, 8.0])
        epsilon = np.finfo(float).eps
        for pairs in (1, 4):
            ordinary, connected = poisson_power(
                arguments / 2, dimension=2 * pairs, multiplicity=2, radius=2.0
            )
            self.assertEqual((ordinary[0], connected[0]), (1.0, 0.0))
            np.testing.assert_allclose(
                [ordinary[-2], connected[-2]], 1 / pairs, rtol=2 * epsilon, atol=0
            )
            x = arguments[1:4]
            series = (x**2 / 3 - 2 * x**4 / 45 + x**6 / 315) / pairs
            np.testing.assert_allclose(connected[1:4], series, rtol=16 * epsilon, atol=0)
            for order in (32, 48):
                nodes, weights = np.polynomial.legendre.leggauss(order)
                phase = arguments[:, None, None] * np.subtract.outer(nodes, nodes)
                probability = np.outer(weights, weights) / 4
                cross = np.sum(np.cos(phase) * probability, axis=(1, 2))
                complement = np.sum(2 * np.sin(phase / 2) ** 2 * probability, axis=(1, 2))
                np.testing.assert_allclose(
                    ordinary,
                    (1 + (pairs - 1) * cross) / pairs,
                    atol=self.tolerance,
                    rtol=0,
                )
                scale = np.minimum(1.0, arguments**2)
                self.assertTrue(
                    np.all(abs(pairs * connected - complement) <= self.tolerance * scale)
                )


class ReopenedPowerTests(unittest.TestCase):
    def test_independent_jobs_and_partial_time_tile(self):
        times = np.resize(CompletePowerTests.times, 131)
        for inputs in (GUE_INPUT, PAIRED_INPUT):
            with self.subTest(law=inputs["law"]), TemporaryDirectory() as store:
                a = api.sample(indexed_plan(inputs), indices=range(1, 6), workers=1)
                b = api.sample(
                    indexed_plan(inputs, stream=1), indices=range(1, 8), workers=1
                )
                rows = np.vstack((a.energies, b.energies))
                expected = {t: literal_deletions(rows, t) for t in np.unique(times)}
                run = api.save(api.pool([b, a]), store=store)
                result = api.estimate(
                    run,
                    statistic=dict(kind="power", times=times, window=None),
                    uncertainty="delete_draw",
                )
                key = api.attach(run, result)
                reopened = api.load(key, store=store)
                self.assertEqual(api.attach(run, reopened), key)
                np.testing.assert_array_equal(reopened.times, times)
                actual = np.column_stack(
                    (
                        reopened.ordinary,
                        reopened.connected,
                        reopened.ordinary_se,
                        reopened.connected_se,
                    )
                )
                np.testing.assert_allclose(
                    actual,
                    [expected[t] for t in times],
                    rtol=0,
                    atol=CompletePowerTests.tolerance,
                )

    def test_retained_small_connected_prediction(self):
        with TemporaryDirectory() as store:
            staged = api.sample(indexed_plan(PAIRED_INPUT), indices=[1, 2], workers=1)
            run = api.save(staged, store=store)
            times = np.array([-5e-9, 0.0, 5e-9])
            curve = api.predict(
                run, model=dict(law="paired_uniform", times=times), reference=None
            )
            saved = api.load(api.attach(run, curve), store=store)
            np.testing.assert_array_equal(saved.connected, curve.connected)
            np.testing.assert_allclose(
                saved.connected,
                [1e-16 / 12, 0.0, 1e-16 / 12],
                rtol=16 * np.finfo(float).eps,
                atol=0,
            )
            self.assertFalse(saved.connected.flags.writeable)
