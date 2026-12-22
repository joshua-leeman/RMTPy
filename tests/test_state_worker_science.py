import os
from dataclasses import replace
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.linalg import expm

from rmtpy import api
from rmtpy.draws import component_digest
from rmtpy.families import states
from slurm.configuration import ScientificSpec
from slurm.runtime import merge_production, prepare_workspace, run_production_rank
from tests.cdo_support import SavedStates

TIMES = [0.0, 0.25, 1.0, -0.25, 1.0, 2.0, 0.75]


def dense_control(run):
    plan = run.plan
    generation = plan.generation
    d = generation.dimension
    native = np.finfo(generation.precision).eps
    working = native if plan.evolution == "native" else np.finfo(np.float32).eps
    times = np.array(plan.times)
    maxima = {}

    def check(name, difference, budget, key):
        errors = np.abs(difference)
        assert (errors <= budget).all(), (name, key, errors, budget)
        if name not in maxima or maxima[name]["absolute"] < errors.max():
            location = np.unravel_index(errors.argmax(), errors.shape)
            maxima[name] = dict(
                absolute=float(errors.max()),
                key=list(key),
                position=list(map(int, location)),
                allowance=float(np.broadcast_to(budget, errors.shape)[location]),
            )

    for key, row in run.indexed_rows():
        sequence = replace(plan.sequence, master_seed=key[0], stream=key[1])
        poisson = generation.law == "Poisson"
        draw = api.draw(sequence, index=row.index, frame=poisson)
        assert row.fingerprint == draw.fingerprint
        assert row.key_digest == component_digest(draw.key)
        assert row.frame_fingerprint == draw.frame_fingerprint
        assert row.coefficient_fingerprint == draw.coefficient_fingerprint
        if not row.valid:
            continue
        H = draw.matrix.astype(complex)
        levels, frame = np.linalg.eigh(H)
        scale = max(abs(levels))
        spectral = d * (row.residual + 8 * native * scale)
        frame_error = 0
        if poisson:
            assert row.frame_digest == component_digest(draw.frame_key)
            assert_array_equal(draw.levels, row.energies)
            gaps = np.diff(levels)[generation.multiplicity - 1 :: generation.multiplicity]
            frame_error = 2 * spectral / gaps.min()
            levels = draw.levels.astype(float)
            H = (frame * levels) @ frame.conj().T
            spectral = 0
        check("levels", row.energies - levels, spectral, key)
        dense = np.stack(
            [abs(expm(-1j * t * H)[:, plan.initial]) ** 2 for t in times], axis=1
        )
        amplitude = (
            16 * d * working
            + frame_error
            + abs(times) * (spectral + 8 * d * np.finfo(float).eps * max(abs(levels)))
        )
        probability = amplitude * (2 + amplitude)
        check("populations", row.populations - dense, probability, key)
        check("norm", row.norm_error, probability, key)
        if generation.multiplicity == 2:
            partner = (plan.initial + d // 2) % d
            if generation.law == "SYK":
                partner = plan.initial ^ sum(
                    1 << i for i in range(0, d.bit_length() - 1, 2)
                )
            assert_array_equal(row.leakage, row.populations[partner])
            check("leakage", row.leakage, amplitude**2, key)
        else:
            assert_array_equal(row.leakage, 0)
    return maxima


def compare_statistics(run, serial):
    def calculate(parent, law):
        if law == "estimate":
            result = api.estimate(
                parent, statistic={"kind": "populations"}, uncertainty="delete_draw"
            )
        else:
            result = api.predict(parent, model={"law": law}, reference=None)
        assert result.parent_id == parent.id
        assert result.generation == parent.plan.generation
        assert result.membership == parent.membership
        assert result.reference_ids == ()
        assert result.retained == parent.valid.sum()
        return result

    assert run.membership == serial.membership
    counts = {}
    for law in ("estimate", "analytical", "fixed", "measured"):
        actual = calculate(run, law)
        expected = calculate(serial, law)
        assert actual.details == expected.details
        assert actual.payload.keys() == expected.payload.keys()
        for name, values in actual.payload.items():
            assert_array_equal(values, expected.payload[name], strict=True)
            assert_array_equal(actual.point_status(name), expected.point_status(name))
        counts[law] = len(actual.payload)
    return counts


def paired_contrasts(run):
    generation = run.plan.generation
    dimension = generation.dimension
    real = (
        generation.basis == "real-Majorana"
        or (generation.frame or generation.law) == "GOE"
    )
    shape = dimension / 2 if real else dimension
    gaps = run.energies[:, :, None] - run.energies[:, None, :]
    power = np.cos(gaps[..., None] * run.plan.times).mean(axis=(1, 2))
    survival = run.populations[:, run.plan.initial]
    return survival - (1 + shape * power) / (1 + shape)


def deletion_control(run, reference, *, fixed=False):
    assert run.plan.generation.law == "GUE" and run.plan.dimension == 4
    times = np.array(run.plan.times)
    seed = run.plan.initial
    observations = {k: row.populations for k, row in run.indexed_rows()}
    powers = {}
    for key, row in reference.indexed_rows():
        differences = np.subtract.outer(row.energies, row.energies)
        powers[key] = np.cos(differences[:, :, None] * times).mean(axis=(0, 1))

    def calculate(group=(), omitted=None):
        def average(rows, *, vary=True):
            weights = np.ones(len(rows))
            if vary and group:
                for i, key in enumerate(rows):
                    if key in group:
                        weights[i] = (
                            0 if key == omitted else len(group) / (len(group) - 1)
                        )
            return np.average(list(rows.values()), axis=0, weights=weights)

        p = average(observations)
        F = average(powers, vary=not fixed)
        survival = (1 + 4 * F) / 5
        q = np.tile((1 - survival) / 3, (4, 1))
        q[seed] = survival
        b = 1 - (p**2).sum(0)
        entropy = -(p * np.log(p)).sum(0)
        hs = 1 + (q**2 - 2 * p * q).sum(0)
        kl = -(p * np.log(q)).sum(0)
        return dict(
            contrast=p[seed] - q[seed],
            distance=abs(p - q).sum(0) / 2,
            hs=hs,
            hs_ratio=hs / b,
            hs_excess=hs - b,
            hs_baseline=b,
            kl=kl,
            kl_ratio=kl / entropy,
            kl_excess=kl - entropy,
            kl_baseline=entropy,
        )

    a, b = set(observations), set() if fixed else set(powers)
    point = calculate()
    variance = {name: np.zeros_like(times) for name in point}
    for group in (a & b, a - b, b - a):
        if group:
            deleted = [calculate(group, key) for key in sorted(group)]
            for name in point:
                variance[name] += (len(group) - 1) * np.var(
                    [item[name] for item in deleted], axis=0
                )
    return point | {name + "_se": np.sqrt(v) for name, v in variance.items()}


class StateWorkerScience(SavedStates):
    def spec(self, indices=(1, 2, 3, 4, 5), *, ensemble=None, **measurements):
        return ScientificSpec.create(
            simulation="states",
            ensemble=dict(
                name="GSE", N=6, seed=231, stream=0, dtype="complex128", max_degree=0
            )
            | (ensemble or {}),
            simulation_arguments=dict(
                fields=["energies", "populations"],
                coordinate="raw",
                initial=1,
                times=TIMES,
                tile=3,
                evolution="native",
            )
            | measurements,
            indices=indices,
            tasks=2,
            directory=self.store,
            plot=False,
        )

    def schedule(self, spec):
        workspace = self.store / "stage"
        prepare_workspace(workspace, spec)
        for rank in reversed(range(spec.tasks)):
            with patch.dict(
                os.environ, SLURM_PROCID=str(rank), SLURM_NTASKS=str(spec.tasks)
            ):
                run_production_rank(workspace)
        saved = merge_production(workspace)
        self.assertFalse(workspace.exists())
        return api.load(saved.name, store=self.store)

    def publish(self, run, *args, **kwargs):
        result = self.predict(run, *args, **kwargs)
        saved = api.load(api.attach(run, result), store=self.store)
        self.assertEqual(saved.parent_id, run.id)
        self.assertEqual(saved.reference_ids, result.reference_ids)
        return saved

    def test_reverse_tiles_and_change_last_draw_last_slot(self):
        spec = self.spec()
        serial = self.save(spec.manifest.plan(), spec.indices)
        producer = states._population_tiles
        last = serial.plan.sequence.key(5, 1)
        arrivals = []

        def reversed_tiles(*args, **kwargs):
            blocks = list(producer(*args, **kwargs))
            for owner, interval, block in reversed(blocks):
                arrivals.append(interval)
                if perturb and owner[0] == last and interval.start == 6:
                    block[[0, 1]] = block[[1, 0]]
                yield owner, interval, block

        with patch.object(states, "_population_tiles", reversed_tiles):
            perturb = False
            run = self.schedule(spec)
            self.assertEqual(arrivals, [slice(6, 7), slice(3, 6), slice(0, 3)] * 5)
            perturb = True
            changed = self.schedule(spec)
        assert_array_equal(run.populations, serial.populations)
        compare_statistics(run, serial)
        assert_array_equal(run.energies, changed.energies)
        assert_array_equal(run.populations[:-1], changed.populations[:-1])
        assert_array_equal(run.populations[:, :, :-1], changed.populations[:, :, :-1])
        before = self.publish(run).values
        after = self.publish(changed).values
        for name in ("contrast", "contrast_se", "hs_excess", "hs_excess_se"):
            assert_array_equal(before[name][:-1], after[name][:-1])
            self.assertNotEqual(before[name][-1], after[name][-1])
        delta = run.populations[-1, 0, -1] - run.populations[-1, 1, -1]
        self.assertAlmostEqual(after["contrast"][-1] - before["contrast"][-1], delta / 5)

    def test_bad_tiles_abort_instead_of_recording_failed_draw(self):
        plan = self.spec().manifest.plan()
        draw = api.draw(plan.sequence, index=1)
        levels, vectors = np.linalg.eigh(draw.matrix)
        owner = (draw.key, plan)
        a, b, c = states._population_tiles(
            levels, vectors, owner=owner, initial_index=1, times=TIMES, tile=3
        )
        other = plan.sequence.key(2, 1)
        for fault, blocks in (
            ("missing", [a, b]),
            ("duplicate", [a, b, c, a]),
            ("overlap", [a, (owner, slice(2, 5), b[2]), c]),
            ("truncated", [a, (owner, b[1], b[2][:, :2]), c]),
            ("negative", [a, b, (owner, slice(-1, 7), c[2])]),
            ("extra", [a, b, (owner, slice(6, 8), c[2])]),
            ("foreign", [a, b, ((other, plan), *c[1:])]),
            ("preparation", [a, b, ((draw.key, replace(plan, initial=2)), *c[1:])]),
            ("precision", [a, b, (owner, c[1], c[2].astype(np.float32))]),
        ):
            with (
                self.subTest(fault=fault),
                patch.object(states, "_population_tiles", return_value=blocks),
                self.assertRaises(ValueError),
            ):
                api.sample(plan, indices=[1], workers=1)

    def test_other_precisions_preparations_frames_and_tile_plans(self):
        indices = [19, 1, 42, 5]
        for ensemble, mode in (
            (dict(dtype="complex64"), "native"),
            (dict(dtype="complex64"), "mixed"),
            ({}, "mixed"),
            (dict(name="Poisson", eigvec_ensemble_flag="GSE"), "native"),
            (dict(name="SYK", N=8, q=4, parity=False), "native"),
        ):
            with self.subTest(ensemble=ensemble, evolution=mode):
                spec = self.spec(
                    indices, ensemble=ensemble, initial=2, evolution=mode, tile=4
                )
                run = self.schedule(spec)
                serial = self.save(run.plan, indices)
                self.assertTrue(run.valid.all())
                assert_array_equal(run.populations, serial.populations)
                compare_statistics(run, serial)
                dense_control(run)
                joint = self.publish(run)
                contrasts = paired_contrasts(run)
                budget = np.max(abs(np.stack([r.norm_error for r in run.rows])), axis=0)
                budget += 64 * run.plan.dimension * np.finfo(float).eps
                for name, expected in (
                    ("contrast", contrasts.mean(0)),
                    ("contrast_se", contrasts.std(0, ddof=1) / np.sqrt(len(contrasts))),
                ):
                    assert_array_equal(joint.point_status(name), "ok")
                    self.assertTrue((abs(joint.values[name] - expected) <= budget).all())
                if not ensemble:
                    other = self.save(replace(run.plan, tile=3), [9, 10])
                    with self.assertRaises(ValueError):
                        api.pool([run, other])

    def test_stratified_whole_draw_nonlinear_deletions_and_reference_binding(self):
        def batch(indices):
            return self.schedule(
                self.spec(indices, ensemble={"name": "GUE"}, times=TIMES[1:])
            )

        run = batch(range(1, 7))
        for reference, treatment in (
            (run, "paired"),
            (batch(range(4, 9)), "partial"),
            (batch(range(9, 15)), "independent"),
        ):
            for law in ("fixed", "measured"):
                with self.subTest(law=law, treatment=treatment):
                    result = self.publish(run, law, reference)
                    self.assertEqual(
                        result.reference_ids, () if reference is run else (reference.id,)
                    )
                    self.assertEqual(result.details["overlap"], treatment)
                    control = deletion_control(run, reference, fixed=law == "fixed")
                    for name, expected in control.items():
                        assert_allclose(
                            result.values[name],
                            expected,
                            atol=64
                            * len(run.rows)
                            * run.plan.dimension
                            * np.finfo(float).eps,
                            rtol=0,
                            err_msg=name,
                        )
        with self.assertRaises(ValueError):
            api.predict(
                run, model=dict(law="measured", reference_id=run.id), reference=reference
            )

    def test_mixed_and_wholly_unresolved_after_publication(self):
        for times in ([0.0, 1.0, -1e8, 1.0, 1e8], [1e8, -1e8]):
            with self.subTest(grid=times):
                spec = self.spec(times=times)
                run = self.schedule(spec)
                compare_statistics(run, self.save(run.plan, spec.indices))
                result = self.publish(run)
                bad = abs(np.array(times)) == 1e8
                for name in ("survival", "contrast", "power", "hs", "prediction"):
                    for suffix in ("", "_se"):
                        key = name + suffix
                        assert_array_equal(
                            result.point_status(key)[..., bad], "phase_unresolved"
                        )
                        self.assertTrue(np.isnan(result.values[key][..., bad]).all())
                        assert_array_equal(result.point_status(key)[..., ~bad], "ok")
                assert_array_equal(result.point_status("leakage")[bad], "diagnostic_only")
                self.assertTrue(np.isfinite(result.values["leakage"]).all())
                good = np.array(times) == 1
                assert_array_equal(result.values["prediction"][3, ~bad], 0)
                assert_array_equal(result.point_status("raw_kl")[good], "divergent")
                assert_array_equal(result.point_status("kl")[good], "unresolved_leakage")
                assert_array_equal(result.point_status("kl_se")[good], "unavailable")

    def test_external_phase_and_empirical_trace_have_distinct_scope(self):
        def request(indices):
            return self.spec(
                indices,
                ensemble={
                    "name": "Poisson",
                    "eigvec_ensemble_flag": "GUE",
                    "dtype": "complex64",
                },
                times=[0.0, 1.0, 650.0],
            )

        run = self.schedule(request([5, 9, 24, 26]))
        reference = self.schedule(request([1, 2, 3, 6]))
        self.assertLess(
            abs(run.energies).max() * 650 * np.sqrt(np.finfo(np.float32).eps), 1
        )
        self.assertGreater(
            abs(reference.energies).max() * 650 * np.sqrt(np.finfo(np.float32).eps), 1
        )
        paired = self.publish(run)
        for law in ("fixed", "measured"):
            external = self.publish(run, law, reference)
            for name in ("contrast", "prediction", "power", "hs", "kl"):
                for suffix in ("", "_se"):
                    assert_array_equal(
                        external.point_status(name + suffix)[..., -1],
                        "reference_phase_unresolved",
                    )
            for name in (
                "populations",
                "survival",
                "survival_se",
                "entropy",
                "hs_baseline",
            ):
                assert_array_equal(external.point_status(name), "ok")
                assert_array_equal(external.values[name], paired.values[name])
        producer = states._population_tiles

        def bad_norm(*args, **kwargs):
            for owner, interval, block in producer(*args, **kwargs):
                if owner[0] == run.plan.sequence.key(5, 3):
                    block[:, 1] = [1e-9, 1 - 2**-23, 0, 0]
                yield owner, interval, block

        with patch.object(states, "_population_tiles", bad_norm):
            shifted = self.schedule(request([5, 9, 24, 26]))
        traced = self.publish(shifted)
        self.assertLess(shifted.rows[0].norm_error[1], 0)
        for key in ("contrast", "contrast_se", "survival", "entropy", "kl", "hs_se"):
            assert_array_equal(traced.point_status(key), ["ok", "trace_unresolved", "ok"])
        for name in ("power", "prediction", "prediction_se"):
            assert_array_equal(traced.values[name], paired.values[name])
