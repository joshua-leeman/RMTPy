import json
import os
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from rmtpy import api, sampling, solves, store
from rmtpy.simulations.realizations import payload_hash
from slurm import runtime
from slurm.configuration import ScientificSpec
from tests.test_delay_response import fixed
from tests.test_delay_statistics import estimate, request
from tests.test_state_receipts import IndexedTransferChecks
from tests.test_state_workers import compare_rows, generated


class DelayWorkers(IndexedTransferChecks, TestCase):
    field = "packed"

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.store = self.root / "store"
        self.work = self.root / "work"

    def specification(self, tasks=2, *, plot=False, **changes):
        arguments = dict(
            fields=["packed"],
            coordinate="raw",
            contacts=np.eye(4, 3),
            energies=[0.25, 0.0, -0.5, 0.25],
            multipliers=[0.5, 1.0],
            tile=3,
        )
        if plot:
            arguments["histogram"] = dict(observable="proper", edges=[0.01, 0.1, 1, 10])
        return ScientificSpec.create(
            simulation="delays",
            ensemble=dict(name="GUE", N=6, seed=231, max_degree=0, dtype="complex128"),
            directory=self.store,
            plot=plot,
            tasks=tasks,
            realizs=3,
            simulation_arguments=arguments | changes,
        )

    def workers(self, tasks=5):
        self.spec = self.specification(tasks)
        runtime.prepare_workspace(self.work, self.spec)
        ranks = {}
        for rank in reversed(range(tasks)):
            with patch.dict(os.environ, SLURM_PROCID=str(rank), SLURM_NTASKS=str(tasks)):
                ranks[rank] = runtime.run_production_rank(self.work)
        return ranks

    def test_generated_plot_and_repeated_slots(self):
        spec = self.specification(plot=True)
        run, _ = generated(self.root, "scheduled_delays", spec)
        compare_rows(run, api.sample(spec.manifest.plan(), indices=[1, 2, 3], workers=1))
        np.testing.assert_array_equal(run.packed[:, :, 0], run.packed[:, :, -1])
        self.assertEqual(len(list(self.store.glob("*.png"))), 1)

    def test_rehashed_arrays_and_masks(self):
        rank = self.workers(tasks=1)[0]
        marker = rank / "receipt.json"
        original = marker.read_bytes()
        _, job = runtime._load_job(self.work)
        (receipt,) = runtime._validate_production_ranks(self.work, self.spec, job)
        for field in ("packed", "evidence"):
            path = rank / (field + ".npy")
            raw = path.read_bytes()
            x = np.load(path, allow_pickle=False)
            for label, bad in (
                ("precision", x.astype("f4")),
                ("slot", x[:, :, :-1]),
                ("order", x[::-1]),
                ("forged", x.copy()),
            ):
                record = json.loads(original)
                if label == "forged":
                    bad[0, 0, 1, 0] = -1 if field == "packed" else 3
                    first, *others = receipt.observations
                    fake = replace(
                        receipt, observations=(replace(first, **{field: bad[0]}), *others)
                    )
                    record["checksum"] = sampling._checksum(fake)
                np.save(path, np.ascontiguousarray(bad), allow_pickle=False)
                record["payloads"][path.name] = payload_hash(path)
                marker.write_text(json.dumps(record))
                self.reject(field + label)
            path.write_bytes(raw)
            marker.write_bytes(original)
        self.repaired()

    def test_failed_rank_never_publishes(self):
        runtime.prepare_workspace(self.work, self.specification())
        with (
            patch.dict(os.environ, SLURM_PROCID="0", SLURM_NTASKS="2"),
            patch.object(sampling, "draw", side_effect=RuntimeError("stop")),
            self.assertRaisesRegex(RuntimeError, "stop"),
        ):
            runtime.run_production_rank(self.work)
        self.reject("failed rank")
        (failure,) = self.work.rglob("failure.json")
        self.assertEqual(json.loads(failure.read_bytes())["assigned"], [1, 2])

    def test_binding_and_capacity_before_generation(self):
        spec = self.specification()
        for field in ("energies", "contacts", "multipliers", "tile"):
            raw = json.loads(spec.to_json())
            config = raw["manifest"]["measurements"]
            if field == "contacts":
                config[field]["labels"].reverse()
            elif field == "tile":
                config[field] += 1
            else:
                config[field].reverse()
            with self.assertRaises(ValueError):
                ScientificSpec.from_dict(raw)
        with (
            patch.object(sampling, "draw", side_effect=AssertionError),
            self.assertRaises(MemoryError),
        ):
            api.sample(spec.manifest.plan(), indices=range(1, 10**11), workers=1)

    def test_reject_mixed_support_and_precision(self):
        spec = self.specification()
        first = api.sample(spec.manifest.plan(), indices=[1, 2], workers=1)
        for change in (
            dict(contacts=np.eye(4, 3)[:, ::-1]),
            dict(energies=[0, 0.25, -0.5, 0.25]),
            dict(multipliers=[1.0, 0.5]),
        ):
            other = api.sample(
                self.specification(**change).manifest.plan(), indices=[3], workers=1
            )
            with self.assertRaises(ValueError):
                api.pool([other, first])
        with self.assertRaises(ValueError):
            api.pool([first, api.sample(spec.manifest.plan(), indices=[2, 3], workers=1)])
        with self.assertRaises(ValueError):
            api.sample(spec.manifest.plan(), indices=[1, 1], workers=1)
        for change in (
            dict(loss=0.01),
            dict(energies=[True, 0.1]),
            dict(multipliers=[False]),
            dict(energies=[1j]),
            dict(energies=[np.inf]),
            dict(route="open"),
            dict(tile=0),
        ):
            with self.assertRaises((ValueError, TypeError)):
                self.specification(**change)


class DelayRecords(TestCase):
    def setUp(self):
        self.store = Path(self.enterContext(TemporaryDirectory()))

    def test_slot_and_companion_are_independent(self):
        plan = fixed(
            np.diag([0.0, 1.0]), [[0.0], [1.0]], [-0.01, 0.0, 0.01], route="open"
        )
        with self.assertRaises(ValueError):
            api.sample(plan, indices=[1, 2], workers=1)
        run = api.save(api.sample(plan, indices=[1], workers=1), store=self.store)
        direct = api.attach(run, estimate(run))
        model = dict(
            law="visible_limit", strength=0, slot=1, steps=[0.01, 0.0001, 1e-6, 1e-8]
        )
        for extra in (
            dict(slot=0),
            dict(slot=-1),
            dict(steps=[0.01]),
            dict(steps=[1e-3, 1e-1, 1.0]),
        ):
            with self.assertRaises(ValueError):
                api.predict(run, model=model | extra, reference=None)
        verified = api.predict(run, model=model, reference=None)
        with (
            patch.object(store, "_commit", side_effect=InterruptedError),
            self.assertRaises(InterruptedError),
        ):
            api.attach(run, verified)
        with (
            patch.object(sampling, "draw", side_effect=AssertionError),
            patch.object(solves, "open_response", side_effect=AssertionError),
        ):
            key = api.attach(run, verified)
            self.assertEqual(api.load(key, store=self.store).values["limit"], 0.8)
            measured = api.load(direct, store=self.store)
            self.assertEqual(measured.point_status("valid")[0, 0, 1], "singular")
            np.testing.assert_array_equal(measured.values["retained"], [[1, 0, 1]])
            self.assertTrue(np.isnan(measured.values["mean"][0, 1]))
            self.assertNotIn("limit", measured.values)

    def test_refuse_foreign_or_damaged_records(self):
        plan = request(np.eye(4, 3))
        run = api.save(api.sample(plan, indices=[1, 2], workers=1), store=self.store)
        result = estimate(run)
        for fields in (
            dict(times=result.times[::-1]),
            dict(unit="E"),
            dict(time_unit="s"),
            dict(membership=run.membership[::-1]),
            dict(coordinate="fit"),
            dict(details=result.details | dict(precision="float32")),
            dict(details=result.details | dict(labels=["a", "b", "c"])),
            dict(values=result.values | dict(valid=~result.values["valid"])),
        ):
            with self.assertRaises(ValueError):
                api.attach(run, replace(result, calculation_digest=None, **fields))
        with self.assertRaises(ValueError):
            api.predict(run, model=dict(law="unavailable"), reference=None)
        self.assertEqual(api.load(run.id, store=self.store).id, run.id)
        path = self.store / "objects" / run.id / "packed.npy"
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            api.load(run.id, store=self.store)

    def test_reissued_calculations_match_their_physical_inputs(self):
        run = api.save(
            api.sample(request(np.eye(4, 3)), indices=[1, 2], workers=1), store=self.store
        )
        contrast = estimate(run, "contrast", channels=[0, 2])
        details = contrast.details | dict(
            channels=[2, 0], contrast_labels=contrast.details["contrast_labels"][::-1]
        )
        state = np.array([1, 1j, 0]) / np.sqrt(2)
        incident = estimate(run, "incident", incident=state)
        with self.assertRaises(ValueError):
            api.attach(run, replace(contrast, details=details, calculation_digest=None))
        with self.assertRaises(ValueError):
            api.attach(
                run,
                replace(
                    incident,
                    values=incident.values | dict(incident=state.conj()),
                    calculation_digest=None,
                ),
            )
        dark = fixed(
            np.diag([0.0, 1.0]),
            [[0.0], [1.0]],
            [-0.01, 0.0, 0.01],
            multipliers=[0.5, 1.0],
            route="open",
        )
        run = api.save(api.sample(dark, indices=[1], workers=1), store=self.store)
        limit = api.predict(
            run,
            model=dict(
                law="visible_limit", strength=0, slot=1, steps=[1e-2, 1e-4, 1e-6, 1e-8]
            ),
            reference=None,
        )
        with self.assertRaises(ValueError):
            api.attach(
                run,
                replace(
                    limit,
                    details=limit.details | dict(strength=1),
                    calculation_digest=None,
                ),
            )

    def test_exact_attempt_and_failed_slot_survive_publication(self):
        v = np.array([1.0, 3.0])
        H = np.outer(v, v)
        for route in ("auto", "open"):
            for grid in ([0.25], [-(2.0**-53), 0.0, 2.0**-53, 0.0]):
                plan = fixed(H, v[:, None], grid, route=route)
                parent = api.save(
                    api.sample(plan, indices=[1], workers=1), store=self.store
                )
                path = self.store / "objects" / parent.id / "manifest.json"
                names = json.loads(path.read_bytes())["equations"]
                self.assertEqual("exact_internal" in names, 0.0 in grid)
                result = estimate(parent)
                with (
                    patch.object(store, "_commit", side_effect=InterruptedError),
                    self.assertRaises(InterruptedError),
                ):
                    api.attach(parent, result)
                with (
                    patch.object(sampling, "draw", side_effect=AssertionError),
                    patch.object(solves, "open_response", side_effect=AssertionError),
                    patch(
                        "rmtpy.families.delays._exact_open", side_effect=AssertionError
                    ),
                ):
                    run = api.load(parent.id, store=self.store)
                    key = api.attach(run, result)
                    self.assertEqual(api.attach(run, result), key)
                    saved = api.load(key, store=self.store)
                np.testing.assert_array_equal(
                    run.rows[0].evidence, parent.rows[0].evidence
                )
                valid = np.array(grid) != 0
                self.assertEqual(saved.parent_id, run.id)
                np.testing.assert_array_equal(saved.values["retained"][0], valid)
                np.testing.assert_array_equal(
                    saved.values["counts"][0].sum(axis=-1), valid
                )
                np.testing.assert_array_equal(np.isnan(run.packed[0, 0, :, 0]), ~valid)
                np.testing.assert_array_equal(np.isnan(saved.values["mean"][0]), ~valid)
                np.testing.assert_allclose(
                    saved.values["mean"][0, valid],
                    10 / ((np.array(grid)[valid] - 10) ** 2 + 25),
                    rtol=1e-13,
                    atol=0,
                )
                if len(grid) > 1:
                    for point in run.rows[0].evidence[0]:
                        self.assertEqual(point[4], 2)
                        self.assertEqual(names[int(point[15])], "internal")
                        self.assertEqual(names[int(point[20])], "exact_internal")
                    self.assertEqual(saved.point_status("valid")[0, 0, 1], "singular")

    def test_unrepresentable_shift_uses_the_original_nonzero_detuning(self):
        H = np.array([[1.0, -1.0], [-1.0, 1.0]])
        grid = [-(2.0**-58), 0.0, 2.0**-58]
        plan = fixed(H, [[1.0], [-1.0]], grid)
        run = api.save(api.sample(plan, indices=[1], workers=1), store=self.store)
        result = api.load(api.attach(run, estimate(run)), store=self.store)
        np.testing.assert_array_equal(result.values["retained"], [[1, 0, 1]])
        np.testing.assert_allclose(
            result.values["mean"], [[0.4, np.nan, 0.4]], rtol=1e-14
        )
        np.testing.assert_array_equal(run.rows[0].evidence[0, :, 3], grid)
