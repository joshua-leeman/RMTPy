import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from rmtpy import api, ensemble, ensemble_grid, ensemble_store, sampling
from rmtpy.records import environment
from tests.resonance_support import plan
from tests.support import build_compound
from tests.test_partial_widths_statistics import width_plan


class RefitRecovery(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.store, self.work = root / "store", root / "work"
        self.store.mkdir()
        self.work.mkdir()
        w = dict(kind="widths", channel=0, state=0, edges=[0.0, 1.0, 2.0])
        p = plan(build_compound(), (0.0, 1.0))
        self.designs = [
            (width_plan(), w),
            (width_plan(), w | dict(scale="raw")),
            (p, dict(kind="open_powers", times=[0.0, 0.5], window=None)),
            (p, dict(kind="delay_correlation", opening=1, separations=[0.0])),
            (
                p,
                dict(
                    kind="resonance_histogram",
                    observable="centers",
                    opening=1,
                    edges=[-3.0, 0.0, 3.0],
                ),
            ),
            (
                p,
                dict(
                    kind="complex_histogram",
                    opening=1,
                    edges=[-1.0, 1.0],
                    width_edges=[0.01, 1.0, 100.0],
                ),
            ),
            (p, dict(kind="visible_delay", opening=1, energies=[0.0, 0.3])),
        ]

    def calculate(self, design, **settings):
        p, s = design
        return api.ensemble(
            p,
            count=5,
            store=self.store,
            scratch=self.work,
            statistic=s,
            checkpoint_every=3,
            **settings,
        )

    def prefix(self, design):
        commit = ensemble._checkpoint

        def stop(state, space):
            commit(state, space)
            if state.completed == 3:
                raise KeyboardInterrupt

        with (
            patch.object(ensemble, "_checkpoint", stop),
            self.assertRaises(KeyboardInterrupt),
        ):
            self.calculate(design)
        return next(self.work.glob("*/checkpoint.json"))

    def test_interrupted_staging_does_not_mask_prior_prefix(self):
        for design in self.designs:
            path = self.prefix(design)
            self.assertNotIn(b'"observation"', path.read_bytes())
            pending = path.with_name(".checkpoint-next")
            pending.write_bytes(b'{"digest":"aa')
            with patch.object(sampling, "draw", wraps=sampling.draw) as draw:
                r = self.calculate(design, resume=True, max_attempts=2)
            self.assertEqual(
                [call.kwargs["index"] for call in draw.call_args_list], [4, 5]
            )
            self.assertEqual(r, self.calculate(design))

    def test_rehashed_projection_cannot_replace_prior_prefix(self):
        for j in (0, 2, 3):
            design = self.designs[j]
            path = self.prefix(design)
            held = path.read_bytes()
            p, s = design
            spec = ensemble_grid.specification(p, 5, s, dict(environment()))
            state = ensemble_grid.GridReduction(spec, p)
            state.restore(json.loads(held)["state"])
            state.accept(ensemble._measure(p, s, state.work, 4, environment()))
            data = state.snapshot()
            samples = data["summary"]["samples"]
            samples[0] = samples[1]
            pending = path.with_name(".checkpoint-next")
            pending.write_bytes(
                ensemble_store.encode(
                    dict(state=data, digest=ensemble_store.identity(data))
                )
            )
            with (
                patch.object(sampling, "draw", side_effect=AssertionError),
                self.assertRaises(ValueError),
            ):
                self.calculate(design, resume=True)
            self.assertEqual(held, path.read_bytes())
            pending.unlink()
            self.assertEqual(self.calculate(design, resume=True), self.calculate(design))

    def test_reordered_conflicting_and_duplicate_contributions(self):
        for p, s in self.designs:
            state = ensemble_grid.GridReduction(
                ensemble_grid.specification(p, 5, s, dict(environment())), p
            )
            a, b = [ensemble._measure(p, s, state.work, i, environment()) for i in (1, 2)]
            with self.assertRaises(ValueError):
                state.accept(b)
            state.accept(a)
            state.accept(a)
            self.assertEqual(state.completed, 1)
            row = replace(a.observations[0], fingerprint="0" * 64)
            other = replace(a, observations=(row,))
            with self.assertRaises(ValueError):
                state.accept(replace(other, checksum=sampling._checksum(other)))
            state.accept(b)
            self.assertEqual(state.completed, 2)

    def test_capacity_checks_before_drawing(self):
        with patch.object(sampling, "draw", side_effect=AssertionError):
            for design in self.designs:
                for setting in (dict(max_inodes=2), dict(max_bytes=4096)):
                    with self.assertRaises(ensemble_store.CapacityError):
                        self.calculate(design, **setting)
                with (
                    patch.object(ensemble_grid.psutil, "virtual_memory") as memory,
                    self.assertRaises(MemoryError),
                ):
                    memory.return_value.available = 1
                    self.calculate(design)

    def test_refit_is_read_from_disk_without_new_work(self):
        for design in (self.designs[0], self.designs[2], self.designs[3]):
            with (
                patch.object(
                    ensemble_grid.GridReduction,
                    "estimates",
                    side_effect=KeyboardInterrupt,
                ),
                self.assertRaises(KeyboardInterrupt),
            ):
                self.calculate(design)
            with patch.object(sampling, "draw", side_effect=AssertionError):
                out = self.calculate(design, resume=True, max_attempts=0)
            self.assertEqual(out, self.calculate(design))
            self.assertFalse(list(self.work.iterdir()))
