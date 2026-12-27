import math
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from scipy.linalg import expm

from rmtpy import api, draws, ensemble_store, multiplets, sampling, solves
from rmtpy.families import spectra
from rmtpy.power import complete_power
from rmtpy.spectral_power import OrdinaryPower
from tests.test_indexed_spectrum import GUE_INPUT, PAIRED_INPUT, indexed_plan


def doublets(axis):
    def draw(sequence, *, index, frame=False):
        matrix = np.kron(np.eye(2), index * axis).astype(complex, order="F")
        return draws.Draw(
            sequence,
            index,
            sequence.key(index, 1),
            draws.matrix_fingerprint(matrix),
            matrix,
        )

    return draw


class EnsemblePower(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.store, self.work = root / "store", root / "scratch"
        self.store.mkdir()
        self.work.mkdir()
        self.gue = indexed_plan(GUE_INPUT)
        self.gse = indexed_plan(GUE_INPUT | dict(law="GSE", num_majoranas=6))

    def power(self, time, count=4, plan=None, **kwargs):
        return api.ensemble(
            plan or self.gue,
            store=self.store,
            observable="ordinary",
            time=time,
            count=count,
            **kwargs,
        )

    def test_complete_trace_clock_multiplicity_and_omissions(self):
        references = {
            0.0: (1.0, 0.0, 0.0),
            0.5: (0.3100649189821175, 0.6899350810178825, 0.16426823450883526),
            2.0**-30: (1.0, 6.5052130349130266e-18, 2.8438356375953476e-18),
            2.0**-300: (1.0, 1.807439898827163e-180, 7.901450681953166e-181),
        }
        references[-0.5] = references[0.5]
        x, z = np.array([[0.0, 1.0], [1.0, 0.0]]), np.diag([1.0, -1.0])
        for axis in (x, z):
            with patch.object(sampling, "draw", side_effect=doublets(axis)):
                for t, ref in references.items():
                    result = self.power(
                        t, plan=self.gse, scratch=self.work, checkpoint_every=2
                    )
                    self.assertEqual(result, api.load(result.id, store=self.store))
                    values = result.values
                    np.testing.assert_allclose(
                        [values[k] for k in ("estimate", "deficit", "se")],
                        ref,
                        rtol=5e-14,
                        atol=0,
                    )
                    traces = []
                    for j in range(1, 5):
                        H = np.kron(np.eye(2), j * axis)
                        U = expm(-1j * t * H)
                        trace, power, _ = complete_power(
                            np.linalg.eigvalsh(H), times=[t], multiplicity=2
                        )
                        self.assertAlmostEqual(trace[0], np.trace(U), delta=5e-14)
                        self.assertAlmostEqual(
                            abs(U[0, 0]) ** 2, power[0] if axis is x else 1.0, delta=5e-14
                        )
                        traces.append(np.trace(U) / 4)
                    if abs(t) == 0.5:
                        self.assertGreater(
                            abs(values["estimate"] - abs(np.mean(traces)) ** 2), 0.2
                        )
                        self.assertGreater(
                            abs(
                                values["estimate"]
                                - np.mean(np.cos(np.arange(1, 5) * t / 2) ** 2)
                            ),
                            0.3,
                        )
                    losses = np.sin(t * np.arange(1, 5)) ** 2
                    omitted = [np.delete(losses, i).mean() for i in range(4)]
                    se = math.sqrt(3 / 4) * math.hypot(*(omitted - np.mean(omitted)))
                    np.testing.assert_allclose(values["se"], se, rtol=5e-14, atol=0)

    def test_receipts_and_solve_counts(self):
        for plan in (self.gue, indexed_plan(PAIRED_INPUT)):
            with (
                patch.object(spectra, "eigensystem", wraps=spectra.eigensystem) as solve,
                patch.object(np.linalg, "eigh", side_effect=AssertionError),
            ):
                out = self.power(0.5, 7, plan)
            self.assertEqual(solve.call_count, 7 if plan is self.gue else 0)
            self.assertTrue(all(not c.kwargs["vectors"] for c in solve.call_args_list))
            rows = api.save(
                api.sample(plan, indices=range(1, 8), workers=1), store=self.store
            )
            ref = api.estimate(
                rows,
                statistic=dict(kind="power", times=[0.5], window=None),
                uncertainty="delete_draw",
            )
            for key, expected in (("estimate", ref.ordinary), ("se", ref.ordinary_se)):
                self.assertAlmostEqual(out.values[key], expected[0], delta=5e-14)
            moments = [OrdinaryPower.observe(row, plan, 0.5) for row in rows.rows]
            a, b = OrdinaryPower(), OrdinaryPower()
            for m in moments[:3]:
                a = a.merge(m)
            for m in reversed(moments[3:]):
                b = m.merge(b)
            self.assertEqual(
                b.merge(a).merge(OrdinaryPower()).estimates(plan, 0.5)[0], out.values
            )
            record = b.merge(a).record()
            record[2] = "0"
            with self.assertRaises(ValueError):
                OrdinaryPower.restore(record, plan)

    def test_unresolved_is_visible_but_missing_is_rejected(self):
        with patch.object(multiplets, "centers", return_value=np.full(4, np.nan)):
            out = self.power(0.5, 2, self.gse)
        self.assertEqual(out.metadata["unresolved_multiplets"], 2)
        self.assertIsNotNone(out.values["estimate"])
        with (
            patch.object(multiplets, "centers", return_value=None),
            self.assertRaises(ValueError),
        ):
            self.power(0.5, 2, self.gse)
        out = self.power(1e10)
        self.assertEqual(out.metadata["status"], "phase_unresolved")
        self.assertTrue(all(x is None for x in out.values.values()))

    def test_support_and_original_indices(self):
        original = spectra.eigensystem
        for retained in range(3):
            indices = iter(range(1, 5))

            def solve(matrix, *, vectors, keep=retained, ids=indices):
                if next(ids) in (2, 4)[:keep]:
                    return original(matrix, vectors=vectors)
                return solves.Eigensystem(
                    np.full(len(matrix), np.nan), None, 1, "solver_status"
                )

            with patch.object(spectra, "eigensystem", side_effect=solve):
                result = self.power(0.5)
            self.assertEqual(result.metadata["retained"], retained)
            self.assertEqual(
                result.metadata["failures"],
                [
                    [i, ["solver_status"]]
                    for i in range(1, 5)
                    if i not in (2, 4)[:retained]
                ],
            )
            self.assertEqual(result.values["estimate"] is None, retained == 0)
            self.assertEqual(result.values["se"] is None, retained < 2)

    def test_preflight_and_complete_resume(self):
        with patch.object(sampling, "draw", side_effect=AssertionError):
            for t in (True, None, math.inf, math.nan, "0.5", [0.5]):
                with self.assertRaises(ValueError):
                    self.power(t)
            for opts in (
                dict(groups=3),
                dict(channel=0),
                dict(contrast=(1, 0)),
                dict(direction=(0, 1)),
                dict(resume=True),
            ):
                with self.assertRaises(ValueError):
                    self.power(0.5, **opts)
            with self.assertRaises(ensemble_store.CapacityError):
                self.power(0.5, scratch=self.work, max_inodes=1)
        with (
            patch.object(ensemble_store, "_publish", side_effect=OSError),
            self.assertRaises(OSError),
        ):
            self.power(0.5, scratch=self.work, retries=0)
        with patch.object(sampling, "draw", side_effect=AssertionError):
            with self.assertRaises(ValueError):
                self.power(-0.5, scratch=self.work, resume=True)
            recovered = self.power(0.5, scratch=self.work, resume=True, max_attempts=0)
        self.assertEqual(recovered, self.power(0.5))
        self.assertEqual(list(self.work.iterdir()), [])

    def test_saved_selection_and_guarded_attachment(self):
        result = self.power(0.5)
        model = {
            k: result.metadata[k]
            for k in (
                "measurement_id",
                "units",
                "observable",
                "coordinate",
                "time",
                "time_unit",
                "window",
            )
        }
        model.update(law="fixed", source="Constant test", value=0.25)
        with (
            patch.object(sampling, "draw", side_effect=AssertionError),
            patch.object(spectra, "eigensystem", side_effect=AssertionError),
        ):
            ref = api.predict(result, reference=None, model=model)
            for change in (
                dict(units="E"),
                dict(time=-0.5),
                dict(coordinate="fit"),
                dict(law="measured"),
            ):
                with self.assertRaises(ValueError):
                    api.predict(result, reference=None, model=model | change)
            self.assertEqual(api.load(api.attach(result, ref), store=self.store), ref)
            with self.assertRaises(ValueError):
                api.estimate(result, statistic={}, uncertainty="delete_draw")
            with self.assertRaises(ValueError):
                api.attach(replace(result, id="ensemble-" + "0" * 64), ref)
