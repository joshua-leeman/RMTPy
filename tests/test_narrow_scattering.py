import csv
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from matplotlib.figure import Figure
from numpy.testing import assert_allclose, assert_array_equal

from rmtpy import api, sampling, solves, store
from rmtpy.ensembles import GOE, GUE, Poisson
from rmtpy.families import transmission
from tests.test_transmission_measurement import experiment, prescribed


class NarrowScattering(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def assert_contradiction_rejected(self, parent, result, field):
        values = result.values.copy()
        values[field] = values[field].copy()
        values[field].flat[0] += 1
        forged = replace(result, values=values, id=None, calculation_digest=None)
        with self.assertRaisesRegex(ValueError, "support"):
            api.attach(parent, forged)

    def test_phase_across_a_rotated_pole_and_absorption(self):
        H = np.array([[1, -3j], [3j, 9]])
        v = np.array([3, -1j])
        for precision in ("complex64", "complex128"):
            source = GUE(num_majoranas=4, seed=173, dtype=precision)
            w = 2.0**-29
            half_width = 5 * w**2
            probes = (-half_width, 0.0, half_width, 0.0)
            plan = experiment(
                source, v[:, None], energies=probes, multipliers=(w, -w), tile=1
            )
            row = transmission.measure(prescribed(plan, H), plan=plan)
            transmission.validate(row, plan)
            assert_allclose(row.amplitudes[0, :, 0], [1j, -1, -1j, -1], atol=1e-15)
            assert_array_equal(row.amplitudes[0], row.amplitudes[1])
            assert_array_equal(
                row.evidence[..., transmission.EVIDENCE.index("recovery")],
                transmission.RECOVERY.index("exact"),
            )
            loss = api.plan(
                source,
                "correlations",
                sequence=source.sequence,
                measurements=dict(
                    coordinate="raw",
                    fields=("amplitudes",),
                    contacts=v[:, None],
                    multipliers=[w],
                    center=0.0,
                    gaps=[0.0],
                    units="energy",
                    pairs=((0, 0, 0, 0),),
                    loss=half_width,
                ),
            )
            z = loss.requests[0][1]
            self.assertGreater(z.imag, 0)
            row = transmission.measure(prescribed(loss, H), plan=loss)
            transmission.validate(row, loss)
            assert_allclose(
                row.amplitudes, (z - 1j * half_width) / (z + 1j * half_width), atol=1e-15
            )

    def test_paired_levels_are_not_frame_eigenvalues(self):
        source = Poisson(
            num_majoranas=6, eigvec_ensemble_flag="GSE", dtype="complex128", seed=481
        )
        draw = api.draw(source.sequence, index=1, frame=True)
        z = float(draw.levels[0])
        self.assertEqual(z, draw.levels[1])
        w = 2.0**-30
        plan = experiment(
            source, np.eye(4), energies=(z,), multipliers=(w,), columns=(2,)
        )
        row = transmission.measure(draw, plan=plan)
        transmission.validate(row, plan)
        u = np.linalg.eigh(draw.matrix)[1][:, :2]
        expected = np.eye(4) - 2 * u @ u.conj().T
        assert_allclose(
            row.amplitudes[0, 0], [expected[a, b] for a, b in plan.slots], atol=2e-14
        )
        self.assertEqual(row.frame_fingerprint, draw.frame_fingerprint)

    def test_large_weak_case_unavailable_and_broad_case_verified(self):
        model = GOE(num_majoranas=12, seed=821)
        H = np.eye(32)
        H[:2, :2] = [[1, 3], [3, 9]]
        W = np.zeros((32, 1))
        W[:2, 0] = [3, -1]
        plan = experiment(model, W, energies=(0.0, 0.25), multipliers=(2.0**-30, 1.0))
        with patch.object(solves, "exact_response", side_effect=AssertionError):
            row = transmission.measure(prescribed(plan, H), plan=plan)
        transmission.validate(row, plan)
        self.assertEqual(row.evidence[0, 0, 0], transmission.REASONS.index("size_limit"))
        self.assertTrue(np.isnan(row.amplitudes[0, 0, 0]))
        self.assertTrue(np.isfinite(row.amplitudes[0, 1, 0]))
        self.assertAlmostEqual(row.amplitudes[1, 0, 0], -1)
        self.assertEqual(row.evidence[1, 0, -2], transmission.RECOVERY.index("physical"))

    def test_many_orthogonal_channels_keep_regular_probes(self):
        model = GUE(num_majoranas=14, seed=123)
        W = np.eye(model.dimension, 46)
        plan = experiment(model, W, energies=(-1.0, 1.0), multipliers=(1.0,))
        draw = api.draw(plan.sequence, index=3)
        row = transmission.measure(draw, plan=plan)
        transmission.validate(row, plan)
        levels, vectors = np.linalg.eigh(draw.matrix)
        A = vectors.conj().T @ W
        identity = np.eye(W.shape[1])
        for j, z in enumerate(plan.energies):
            K = A.conj().T @ (A / (z - levels)[:, None]) / 2
            S = np.linalg.solve(identity + 1j * K, identity - 1j * K)
            assert_allclose(row.amplitudes[0, j], S.diagonal(), rtol=1e-12)

    def test_dark_gap_survives_publication_plot_and_export(self):
        plan = experiment(
            GOE(num_majoranas=4, seed=327),
            np.array([[1.0], [3.0]]),
            energies=(-0.25, 0.0, 0.25),
            multipliers=(1.0,),
        )
        draw = prescribed(plan, np.array([[1.0, 3.0], [3.0, 9.0]]))

        def dark(sequence, *, index, **kwargs):
            real = api.draw(sequence, index=index)
            return replace(
                real, matrix=draw.matrix.copy(order="F"), fingerprint=draw.fingerprint
            )

        with patch.object(sampling, "draw", side_effect=dark):
            sample = api.sample(plan, indices=[1, 2, 3], workers=1)
        parent = api.save(sample, store=self.root)
        with (
            patch.object(sampling, "draw", side_effect=AssertionError),
            patch.object(solves, "exact_response", side_effect=AssertionError),
        ):
            estimate = api.estimate(
                parent, statistic={"kind": "transmission"}, uncertainty="delete_draw"
            )
            with (
                patch.object(store, "_commit", side_effect=InterruptedError),
                self.assertRaises(InterruptedError),
            ):
                api.attach(parent, estimate)
            self.assertEqual(api.load(parent.id, store=self.root).id, parent.id)
            result = api.load(api.attach(parent, estimate), store=self.root)
            assert_array_equal(result.values["retained"], [[3, 0, 3]])
            self.assert_contradiction_rejected(parent, result, "retained")
            self.assertTrue(np.isnan(result.values["T"][:, :, 1]).all())
            axes = Figure().subplots()
            api.plot(result, axes=axes, predictions=())
            self.assertIn("3 singular", axes.get_title())
            self.assertNotIn(0, axes.lines[0].get_xdata())
            path = self.root / "table.csv"
            api.export(result, selection="all_series", destination=path)
            with path.open() as stream:
                metadata = json.loads(next(csv.DictReader(stream))["settings"])
            self.assertEqual(metadata["probe_counts"], {"reduced": 6, "singular": 3})

    def test_repeated_narrow_slots_and_semantic_corruption(self):
        model = GOE(num_majoranas=4, seed=629021, dtype="complex128")
        e = 3.924644571144528
        plan = experiment(
            model,
            np.eye(2),
            energies=(e, np.nextafter(e, np.inf), e),
            multipliers=(2.0**-26,),
            columns=(1,),
        )
        sample = api.sample(plan, indices=range(1, 10), workers=1)
        row = sample.rows[0]
        self.assertAlmostEqual(
            row.amplitudes[0, 0, 0], 0.5287330532605354 + 0.6122291897353322j
        )
        parent = api.save(sample, store=self.root)
        result = api.estimate(
            parent, statistic={"kind": "transmission"}, uncertainty="delete_draw"
        )
        assert_array_equal(result.values["retained"], 9)
        assert_allclose(
            [result.values[k][0, 0, 0, 0] for k in ("T", "T_se")],
            0.10472598816432543,
            rtol=1e-11,
        )
        for name, value in (
            ("recovery", 0),
            ("open_residual", 1e-25),
            ("sensitivity", 0),
            ("status", 1),
            ("response_scale", 3),
        ):
            bad = row.evidence.copy()
            bad[..., transmission.EVIDENCE.index(name)] = value
            receipt = replace(
                sample.receipts[0],
                observations=(replace(row, evidence=bad), *sample.rows[1:]),
            )
            staged = replace(
                sample, receipts=(replace(receipt, checksum=sampling._checksum(receipt)),)
            )
            with self.subTest(name=name), self.assertRaises(ValueError):
                api.pool([staged])

    def test_ordered_observations_and_unequal_deletions_reopen(self):
        model = GOE(num_majoranas=4, seed=629021, dtype="complex128")
        W = np.array(
            [
                [0.2566822847503616, 0.33733039799970393],
                [0.3373303979997039, 0.44331773015079956],
            ]
        )
        for family in ("correlations", "enhancement"):
            correlation = family == "correlations"
            options = (
                dict(gaps=[0.0], pairs=((0, 1, 0, 1), (1, 0, 1, 0)), units="energy")
                if correlation
                else {}
            )
            plan = api.plan(
                model,
                family,
                sequence=model.sequence,
                measurements=dict(
                    coordinate="raw",
                    fields=("amplitudes",),
                    contacts=np.eye(2) if correlation else W,
                    multipliers=[2.0**-26 if correlation else 1.0],
                    center=3.924644571144528,
                    directions=((0, 1), (1, 0)),
                    **options,
                ),
            )
            pieces = [
                api.sample(plan, indices=indices, workers=1)
                for indices in (range(5, 10), range(1, 5))
            ]
            parent = api.save(api.pool(pieces), store=self.root)
            estimate = api.estimate(
                parent,
                statistic={"kind": family, "groups": 4},
                uncertainty="delete_group",
            )
            result = api.load(api.attach(parent, estimate), store=self.root)
            for name in ("retained", "labels", "sizes", "T_labels", "T_sizes"):
                self.assert_contradiction_rejected(parent, result, name)
            v = result.values
            assert_array_equal(v["retained"], 9)
            assert_array_equal(v["sizes"].reshape(4, 2), [[3, 3], [2, 2], [2, 2], [2, 2]])
            if correlation:
                assert_allclose(v["normal"], 0.0384018641806456, rtol=1e-11)
                assert_allclose(v["residual"], 0.01327232855293876, rtol=1e-11)
                assert_allclose(v["residual_se"], 0.01083681088442393, rtol=1e-11)
            else:
                assert_allclose(v["F"], 1.5573944354504186, rtol=1e-11)
                assert_allclose(v["se"], 0.1920947147962079, rtol=1e-11)
