import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from numpy.testing import assert_allclose, assert_array_equal

from rmtpy import api, solves
from rmtpy.families import widths
from tests.test_partial_widths_statistics import estimate, width_plan
from tests.test_width_recovery import guarded

W = np.array(
    [[0.5, 0.125 + 0.25j], [0.375j, 0.625], [-0.5 + 0.25j, 0.25j], [0.125, -0.25 + 0.5j]]
)
EDGES = np.array([0.0, 0.1, 0.2, 0.3, 0.4])


def deleted(samples, edges, scale):
    values = []
    for omit in range(len(samples)):
        subset = np.delete(samples, omit)
        divisor = subset.mean() if scale == "mean" else scale
        counts = [
            np.count_nonzero((subset >= left * divisor) & (subset < right * divisor))
            for left, right in zip(edges[:-1], edges[1:], strict=True)
        ]
        values.append(np.array(counts) / len(subset) / np.diff(edges))
    return np.array(values)


def error(replicates):
    n = len(replicates)
    return replicates.std(axis=0) * np.sqrt(n - 1)


class WidthInference(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def save(self, plan, indices=None):
        if indices is None:
            indices = range(1, 19)
        return api.save(api.sample(plan, indices=indices, workers=1), store=self.root)

    def test_reopened_artist_mass_all_valid_mean_and_export(self):
        run = self.save(width_plan(W, states=(0, 3)))
        with guarded():
            cfg = dict(channel=0, state=0, scale="raw", edges=EDGES)
            result = estimate(run, **cfg)
            key = api.attach(run, result)
            wide = estimate(run, **(cfg | dict(edges=[0.0, 0.5, 1.0])))
            self.assertEqual(wide.details["visible_mass"], 1.0)
            assert_array_equal(wide.values["mean"], result.values["mean"])
            assert_array_equal(wide.values["mean_se"], result.values["mean_se"])
            unavailable = api.predict(
                run, model=dict(cfg, law="finite_frame"), reference=None
            )
            self.assertEqual(
                unavailable.details["theory"]["reason"], "nonorthogonal_contacts"
            )
            self.assertTrue(np.isnan(unavailable.values["density"]).all())
        with guarded(render=True):
            saved = api.load(key, store=self.root)
            self.assertEqual(saved.details["above"], 1)
            self.assertEqual(saved.details["visible_mass"], 17 / 18)
            assert_array_equal(saved.values["counts"], [6, 6, 2, 3])
            self.assertAlmostEqual(saved.values["mean"][0], 0.174509546661588, places=12)
            self.assertAlmostEqual(
                saved.values["mean_se"][0], 0.0325673889589153, places=12
            )
            self.assertEqual(
                [row.index for row in run.rows if row.intensity[0, 0, 0] >= 0.4], [7]
            )
            figure = Figure()
            axes = figure.subplots()
            (bars,) = api.plot(saved, predictions=[], axes=axes)
            FigureCanvasAgg(figure).draw()
            self.assertIn("17/18 visible", axes.get_legend_handles_labels()[1][0])
            self.assertIn("[E]", axes.get_xlabel())
            self.assertEqual(axes.get_ylabel(), "Density [1/E]")
            self.assertAlmostEqual(
                sum(b.get_width() * b.get_height() for b in bars), 17 / 18
            )
            table = self.root / "bars.csv"
            api.export(saved, selection="values_and_errors", destination=table)
            with table.open() as stream:
                for b, row, count in zip(
                    bars, csv.DictReader(stream), [6, 6, 2, 3], strict=True
                ):
                    self.assertEqual(int(row["counts"]), count)
                    self.assertEqual(float(row["mean"]), saved.values["mean"][0])
                    self.assertAlmostEqual(float(row["left"]), b.get_x())
                    self.assertAlmostEqual(
                        float(row["right"]) - float(row["left"]), b.get_width()
                    )
                    self.assertEqual(float(row["density"]), b.get_height())
                    self.assertAlmostEqual(b.get_height() * b.get_width(), count / 18)

    def test_uneven_pool_and_paired_deletions_refit_both_means(self):
        plan = width_plan(W, multipliers=(1.0, 0.5), states=(0, 3))
        direct = self.save(plan)
        pieces = [self.save(plan, indices) for indices in (range(8, 19), range(1, 8))]
        edges = np.array([0.05, 0.2, 0.4, 0.8, 1.3, 2.0, 3.0])
        with guarded():
            pooled = api.save(api.pool(pieces), store=self.root)
            assert_array_equal(pooled.intensity, direct.intensity)
            x = pooled.intensity[:, 0, 0, 0]
            y = pooled.total[:, 1, 1]
            for scale in ("mean", 0.16):
                cfg = dict(
                    state=0,
                    channel=0,
                    edges=edges,
                    scale=scale,
                    contrast=dict(state=3, channel="total", strength=1),
                )
                observed = estimate(pooled, **cfg)
                values = observed.values
                for name, array in estimate(direct, **cfg).values.items():
                    assert_array_equal(values[name], array)
                assert_allclose(values["mean_spread"], x.std(ddof=1))
                assert_allclose(
                    values["contrast_mean_se"], (x - y).std(ddof=1) / np.sqrt(len(x))
                )
                assert_allclose(values["contrast_mean"], np.mean(x - y))
                assert_allclose(
                    values["scale_se"], values["mean_se"] if scale == "mean" else 0
                )
                dx, dy = deleted(x, edges, scale), deleted(y, edges, scale)
                assert_allclose(values["density_se"], error(dx), atol=1.0e-14)
                assert_allclose(
                    values["contrast_density_se"], error(dx - dy), atol=1.0e-14
                )
                self.assertFalse(
                    np.allclose(
                        values["contrast_density_se"], np.hypot(error(dx), error(dy))
                    )
                )
                assert_array_equal(
                    api.load(api.attach(pooled, observed), store=self.root).values[
                        "contrast_mean"
                    ],
                    values["contrast_mean"],
                )

    def test_complex_frame_support_constant_and_joint_errors(self):
        run = self.save(width_plan())
        edges = np.array([0.0, 0.3, 0.6, 1.0, 1.5, 2.0, 2.3])
        settings = dict(channel="total", state=0, edges=edges, scale=0.5)

        def predict(law, scale):
            return api.predict(
                run, model=dict(settings, law=law, scale=scale), reference=None
            )

        finite = predict("finite_frame", 0.5)
        limit = predict("porter_thomas", 0.5)
        self.assertEqual(finite.details["theory"]["relative_variance"], 0.2)
        self.assertEqual(limit.details["theory"]["relative_variance"], 0.5)
        self.assertEqual(finite.values["density"][-1], 0.0)
        self.assertGreater(limit.values["density"][-1], 0.0)
        scaled = predict("finite_frame", "mean")
        samples = run.total[:, 0, 0]
        divisors = np.array([np.delete(samples, i).mean() for i in range(len(samples))])
        x = np.minimum(1.0, edges * divisors[:, None])
        replicas = np.diff(3 * x**2 - 2 * x**3) / np.diff(edges)
        assert_allclose(scaled.values["density_se"], error(replicas), atol=2.0e-14)
        assert_allclose(
            scaled.values["difference_se"],
            error(deleted(samples, edges, "mean") - replicas),
            atol=2.0e-14,
        )
        constant = self.save(width_plan(np.eye(4), channels=(0, 1, 2, 3)))
        point = api.predict(
            constant,
            model=dict(settings, law="finite_frame", scale="raw"),
            reference=None,
        )
        assert_allclose(point.values["density"] * np.diff(edges), [0, 0, 0, 1, 0, 0])
        assert_allclose(constant.total, 1.0, atol=2.0e-14)

    def test_half_open_tails_zero_and_failed_draw(self):
        plan = width_plan(20 * np.eye(4, 2))
        original = solves.eigensystem

        def fail_second(matrix, *, vectors):
            if solve.call_count == 2:
                return solves.Eigensystem(np.full(4, np.nan), None, 17, "solver_status")
            return original(matrix, vectors=vectors)

        samples = [np.full(plan.intensity_shape, value) for value in (50.0, 100.0, 200.0)]
        with (
            patch.object(solves, "eigensystem", side_effect=fail_second) as solve,
            patch.object(widths, "intensities", side_effect=samples),
        ):
            run = self.save(plan, [1, 2, 3, 4])
        self.assertEqual(run.rows[1].status, 17)
        self.assertEqual(run.rows[1].index, 2)
        cfg = dict(state=0, channel=0, edges=[0.0, 50.0, 100.0], scale="raw")
        result = estimate(run, **cfg)
        self.assertEqual(result.details["invalid_by_reason"], {"solver_status": 1})
        self.assertEqual(result.details["visible_mass"], 1 / 3)
        self.assertEqual(result.details["above"], 2)
        assert_array_equal(result.values["counts"], [0, 1])
        assert_allclose(result.values["mean"], 350 / 3)
        samples = [np.full(plan.intensity_shape, value) for value in (0.0, 0.0, 100.0)]
        with patch.object(widths, "intensities", side_effect=samples):
            sparse = self.save(plan, [1, 2, 3])
        scaled = estimate(sparse, state=0, channel=0, edges=[0.1, 1.0, 2.0])
        self.assertEqual(
            (scaled.details["zeros"], scaled.details["below"], scaled.details["above"]),
            (2, 2, 1),
        )
        assert_array_equal(scaled.point_status("density_se"), ["zero_deleted_mean"] * 2)

    def test_orthogonality_does_not_establish_vector_law(self):
        frame = np.eye(4, 2, dtype=complex)
        frame[2, 0] = 1j
        ensemble = dict(
            law="GOE", num_majoranas=6, radius=6.0, energy_unit="E", precision="float64"
        )
        cfg = dict(law="finite_frame", state=0, channel=0, scale="raw", edges=EDGES)
        run = self.save(width_plan(frame, ensemble=ensemble))
        for channel, reason in [(0, "requires_real_opening"), (1, "ok")]:
            curve = api.predict(run, model=dict(cfg, channel=channel), reference=None)
            self.assertEqual(curve.details["theory"]["reason"], reason)
        run = self.save(width_plan(frame))
        curve = api.predict(run, model=dict(cfg, channel="total"), reference=None)
        self.assertEqual(curve.details["theory"]["reason"], "unequal_contact_strengths")
        with self.assertRaises(ValueError):
            api.plot(
                estimate(run, state=0, channel=1, scale="raw", edges=EDGES),
                predictions=[curve],
                axes=Figure().subplots(),
            )

    def test_invalid_axes_forged_scale_and_budget_refused(self):
        from dataclasses import replace

        run = self.save(width_plan(), [1, 2])
        for args in (
            dict(edges=[1.0, 1.0]),
            dict(edges=[-0.1, 0.2]),
            dict(edges=[1.0, np.inf]),
            dict(strength=1),
            dict(state=3),
            dict(channel=True),
            dict(scale=-1.0),
            dict(scale=np.inf),
        ):
            with self.subTest(args=args), self.assertRaises((TypeError, ValueError)):
                estimate(run, **(dict(state=0, channel=0, edges=EDGES) | args))
        item = estimate(run, state=0, channel=0, edges=EDGES)
        with self.assertRaisesRegex(ValueError, "bound calculation"):
            api.attach(run, replace(item, details=dict(item.details, divisor=5.0)))
        with patch("rmtpy.families.width_statistics.psutil.virtual_memory") as memory:
            memory.return_value.available = 1
            with self.assertRaises(MemoryError):
                estimate(run, state=0, channel=0, edges=EDGES)

    def test_absent_data_withholds_histogram_but_allows_fixed_prediction(self):
        with patch.object(
            solves,
            "eigensystem",
            return_value=solves.Eigensystem(
                np.full(4, np.nan), None, 17, "solver_status"
            ),
        ):
            run = self.save(width_plan(), [1, 2])
        cfg = dict(state=0, channel=0, scale="raw", edges=EDGES)
        empty = estimate(run, **cfg)
        self.assertEqual(empty.retained, 0)
        self.assertEqual(empty.details["reason"], "no_valid_draws")
        assert_array_equal(empty.point_status("density"), ["no_valid_draws"] * 4)
        fixed = api.predict(run, model=dict(cfg, law="finite_frame"), reference=None)
        self.assertTrue(np.isfinite(fixed.values["density"]).all())
        assert_array_equal(fixed.values["density_se"], np.zeros(4))
        self.assertTrue(np.isnan(fixed.values["difference"]).all())
        for item in (empty, fixed):
            self.assertEqual(
                api.load(api.attach(run, item), store=self.root).details, item.details
            )
