from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from rmtpy import api, ensemble_store, probes, sampling, solves
from rmtpy.theory import comparison
from tests.test_ordered_grid import ordered_plan
from tests.test_transmission_grid import channel_plan


class ChannelComparison(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.store, self.work = self.root / "store", self.root / "work"
        self.store.mkdir()
        self.work.mkdir()

    def measure(self, p, **fields):
        s = dict(kind=p.experiment, contrast=[1, 0]) | fields
        return api.ensemble(p, count=7, store=self.store, scratch=self.work, statistic=s)

    def test_reject_invalid_measurements_and_unbound_reference_before_draw(self):
        p = ordered_plan()
        t = channel_plan()
        cases = [(p, dict(groups=x)) for x in (0, True, 2, 3.3)]
        cases += [
            (p, dict(reverse=1)),
            (t, dict(columns={1})),
            (p, dict(pairs={(0, 1, 1, 0)})),
            (p, dict(pairs=[[2, 0, 0, 1]])),
            (p, dict(kind="enhancement", directions=[[0, 0]])),
            (t, dict(columns=[2])),
            (t, dict(pairs=[[2, 0, 1, 0]])),
            (t, dict(contrast=[True, 1])),
            (t, dict(contrast=[2, 0])),
            (t, dict(reference=[1, 2])),
            (t, dict(indices=[1, 2, 3], reference=[3, 4, 5, 6, 7])),
            (p, dict(contrast=None, conditional=True)),
            (p, dict(reference="other")),
        ]
        with patch.object(sampling, "draw", side_effect=AssertionError):
            for plan, s in cases:
                with self.subTest(s=s), self.assertRaises(ValueError):
                    self.measure(plan, **s)
        self.assertFalse(list(self.work.iterdir()))

    def test_posthoc_optical_contrast_and_wrong_reference(self):
        p = channel_plan()
        obj = self.measure(p)
        self.work.rmdir()
        model = dict(law="optical", quantity="delta_T_1")
        with (
            patch.object(sampling, "draw", side_effect=AssertionError),
            patch.object(solves, "eigensystem", side_effect=AssertionError),
        ):
            obj = api.load(obj.id, store=self.store)
            out = api.predict(obj, model=model, reference=None)
            means = [
                comparison.calculate(p, law="optical", opening=i)[0]["T"][:, 1]
                for i in (1, 0)
            ]
            np.testing.assert_array_equal(out.value, means[0] - means[1])
            for wrong in (
                dict(parent_id="wrong"),
                dict(units="rad"),
                dict(quantity="delta_T_0"),
                dict(law="analytic"),
            ):
                with self.assertRaises(ValueError):
                    api.predict(obj, model=out.model | wrong, reference=None)
            with self.assertRaises(ValueError):
                api.predict(obj, model=model, reference=obj)
            with (
                patch.object(ensemble_store, "_link", side_effect=OSError),
                self.assertRaises(OSError),
            ):
                api.attach(obj, out)
            self.assertEqual(api.load(obj.id, store=self.store), obj)
            self.assertEqual(api.load(api.attach(obj, out), store=self.store), out)

    def test_fixed_width_binding_and_signed_comparison_gaps(self):
        p = ordered_plan(units="width", law="optical", pairs=((0, 1, 0, 1),))
        results = [self.measure(p, reverse=flag) for flag in (False, True)]
        self.work.rmdir()
        with patch.object(probes, "bind", side_effect=AssertionError):
            y = []
            for obj in results:
                ref = api.predict(
                    obj,
                    model=dict(law="self_consistent_GUE", quantity="m0_normal_0_imag"),
                    reference=None,
                )
                self.assertEqual(ref.value[1], -ref.value[2])
                self.assertNotEqual(ref.value[1], 0)
                self.assertEqual(api.load(api.attach(obj, ref), store=self.store), ref)
                y.append(ref.value)
            np.testing.assert_array_equal(y[0], np.negative(y[1]))
            with self.assertRaises(ValueError):
                api.predict(
                    results[0],
                    model=dict(law="optical_GUE", quantity="m0_anomalous_0_real"),
                    reference=None,
                )

    def test_directed_enhancement_and_bulk_domain(self):
        p = ordered_plan("enhancement")
        obj = self.measure(p)
        for law in ("optical_GUE", "optical_bulk_2"):
            ref = api.predict(obj, model=dict(law=law, quantity="F_1"), reference=None)
            delta = api.predict(
                obj, model=dict(law=law, quantity="difference_1"), reference=None
            )
            self.assertEqual(delta.value, [ref.value[1] - ref.value[0]])
        lossy = self.measure(ordered_plan("enhancement", loss=0.25))
        with self.assertRaises(ValueError):
            api.predict(
                lossy, model=dict(law="optical_bulk_2", quantity="F_0"), reference=None
            )

    def test_equivalent_slots_and_logical_tiles(self):
        first = self.measure(ordered_plan(tile=1), kind="enhancement")
        second = self.measure(ordered_plan(tile=16), kind="enhancement")
        self.assertEqual(first.metadata["input_digest"], second.metadata["input_digest"])
        self.assertEqual(
            first.metadata["diagnostics"]["support"],
            second.metadata["diagnostics"]["support"],
        )
        for key, v in first.values.items():
            w = second.values[key]
            self.assertEqual(v["retained"], w["retained"])
            for field in ("estimate", "se"):
                np.testing.assert_allclose(
                    np.array(v[field], float),
                    np.array(w[field], float),
                    atol=2.0e-11,
                    rtol=2.0e-10,
                    equal_nan=True,
                )

    def test_lossy_center_and_failed_outside_gap_are_separate(self):
        p = ordered_plan(loss=0.25, gaps=(0.0, 0.25, 1.0e5), pairs=((0, 1, 0, 1),))
        self.assertGreater(p.binding["shift"], 0)
        out = self.measure(p)
        with self.assertRaises(ValueError):
            api.predict(out, model=dict(law="optical", quantity="T_0"), reference=None)
        ref = api.predict(
            out,
            model=dict(law="optical_GUE", quantity="m0_normal_0_imag"),
            reference=None,
        )
        self.assertEqual(ref.model["status"], ["ok", "ok", "outside_support"])
        self.assertIsNone(ref.value[-1])

    def test_csv_names_both_denominators_and_plot_fits_canvas(self):
        import csv

        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        for p in (ordered_plan("enhancement"), ordered_plan(), channel_plan()):
            out = self.measure(p, indices=[1, 2, 3, 4], reference=[5, 6, 7])
            path = self.root / (p.experiment + ".csv")
            api.export(out, selection="values_and_errors", destination=path)
            with path.open() as stream:
                rows = list(csv.DictReader(stream))
            paired = [
                r for r in rows if r["quantity"].startswith(("delta_", "difference_"))
            ]
            self.assertTrue(paired)
            for r in paired:
                self.assertEqual(
                    [
                        r[k]
                        for k in (
                            "count",
                            "retained",
                            "reference_count",
                            "reference_retained",
                        )
                    ],
                    ["4", "4", "3", "3"],
                )
        obj = self.measure(ordered_plan("enhancement"))
        ref = api.predict(
            obj, model=dict(law="self_consistent_bulk_2", quantity="F_0"), reference=None
        )
        fig = Figure(figsize=(7.2, 4.8), layout="constrained")
        canvas = FigureCanvasAgg(fig)
        ax = fig.subplots()
        api.plot(obj, predictions=[ref], axes=ax, quantity="F_0")
        canvas.draw()
        box = ax.get_legend().get_window_extent(canvas.get_renderer())
        self.assertGreaterEqual(box.x0, 0)
        self.assertLessEqual(box.x1, fig.bbox.width)
        self.assertGreater(ax.get_window_extent().width, 0.6 * fig.bbox.width)
