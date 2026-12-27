from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from rmtpy import api, channel_grid, probes
from rmtpy.ensembles import GUE
from rmtpy.theory.transmission import PreparedTransmission
from tests.test_probes import check_center, fail_grouped, paired, plan


def ordered_plan(kind="correlations", **changes):
    source = GUE(num_majoranas=6, seed=231)
    settings = dict(
        contacts=np.eye(4, 3) * [0.75, 1.0, 1.25],
        fields=("amplitudes",),
        coordinate="raw",
        units="energy",
        multipliers=(0.5, 1.0),
        pairs=((0, 1, 1, 0), (1, 0, 0, 1)),
        directions=((0, 1), (1, 0)),
        gaps=(0.0, 0.375, -0.375) if kind == "correlations" else (0.0,),
    )
    return api.plan(
        source, kind, sequence=source.sequence, measurements=settings | changes
    )


def jack(x, indices, f, groups):
    labels = (np.asarray(indices) - 1) % groups
    n = len(x)
    point = f(x)
    sizes, pseudo = [], []
    for group in np.unique(labels):
        mask = labels != group
        m = n - mask.sum()
        sizes.append(m)
        pseudo.append((n * point - (n - m) * f(x[mask])) / m)
    center = np.average(pseudo, weights=sizes)
    variance = np.average((np.array(pseudo) - center) ** 2, weights=sizes) / (
        len(sizes) - 1
    )
    return point, center, np.sqrt(variance)


def ratio(x):
    a, b, c = (np.var(z, ddof=1) for z in x.T)
    return np.sqrt(a * b) / c


def projected(p, index, values, excluded=()):
    z = np.zeros(p.amplitude_shape, complex)
    for i, (a, b) in enumerate(p.slots):
        if (a, b) in values:
            z[..., i] = values[a, b]
    evidence = np.zeros(p.evidence_shape)
    for position in excluded:
        evidence[position][0] = 10
        z[position] = np.nan
    return SimpleNamespace(index=index, evidence=evidence, amplitudes=z)


class OrderedGrid(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.store, self.work = root / "store", root / "work"
        self.store.mkdir()
        self.work.mkdir()

    def measure(self, p, **stat):
        return api.ensemble(
            p,
            count=7,
            store=self.store,
            scratch=self.work,
            statistic=dict(kind=p.experiment, **stat),
        )

    def test_unbiased_ordered_components_and_errors(self):
        p = ordered_plan()
        samples = api.sample(p, indices=range(1, 8), workers=1)
        z = np.stack([row.amplitudes for row in samples.rows])
        for reverse in (False, True):
            values = self.measure(p, reverse=reverse, contrast=[0, 1]).values
            for k in range(3):
                a = z[:, :, k, int(reverse), p.slots.index((0, 1))]
                b = z[:, :, k, int(not reverse), p.slots.index((1, 0))]
                data = np.stack([a, b], axis=-1)
                for field in ("normal", "anomalous", "difference"):
                    for part in ("real", "imag"):

                        def stat(x, field=field, part=part):
                            u, v = (x - x.mean(0)).transpose(2, 0, 1)
                            products = u * (v if field == "anomalous" else v.conj())
                            means = products.sum(0) / (len(x) - 1)
                            return getattr(
                                means[0] - means[1]
                                if field == "difference"
                                else means[0],
                                part,
                            )

                        point, _, se = jack(data, np.arange(1, 8), stat, 3)
                        prefix = "" if field == "difference" else "m0_"
                        curve = values[f"{prefix}{field}_0_{part}"]
                        self.assertAlmostEqual(curve["estimate"][k], point, places=13)
                        self.assertAlmostEqual(curve["se"][k], se, places=13)
                self.assertGreater(
                    abs(
                        values["m0_anomalous_0_imag"]["estimate"][k]
                        - values["m0_normal_0_imag"]["estimate"][k]
                    ),
                    1.0e-8,
                )

    def test_swapping_both_labels_and_endpoints_conjugates_the_normal(self):
        p = ordered_plan()
        first = self.measure(p, groups=4).values
        other = self.measure(p, reverse=True, groups=4).values
        self.assertEqual(first["m1_normal_0_real"], other["m1_normal_1_real"])
        a, b = first["m1_normal_0_imag"], other["m1_normal_1_imag"]
        self.assertEqual(a["se"], b["se"])
        self.assertEqual(a["estimate"], [-x for x in b["estimate"]])

    def test_original_groups_and_common_contrast_support_after_loss(self):
        p = ordered_plan("enhancement")
        s = channel_grid.request(
            p, 10, dict(kind="enhancement", groups=3, contrast=[0, 1])
        )
        summary = channel_grid.ChannelSummary(p, s)
        data = np.random.default_rng(123).normal(size=(10, 2, 3)) * 0.1
        for i, x in enumerate(data, 1):
            mask = [(0, 0, 0)] if i == 2 else [(1, 0, 0)] if i == 7 else []
            values = {
                slot: v[:, None, None]
                for slot, v in zip(((0, 0), (1, 1), (0, 1)), x.T, strict=True)
            }
            summary.accept(projected(p, i, values, mask))
        curves, d = summary.estimates()
        self.assertEqual(d["support"][:3], [[4, 2, 3], [3, 3, 3], [3, 2, 3]])
        indices = np.array([1, 3, 4, 5, 6, 8, 9, 10])

        def difference(x):
            return ratio(x[:, 0]) - ratio(x[:, 1])

        sample = data[indices - 1]
        point, center, se = jack(sample, indices, difference, 3)
        _, wrong, _ = jack(sample, np.arange(1, 9), difference, 3)
        self.assertGreater(abs(center - wrong), 1.0e-4)
        self.assertAlmostEqual(
            curves["difference_plugin_0"]["estimate"][0], point, places=12
        )
        self.assertAlmostEqual(curves["difference_0"]["estimate"][0], center, places=12)
        self.assertAlmostEqual(curves["difference_0"]["se"][0], se, places=12)
        self.assertEqual(curves["difference_0"]["retained"], [8])

    def test_zero_or_single_influential_group_is_not_a_zero_error(self):
        p = ordered_plan("enhancement")
        for exceptional in (False, True):
            summary = channel_grid.ChannelSummary(
                p, channel_grid.request(p, 7, dict(kind="enhancement"))
            )
            for i in range(1, 8):
                values = {
                    (0, 0): 0.01 * i,
                    (1, 1): 0.02 * i,
                    (0, 1): 0.1 if exceptional and i == 1 else 0.0,
                }
                summary.accept(projected(p, i, values))
            v, _ = summary.estimates()
            reason = "zero_deleted_denominator" if exceptional else "zero_denominator"
            self.assertEqual(v["F_0"]["status"], [reason] * 2)
            self.assertEqual(v["plugin_0"]["se_status"], [reason] * 2)
            self.assertEqual(v["F_0"]["se"], [None, None])
            if not exceptional:
                self.assertEqual(v["largest_fraction_0"]["status"], [reason] * 2)

    def test_endpoint_exclusion_and_empty_groups(self):
        p = ordered_plan()
        s = channel_grid.request(
            p, 3, dict(kind="correlations", groups=5, contrast=[0, 1])
        )
        summary = channel_grid.ChannelSummary(p, s)
        for i in range(1, 4):
            summary.accept(projected(p, i, {}, [(0, 1, 0), (1, 2, 1)]))
        v, _ = summary.estimates()
        self.assertEqual(v["m0_normal_0_real"]["retained"], [3, 0, 3])
        self.assertEqual(v["difference_0_real"]["estimate"], [0.0, None, None])
        self.assertEqual(v["difference_0_real"]["se"], [0.0, None, None])

    def test_equivalent_full_placement_switch_is_saved_and_never_rebound(self):
        opening = paired()
        with patch.object(PreparedTransmission, "predict", fail_grouped):
            p = plan(opening.ensemble, opening)
        check_center(p, forced=True)
        with patch.object(probes, "bind", side_effect=AssertionError):
            result = self.measure(p)
            loaded = api.load(result.id, store=self.store)
            self.assertEqual(loaded.metadata["plan"]["probe_record"], p.probe_record)
