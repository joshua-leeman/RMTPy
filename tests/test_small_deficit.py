import math
from decimal import Decimal, localcontext
from itertools import combinations

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.linalg import expm

from rmtpy import api
from rmtpy.power import complete_power
from rmtpy.theory import spectra, states
from tests.cdo_support import SavedStates, state_plan


def pair_deficit(levels, time):
    return (
        4
        * math.fsum(math.sin((a - b) * time / 2) ** 2 for a, b in combinations(levels, 2))
        / len(levels) ** 2
    )


def relative(actual, expected):
    assert_allclose(actual, expected, atol=0, rtol=2e-11)


def dense_tails(plan, run, time):
    tails = []
    for row in run.rows:
        draw = api.draw(plan.sequence, index=row.index, frame=True)
        assert_array_equal(draw.levels, row.energies)
        _, frame = np.linalg.eigh(draw.matrix)
        hamiltonian = (frame * draw.levels) @ frame.conj().T
        tails.append(abs(expm(-1j * time * hamiltonian)[1:, 0]) ** 2)
    return np.array(tails)


def direct_losses(tails, other):
    with localcontext() as context:
        context.prec = 70
        rows = []
        for tail in tails:
            nonseed = [Decimal.from_float(float(value)) for value in tail]
            rows.append([1 - sum(nonseed), *nonseed])
        p = [sum(column) / len(rows) for column in zip(*rows, strict=True)]
        other = Decimal.from_float(float(other))
        q = [1 - 3 * other, other, other, other]
        hs = sum(
            1 + sum(y**2 - 2 * x * y for x, y in zip(row, q, strict=True)) for row in rows
        ) / len(rows)
        kl = -sum(
            sum(x * y.ln() for x, y in zip(row, q, strict=True)) for row in rows
        ) / len(rows)
        hs_base = 1 - sum(x**2 for x in p)
        kl_base = -sum(x * x.ln() for x in p)
        return dict(
            hs=float(hs),
            hs_baseline=float(hs_base),
            hs_excess=float(hs - hs_base),
            kl=float(kl),
            kl_baseline=float(kl_base),
            kl_excess=float(kl - kl_base),
        )


class SmallDeficitTests(SavedStates):
    times = [0, -5e-9, 5e-9, 1e-8, -3e-7, 0.5, 1.2]

    def test_coherent_and_destructive_interference(self):
        for levels in ([1.5] * 5, [1, 1, 1 + 1e-8, 1 + 1e-8], [-3, -1, 2, 4]):
            trace, power, deficit = complete_power(
                levels, times=self.times, multiplicity=1
            )
            relative(deficit, [pair_deficit(levels, t) for t in self.times])
            assert_allclose(power, abs(trace / len(levels)) ** 2, atol=1e-15)
        levels = [0, math.pi - 1e-9]
        _, power, deficit = complete_power(levels, times=[1], multiplicity=1)
        relative(power, math.cos(levels[1] / 2) ** 2)
        assert_array_equal(deficit, 1)

    def test_scalar_partner_and_analytical_domain(self):
        for frame, g, expected in (
            ("GOE", 1, 1 / 18),
            ("GUE", 1, 1 / 15),
            ("GSE", 2, 1 / 15),
        ):
            power, deficit = spectra.poisson_calibration(
                [-5e-9, 5e-9], dimension=4, multiplicity=g, radius=2
            )
            options = dict(
                dimension=4, initial_index=1, frame=frame, partner=3 if g == 2 else None
            )
            q = states.populations(power, deficit=deficit, **options)
            assert_array_equal(power, 1)
            relative(q[0], expected * 1e-16)
            if g == 2:
                assert_array_equal(q[3], 0)
                scalar = states.populations(
                    power, deficit=deficit, scalar=True, **options
                )
                relative(scalar[3], 2 * expected * 1e-16 / 3)
        power, deficit = spectra.bulk_calibration(
            [0, 1e-18], dimension=4, symmetry="GUE", coordinate="raw", radius=2
        )
        q = states.populations(
            power,
            deficit=deficit,
            dimension=4,
            initial_index=1,
            frame="GUE",
            partner=None,
        )
        assert_array_equal(q[:, 0], [0, 1, 0, 0])
        self.assertLess(deficit[1], 0)
        self.assertTrue(np.isnan(q[:, 1]).all())

    def test_saved_ordinary_power_and_its_error(self):
        plan = state_plan("Poisson", frame="GUE", times=self.times)
        run = self.save(plan, range(1, 9))
        estimate = api.estimate(
            run,
            statistic=dict(kind="power", times=self.times, window=None),
            uncertainty="delete_draw",
        )
        power = api.load(api.attach(run, estimate), store=self.store)
        prediction = self.predict(run).values
        deficits = np.array(
            [[pair_deficit(x, t) for t in self.times] for x in run.energies]
        )
        deleted = [np.delete(deficits, i, axis=0).mean(axis=0) for i in range(8)]
        se = np.sqrt(7) * np.std(deleted, axis=0)
        relative(power.extra["deficit"], deficits.mean(axis=0))
        relative(power.ordinary_se, se)
        relative(power.extra["ordinary_spread"], se * np.sqrt(8))
        relative(prediction["power_se"], se)
        relative(prediction["prediction"][1], 4 * deficits.mean(axis=0) / 15)
        relative(prediction["prediction_se"][1], 4 * se / 15)
        relative(prediction["prediction_se"][0], 4 * se / 5)
        relative(prediction["predicted_survival_se"], 4 * se / 5)
        relative(power.ordinary_se[2], 6.2558297389533e-18)
        relative(prediction["prediction"][1, 2], 7.017859572628631e-18)

    def test_losses_against_pure_state_average(self):
        plan = state_plan("Poisson", frame="GUE", times=self.times)
        run = self.save(plan, range(1, 9))
        for index in (1, 2, 6):
            time = self.times[index]
            tails = dense_tails(plan, run, time)
            measured = 4 * np.mean([pair_deficit(x, time) for x in run.energies]) / 15
            analytical = (
                1e-16 / 15
                if index != 6
                else (1 - (math.sin(2 * time) / (2 * time)) ** 2) / 5
            )
            for law, other in (
                ("fixed", measured),
                ("measured", measured),
                ("analytical", analytical),
            ):
                with self.subTest(time=time, law=law):
                    values = self.predict(run, law).values
                    relative(values["prediction"][1, index], other)
                    for name, expected in direct_losses(tails, other).items():
                        relative(values[name][index], expected)
                    if law != "measured":
                        self.assertEqual(values["prediction_se"][1, index], 0)

    def test_joint_contrast_with_external_calibrations(self):
        time = 5e-9
        plan = state_plan("Poisson", frame="GUE", times=[time])
        run = self.save(plan, range(1, 9))
        observed = dict(
            zip(run.membership, -dense_tails(plan, run, time).sum(axis=1), strict=True)
        )
        for first, relationship in ((1, "paired"), (5, "partial"), (9, "independent")):
            reference = run if first == 1 else self.save(plan, range(first, first + 8))
            predicted = {
                key: -4 * pair_deficit(row.energies, time) / 5
                for key, row in reference.indexed_rows()
            }
            joint = self.predict(run, reference=reference)
            self.assertEqual(joint.details["overlap"], relationship)
            residuals = {
                key: (observed.get(key, 0) - predicted.get(key, 0)) / 8
                for key in observed.keys() | predicted.keys()
            }
            variance = 0
            a, b = set(observed), set(predicted)
            for group in (a & b, a - b, b - a):
                if group:
                    variance += len(group) * np.var(
                        [residuals[key] for key in group], ddof=1
                    )
            relative(joint.values["contrast"], sum(residuals.values()))
            relative(joint.values["contrast_se"], math.sqrt(variance))
            fixed = self.predict(run, "fixed", reference=reference)
            relative(
                fixed.values["contrast_se"],
                np.std(list(observed.values()), ddof=1) / math.sqrt(8),
            )

    def test_joint_loss_errors_at_rounded_unit_power(self):
        time = 5e-9
        plan = state_plan("Poisson", frame="GUE", times=[time])
        run = self.save(plan, range(1, 9))
        tails = dense_tails(plan, run, time)
        deficits = np.array([pair_deficit(x, time) for x in run.energies])
        for law in ("fixed", "measured", "analytical"):
            values = self.predict(run, law).values
            deleted = []
            for omitted in range(8):
                reference = (
                    np.delete(deficits, omitted) if law == "measured" else deficits
                )
                other = 1e-16 / 15 if law == "analytical" else 4 * reference.mean() / 15
                deleted.append(direct_losses(np.delete(tails, omitted, axis=0), other))
            for metric in deleted[0]:
                with self.subTest(law=law, metric=metric):
                    expected = np.sqrt(7) * np.std([loss[metric] for loss in deleted])
                    relative(values[metric + "_se"], expected)

    def test_phase_sensitivity_uses_the_requested_rows_and_argument(self):
        plan = state_plan("Poisson", frame="GSE", precision="float32", times=[0, 1])
        run = self.save(plan, range(1, 9))
        scales = abs(run.energies).max(axis=1)
        single = int(scales.argmin())
        ratio = min(1.5, (1 + scales.max() / scales.min()) / 2)
        time = ratio / (scales.max() * math.sqrt(np.finfo(np.float32).eps))
        times = [0, -time, time, 1]

        def power(window, eligible=None):
            return api.estimate(
                run,
                statistic=dict(
                    kind="power",
                    times=times,
                    single=single,
                    window=window,
                    eligible=eligible,
                ),
                uncertainty="delete_draw",
            )

        full = power(None)
        assert_array_equal(full.extra["phase_unresolved"], [0, 1, 1, 0])
        for name in (
            "ordinary",
            "ordinary_se",
            "connected",
            "connected_se",
            "deficit",
            "plugin",
        ):
            assert_array_equal(np.isnan(full.payload[name]), [False, True, True, False])
        self.assertTrue(np.isfinite(full.extra["single"]).all())
        self.assertTrue(np.isfinite(power(None, [single]).ordinary).all())
        windowed = power(dict(kind="hard", left=-3, right=3, closed=True))
        self.assertTrue(np.isfinite(windowed.ordinary).all())
        relative(
            windowed.extra["phase_per_relative_epsilon"],
            full.extra["phase_per_relative_epsilon"] / 2,
        )
