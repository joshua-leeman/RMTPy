# Planning a calculation and interpreting uncertainty

[README](../README.md) · [Saved results](API.md) · [Signatures](Signatures.md)

A fixed count is enough to start. When making a claim, specify the population, estimator, domain, units, meaningful effect, reference and acceptable theory discrepancy first. Direction, magnitude and theory residual are three distinct questions. The researcher interprets them. Neither a timing measurement nor a descriptive SE establishes scientific agreement.

## Timing evidence

`api.plan_ensemble(plan, store=…, scratch=…, count=…, statistic=…)` evaluates a compact request without sampling. Supply an existing store and separate scratch. Use a fixed `count`, a `precision` request, a `budget`, or a compatible combination. Selectors follow `ensemble`. Here `measurements` means **matched timing records**, distinct from the physical fields passed to `api.plan`.

| Stage | Inputs or records | How to use them |
|---|---|---|
| Limits | `budget` keys `cores`, `max_memory`, `max_bytes`, `max_inodes`, `max_attempts` (nonnegative integers), `seconds` and `core_seconds` (nonnegative) | Memory and storage use bytes. The stricter applicable bound wins. Unknown space is no promise of capacity. Include concurrent workers, numerical libraries, reducer and publication. Initial memory reserve 0.5. Reduce to 0.3 only with representative evidence. |
| Planning | `workers` and `threads` optional. `objective="efficient"`, `efficiency=0.7`, `regime="fresh"`, `measurements=()` by default. Other objectives `time` and `cost`, regimes `cold` and `warm`. | Compare like regimes. Start with one numerical thread per worker. Automatic parallel choice requires matched serial timing. Explicit layout choices still face hard limits. |
| `EnsembleSchedule` | `request`, `limits`, `forecast`, `candidates`, `selected`, `comparison_seconds`, `checksum` | Read each candidate's reasons. `selected=None` means `count=0` and execution refuses. Otherwise inspect `count`, `shortfall` and `precision_shortfall`. Preserve required cohorts and deletion support. |
| `api.execute_ensemble(schedule, resume=False, max_attempts=None)` | Revalidates the schedule and current bounds. A local supervisor returns a saved `EnsembleResult`. | The attempt limit may be tightened. Inspect `execution` before reload. If final verification times out with `result_id`, check publication before repeating any work. |

A fresh supervised completion supplies `execution["measurement"]`. Keep it before the process exits. Reuse as an element of `measurements` only when all these fields match the design.

* `workload` binds the calculation, policy and environment apart from count and thread variables. `regime` must match. Preserve `count`, `workers` and `threads` as positive integers.
* `outcome` binds values and support. It must agree at a given count across layouts. `seconds` and `peak_memory` must be positive and `retries` zero. A resume lacks a fresh comparison record.
* Compare median times, ranges, repetitions and largest observed peak. For $p$ workers times threads, efficiency is $T_1/(pT_p)$ using a one-worker, one-thread baseline at the same count. The planner ranks feasible count first, then elapsed seconds or core-seconds for cost, then cores and threads. The efficiency objective screens automatic parallel choices against its floor.

Keep the live `requested`, `achieved`, `count_shortfall`, `precision_count_shortfall`, `forecast`, `seconds`, `core_seconds`, `peak_memory`, `peak_worker` and `memory_upper` fields with thread and worker settings. Sampled peaks can miss transients. Account separately for measuring the candidate layouts. A forecast is conditional on the measured workload.

## Precision requests

`api.assess(parent, precision=options)` returns a mapping with request, signature, points, basis and support information. It leaves the compact parent intact. To save a precision report with the result, request it during the calculation.

| Option | Meaning |
|---|---|
| `quantity`, `units`, `positions` | Scalar default `estimate`. For a grid name an actual curve. Match its units exactly. Select distinct zero-based positions in order, default all. |
| `difference` | Positive scientifically meaningful effect. Default target **half-width** is one quarter of it. |
| `half_width` or `relative` | Override that target with an absolute positive half-width or with `relative` times the larger of the absolute prespecified `scale` and positive `near_zero` floor. The two overrides are mutually exclusive. |
| `reference`, `discrepancy` | A discrepancy requires a benchmark. Specify `source`, matching `units`, `value`, nonnegative `radius` and optional failure `risk` (default 0) for the reference. Align vectors with selected positions. |
| `population`, `stopping`, `scope` | Defaults `"indexed Hamiltonians"`, `"fixed"` and `"pointwise"`. Simultaneous requires the whole selected grid. A failed coordinate can withhold the joint result. |
| `method` | `normal` (default), `student` or `hoeffding`. An unsupported request returns reasons. |

Inspect each point's estimate, SE, support, reason, bounds, constructed and reported half-width, full width, target, required count where available, shortfall and `precision` (`unsupported`, `unspecified`, `met` or `shortfall`). Normal and Student constructions need applicable independent evidence. `no_applicable_calibration` can coexist with a valid descriptive SE. A high observed coverage fraction alone is insufficient.

The bounded route needs complete independent identically distributed indexed observations, `assume_complete=True`, explicit `numerical_error` and full retention without failures. State calculations require a positive numerical allowance and check physical consistency, including trace shifts for contrasts. A unit-range observable has span 1, a paired change span 2. Eligible selections include survival, its paired change and the initial population on the full state sample, and raw unwindowed ordinary power, deficit or ordinary changes without strata or a second specification. A nonlinear ratio, fitted quantity or arbitrary loss cannot inherit that range.

## Calibration evidence

`api.calibrate(prototype, precision=…, trials=…, target=…, design=…)` prepares evidence for one fixed-count procedure. Start with a verified compact prototype under a random law and a precision request without evidence. The signature binds the estimator, sample count, environment, physical preparation, selection and interval procedure.

1. Record `source`, `assumptions`, `domain`, `limitations`, `seed`, `first_stream` and `count` in `design`. Here count is the number of **independent experiments**. Optional `tuning` has its own seed, first stream and count. Keep tuning, validation and application disjoint.
2. For attempt $i=1,\ldots,N$ supply a dictionary with `attempt`, `retry` (starts at zero) and `result`, a verified matching parent from stream `first_stream+i-1`. For an absence give `reason` instead. A completed holdout cannot be retried. `target` uses the reference band fields above.
3. The returned mapping carries `signature`, `design`, `criteria`, `target`, `results`, `retries`, `trial_digest` and `digest`. Supply it under `precision["evidence"]` on a matching independent application. Check for `calibration_mismatch` and `dependent_evidence`. Record checks cannot establish that experiments were independently designed.

## Supported interval claims

`api.validate_intervals(trials, count=…, target=…, units=…)` scores supplied intervals. It returns criteria, target, results, retry accounting, trial digest and assumptions. This scoring report alone cannot replace the matched evidence from `calibrate`. For each independent attempt record ordered `lower` and `upper` bounds or a reason for absence, with the same attempt and retry convention. Cover every index. Retry numbers must be consecutive and only uniformly unfinished attempts may be retried.

The default nominal pointwise level is 0.95. A permitted shortfall of 0.01 gives a floor of 0.94. For each prespecified empirical case the one-sided 95% lower bound must reach the floor after accounting for reference risk. Nominal level and confidence in the validation bound answer different questions. A hit contains the whole reference band, a miss is disjoint, and partial overlap is inconclusive. Unavailable intervals count against success by default. Inspect `counts`, `attempted`, `available`, `availability`, `denominator`, `observed`, `lower`, `floor` and `status`.

A conditional claim requires `conditional` with a prespecified `population` and `minimum_availability`. The procedure divides the remaining tail probability between coverage and availability checks and reports both. `scope="simultaneous"` requires joint coverage of the chosen positions in each trial. Pointwise evidence cannot establish simultaneous coverage, and a finite grid says nothing by itself about interpolation, fitted parameters or adaptive stopping.

For example, in a local two-dimensional paired-survival check with seven Hamiltonians per trial, Student intervals contained the target in 245 of 256 trials. The one-sided lower bound was only 0.92988. The bounded method reached 256 of 256 with lower bound 0.98837, but its half-width was about 1.027 under the stated complete-sample and numerical assumptions. Precision and support can diverge sharply. These examples give no general guarantee for ordered enhancement, rare narrow delays or another design.

`api.test_performance` takes separate null and effect trial records and counts, units, numerical null and a resolved signed effect relative to it. An interval must strictly exclude the null to declare a sign. Inspect the two sets of counts and separate one-sided bounds at default confidence 0.95. Default targets are at most 5% false positives, at least 90% power in the correct direction and at most 1% confidently wrong direction. Inconclusive and unavailable attempts remain in the denominators. These checks require a prespecified decision rule and effect.

## Assessing agreement

Choose the observable, units, domain, reference and decision rule before examining the data. The smallest change worth resolving (`difference`) and the maximum tolerable error relative to theory (`discrepancy`) answer different questions. You supply both. Neither follows from the Monte Carlo standard error.

**Example of specifying a tolerance.** Suppose a separate, hypothetical study of ordinary power at a single time sets `difference=0.04` and `discrepancy=0.02`. The default target interval half-width is then $0.04/4=0.01$. These numbers illustrate a decision procedure and carry no recommendation for a research application.

For a saved grid, select `quantity="ordinary"`, `units="1"` and the prespecified `positions`. Pass `difference`, `discrepancy` and the matching `reference` in the `precision` dictionary to `api.assess`. Inspect the returned point's `residual`, `absolute_residual`, `reference_radius`, `reason`, `lower`, `upper` and `precision`. A `precision` of `met` describes the width of the interval. To assess agreement, compare the discrepancy interval with the stated tolerance.

Suppose a supported interval for the measured mean is $[L,U]$ and the independent reference lies in $[b-r,b+r]$. Whenever both cover their targets, the difference lies in

$$
[L-b-r,\ U-b+r].
$$

For a claim at a specified confidence level, account for the joint coverage of both inputs and the scope of the comparison. With an exact reference $b=0.50$, $r=0$, and tolerance $0.02$, a prespecified rule could yield the following outcomes.

| Hypothetical supported interval | Difference interval | Conclusion under this rule |
|---|---|---|
| $[0.49,0.51]$ | $[-0.01,0.01]$ | Entirely within tolerance |
| $[0.53,0.55]$ | $[0.03,0.05]$ | Entirely outside tolerance |
| $[0.51,0.53]$ | $[0.01,0.03]$ | Inconclusive |

If a required interval is unsupported, report the available estimate, residual, SE and reason. The [eight-draw calculation](../README.md#read-the-difference) at $t=1$ gives $0.638375-0.501084\simeq 0.137291$ with descriptive SE $0.100279$. It has no prespecified scientific tolerance or demonstrated interval coverage. The numerical checks of the sample calculation and the analytical formula are separate from any scientific claim of agreement.
