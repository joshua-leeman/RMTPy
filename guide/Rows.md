# Temporary rows for a second question

[README](../README.md) · [Compact storage](API.md) · [Signatures](Signatures.md)

Suppose a normalization check on three times suggests checking intermediate times on **the same spectra**. With only the three mean powers saved, those new phases are gone. For this small demonstration, retain energy rows just long enough to evaluate two grids without drawing again. Use a private scratch location chosen explicitly, with enough space and inodes for the rows, ancestors, attachments and staging. If the grids are known in advance, one compact request suffices.

Use the [three paths](../README.md#measure) from the README directory. `row-work` and `one-pair.json` must be new. This example is independent of every other command.

~~~bash
set -euo pipefail
umask 077
mkdir "$LAB/row-work"
bash guide/python.bash guide/examples/temporary_rows.py "$LAB/row-work" "$LAB/one-pair.json"
~~~

[The program](examples/temporary_rows.py) uses four Majorana modes, a GSE-frame Poisson doublet, seed 123 and stream 0. A single random energy fixes the phase of both terms. Ordinary power is one on both grids, with eight retained and descriptive error zero. The first three observations and five additional observations are pooled **before** either estimate. The output is a small human-readable JSON summary, outside scratch. It cannot serve as a loadable RMTPy parent. Each attached summary is reopened and checked. Only after checking the saved JSON does the example remove the exclusive child it created. Failures leave the child for inspection. Preserve existing stores and sole recovery copies.

## Row operations in order

1. `api.capacity(plan, workers=…, count=…)` estimates component bytes. `api.sample(plan, indices=…, workers=…, store=…)` takes distinct positive draw numbers. The store argument participates in capacity checks. The returned `StagedSample` carries allocations, receipts, sources and parents. Each `Allocation` names plan, indices, workers and attempt. Each `Receipt` records worker, indices, observations, attempt, plan ID, environment, elapsed nanoseconds and checksum.
2. `sample.indexed_rows()` sorts by (master seed, stream, index). An `Observation` records identity, fingerprints, reason, status, scale, residual and measured arrays. Check `valid`, then setting evidence. A complete allocation can contain failures. Access `rows`, `membership` or the available stacked fields. After the draw axis, energies have D entries, populations are basis label by time, intensities are opening by selected state by selected channel, poles are opening by algebraic pole, and packed delays are opening by energy by packed component. Amplitudes are opening by probe by selected slot, with an extra two-endpoint axis before slot for sweeps.
3. `api.save(sample, store=…)` writes numerical objects under `objects/<id>/`, verifies ancestry and reopens a `Run` with `id` and `store`. This is a persistent write. For new work keep this entire hierarchy temporary. Read existing evidence with its original edition.
4. `api.continue_sequence(run, sequence=…, count=…)` needs the same environment and a complete prefix 1 through N of the named sequence. It stages only the additional suffix beginning at N+1. `api.pool([run, suffix])` checks compatibility, ancestry, disjointness and a single environment per bound sequence. Save the resulting staged union before analysis. Neither operation resumes an interrupted compact calculation.
5. `api.estimate(run, statistic=…, uncertainty=…)` returns an unsaved family result. `api.predict(run, model=…, reference=…)` is independent. `api.attach(run, result)` returns a string ID. `api.load(id, store=…)` retrieves the attachment. Attachment IDs depend on the numerical parent and calculation. Use compatible measured reference runs in the same store where supported.

## Choose the row result

All `Result` objects carry parent ID, membership, generation, retained count, details, coordinate, unit, computation environment and reference IDs. Read `attempted`, `excluded`, `failed` and `point_status(name)`. Read-only series arrays use `values` and `times` where applicable. Pass `uncertainty="delete_draw"` except for ordered sweeps, which require `"delete_group"`. Row settings differ from grid dictionaries.

| Family | Row request and return | Interpretation |
|---|---|---|
| Spectra | `power` with times and explicit window (including `None`) gives `Estimate`. Optional `eligible` selects sorted row positions and `single` one retained position. A compatible uniform or bulk model with times gives `Prediction`. | Read `ordinary`, `connected` and estimate attributes `ordinary_se`, `connected_se`. Aggregate `status(quantity)` can be mixed. Prediction errors can be inapplicable. |
| States | `kind="populations"` alone gives `StateResult`. Model `analytical`, `measured` or `fixed`. | `values["survival"]` is an array. Measured defaults to this run's spectral solve. A supplied calibration needs its `reference_id` in the model. Shared identities must agree. Fixed freezes calibration in deletions. |
| Widths | `widths` with one state, channel, strength position and edges gives `WidthResult`. The model uses `finite_frame` or `porter_thomas` with the histogram settings and no external reference. | Inspect `edges`, `values` and reason fields for scale or contrast failure. |
| Resonances | `open_powers` with explicit window, `resonance_histogram`, `complex_histogram`, `visible_delay` or `delay_correlation` gives `ResonanceResult`. | Specify opening for single-setting reductions. Width normalization can use the saved Weisskopf attachment ID. Models include `weisskopf`, `pole_width_benchmarks` with widths, and `delay_references` with separations. |
| Transmission | `transmission` with optional measured pairs, columns or contrast gives `TransmissionResult`. | `values["T"][0]` selects the corrected series. Optical or self-consistent prediction needs an opening and optionally energies. `zero_gap` defaults false. |
| Correlations and enhancement | Measured pairs or directions by default, groups 3, `conditional=False`, correlations `reverse=False`, optional opening contrast give `SweepResult`. Supply a compatible reference Run for independent contrasts. | Model takes a separate law and `branch` (GOE, GUE, or bulk with Dyson index for lossless enhancement). |
| Delays | Proper delays, incident-state delays, transmission-adjusted time delays (`adjusted`) or channel differences give `DelayResult`. | `equation16` needs `x`. The separate `visible_limit` route takes strength position, slot and shrinking steps on an eligible fixed one-channel parent. [Limits](Channels.md#numerical-limits) stay separate. |

For spectra, `api.histogram(run, …)` returns a `Histogram` and `api.coefficient_statistics(run, …)` returns `Coefficients`. Use their own `plot(axes)` and `export(path)` (NumPy archive). For poles both operations return a `ResonanceResult`. Supply an opening, observable and edges for the histogram, or opening, positive degree and `edges` for coefficients. For the spectral histogram inspect `edges`, `counts`, `density`, `se`, `underflow`, `overflow` and `details`. For a specified degree and physical grid the coefficient record has `values`, `mean`, `spread`, `se`, `grid`, `reference`, `mean_profile` and `details`. Its individual coefficients also belong in temporary storage.

`api.compare_transmission` takes a store, resonance and transmission run IDs, both zero-based opening positions, and transmission estimate and prediction attachment IDs. Generation, physical contacts, labels, opening and energy coverage must match. It returns the ID of a transmission overlay attached to the resonance run. Measurement and prediction uncertainties stay separate.

Row `api.plot` dispatches by family. Pass explicit axes, predictions and a compatible quantity. Options for sweep displays do not transfer to compact curves. Row CSV `values_and_errors` returns `None`. Power and the indexed delay, pole, transmission and sweep exports also accept `all_series`. Only sweep `display` takes extra display settings. Its defaults are `opening=0`, `index=0`, `component="real"`, `scale=None`, `horizontal="multiplier"` and `weak_only=False`. **Use new destinations every time. The width writer can overwrite an existing file.**
