# Working with results

[README](../README.md) · [All call signatures](Signatures.md) · [Requests by family](Walkthrough.md) · [Timing and calibration](Evidence.md) · [Temporary rows](Rows.md)

Use `from rmtpy import api`. Start with a physical measurement plan. On the compact path, give the statistic to the sampler. The result is already saved. Later operations take the verified parent and never need the individual Hamiltonians for a compatible independent prediction.

## Bind the input

| Operation | Inputs and return | What to check |
|---|---|---|
| `api.EXPERIMENTS` | Tuple of the eight accepted names. [Closed](Closed.md), [width and pole](Widths.md), [channel](Channels.md) pages give exact selectors. | A family name alone does not specify a statistic. |
| `api.Sequence(master_seed, stream=0)` | Frozen random sequence. Both integers unsigned, 128 bits. Public ensemble constructors also expose `model.sequence`. | The generation law is initially optional. Use the bound `plan.sequence` to draw. A conflicting prebound law fails. |
| `api.plan(model, experiment, sequence=…, measurements=…)` | Returns `Plan` or its family subtype. Specify `fields` in the prescribed order, `coordinate="raw"` and the family's inputs. Optional `max_memory` is in bytes. | Inspect `experiment`, `fields`, `dimension`, `generation` (law, frame, radius, precision, basis, multiplicity), `measurement_id` and `id`. A plan ID and a saved result ID serve different purposes. |
| `api.draw(plan.sequence, index=i)` | One `Draw` with sequence, positive 64-bit index, component key, fingerprint and matrix or levels. Poisson defaults to sorted levels. `frame=True` adds an independent matrix to diagonalize, with frame key and fingerprint. | Only Poisson accepts `frame=True`. A matrix `out` buffer must own writable Fortran-contiguous D by D storage of the native working dtype. A levels-only draw refuses it. A supplied fixed Hamiltonian allows only index 1, sequence seed and stream zero, no frame or buffer. |
| `api.capacity(plan, workers=…, count=…)` | Dict of estimated component bytes for row sampling. | Includes workers, receipts and staging. Use [compact planning](Evidence.md#timing-evidence) for a schedule. |

Use one indexed Hamiltonian across settings to preserve pairing. Repeating an index in a bound sequence reproduces an input, not a new independent observation. Preserve the numerical environment, actual law, model parameters, stream, index coverage, code edition and precision alongside the results. Keep original stores in their original environment.

A measurement `tile` defaults to 128 where admitted (states, amplitudes, delays). State time positions, basis labels, channels, energy positions, opening positions, pair positions and directions start at **zero**. Draw IDs start at **one**. A multiplier scales the contact amplitude, so an opening at position 1 need not have multiplier 1.

## Save the right quantity

`api.ensemble(plan, count=n, statistic=request, store=…, scratch=…)` accepts a positive number of independent draws, starting at 1. Choose existing dedicated writable directories, distinct, non-nested and free of symlinks. The compact grid requires explicit scratch. Choose it for every example. Never put scientific scratch in a default temporary directory. Keep separate runs isolated. Prefer accumulating summaries. Use temporary observations only for reductions and recovery that need them.

The grid request is one dictionary. Do not also pass top-level `time`, `observable`, `direction`, `groups`, `contrast` or `channel`. For a smaller scalar result, omit `statistic` entirely. These are the scalar alternatives.

| Plan | Scalar selection |
|---|---|
| Spectra | `observable="ordinary"` and finite `time`, complete raw spectrum |
| States | `observable="survival"` with one planned time, or `"delta_survival"` with two and `contrast=(1,0)` by default. The reverse is allowed. |
| Transmission | One energy. One opening with `channel=0` by default, or `observable="sum_T"` alone. For two openings use multipliers (0.5, 1) and a channel contrast, default (1,0). |
| Enhancement | Lossless (0.5, 1), measured `direction` default (0,1), `groups` default 3 and at least 3. Reports the change at 1 relative to 0.5. |
| Delays | One energy and one opening, indexed trace divided by channel count. Omit observable. |

`EnsembleResult` has `id`, `store`, `metadata`, `values` and the **live** `execution` and `publication_events`. Keep the last two separately if needed before leaving the process. Reload supplies empty defaults for them and equality ignores them. Preserve the whole durable directory including the ID-named JSON objects. The store contains selected summaries, uncertainty and provenance. No arbitrary rebinning, new fit or recovery of omitted covariance follows from that summary. `estimate`, `pool`, `continue_sequence` and row histograms reject compact parents.

## Read a curve

For the eight worked requests, see [every saved curve key](Keys.md). For a grid (`metadata["version"] == 2`) choose a literal key from `result.values`. For example `result.values["ordinary"]` is a mapping, while a scalar parent uses direct entries such as `values["estimate"]`. Check the saved `plan`, `statistic`, `method`, `uncertainty`, `count`, `retained`, `failures`, `retries` and `diagnostics` in grid metadata. The retained total cannot replace support at one coordinate. When the statistic uses two cohorts, inspect both arms and the joint mask.

| Curve field | Reading rule |
|---|---|
| `x`, `axis`, `units` | Ordered coordinates, abscissa label and ordinate units. Some coordinates denote positions such as pair number. |
| `estimate`, `status` | Point and its reason. A finite flagged estimate may still need attention. |
| `se`, `se_status` | Descriptive error and a separate reason. A numeric zero can be valid. Missing values are `None`. |
| `retained` | Hamiltonian support per slot, sometimes broadcast. For a density also check eligible levels or weights. |

Check both statuses alongside the numbers. `ok` denotes success for that field. `no_support` indicates empty support, `unavailable` a withheld point, `not_requested` an absent error request, and `unsupported_deletion` or `insufficient_deletions` a failed or unsupported uncertainty calculation. More specific reasons take precedence. Preserve original reasons such as `zero_denominator` and `outside_unit_interval`. Record excluded indices, settings, failed solves and attempted counts. A plot may omit an error bar even when its point is present. Convert lists containing `None` with `np.asarray(values, dtype=float)` before using a finiteness mask. Keep the original slots for plotting gaps.

Spread describes individual Hamiltonians. The error of an estimator uses whole Hamiltonians or whole original groups. Correlated settings and refitted nuisance parameters must be deleted together. A complete ordinary mean needs one draw for its point and two for its SE. Connected power and corrected transmission need two and three respectively. [Missing error demonstration](Walkthrough.md#read-a-missing-error).

## Compare and retrieve

1. `api.load(id, store=directory)` verifies and returns the indicated compact parent, comparison, retained Run or attached row result. Use the original ID and store together.
2. `api.predict(parent, model=…, reference=None)` returns an unsaved compact `Comparison`. A computed grid model takes `law` and `quantity`. Inspect `parent_id`, `store`, `id`, `model` and `value`. Computed grid statuses are in `model["status"]`. An estimated external reference cannot be inserted after the fact.
3. `api.attach(parent, comparison)` returns an **ID string**. Reopen it with `api.load`, verify its parent and keep both IDs. Failure of this later operation leaves a successfully published parent usable. Check any existing target first, preserve conflicts and retry the comparison alone. [Complete example](First.md).
4. `api.plot(parent, predictions=[linked], axes=ax, quantity=key)` returns artists on the supplied axes. Use the same parent and compatible quantity. The grid default is its first stored key. Scalar results omit `quantity`. Compact plots reject extra settings. Draw gaps at missing points, and error bars only when both entries exist.
5. `api.export(result, selection="values_and_errors", destination=path)` writes a fresh compact CSV and returns `None`. Publish comparisons first. A grid parent exports all keys. A comparison exports its own curve. Read `id`, `parent`, `quantity`, `axis`, `x`, `units`, `estimate`, `descriptive_se`, `status`, `se_status`, `retained`, `count` and `source`. Check reference counts when present. Blank cells preserve absences. `selection="precision"` on a parent with a saved precision report returns a Path. An after-the-fact assessment does not add this report. [Row export caveats](Rows.md#choose-the-row-result).

For an adjusted delay result, label the displayed quantity **transmission-adjusted time delay** and identify the units and model. The selector is `observable="adjusted"`. Inspect the parent request to distinguish a mean of these delays from a mean of unadjusted proper delays. Preserve curve keys and the parent ID alongside the display label. Auxiliary transmission coefficients and benchmarks have their own meanings. See [the definition and its physical interpretation](Channels.md#transmission-adjusted-time-delay).

## Fixed and fitted references

An **independent fixed grid** requires exactly `law="fixed"`, `quantity`, `parent_id`, matching `units`, `source` and a finite `value` vector aligned with every saved x. Source labels use 1–128 word characters, spaces, dots, plus signs, slashes or hyphens. For a scalar use `law="fixed"`, source, finite scalar value, `measurement_id` and `units`, then copy the following fields exactly from metadata.

| Scalar | Additional matching fields |
|---|---|
| Ordinary | observable, coordinate, window, time, time_unit |
| Survival / paired change | observable, initial, time or times, time_unit and contrast for the change |
| Sum | observable, channels |
| Transmission | observable, channel, contrast |
| Enhancement or mean delay | direction (including its null value where applicable) |

A fixed overlay carries no sampling error from reference estimation. To propagate uncertainty in an estimated reference, declare the joint calculation up front. [Measured population references](Closed.md#state-evolution) use spectral information from the chosen draws. A fitted [width scale](Widths.md#closed-projections) changes on deletion. A [conditional transmission contrast](Channels.md#transmission) continues to subtract the reference while freezing its uncertainty. These choices answer different statistical questions.

## Recover and clean up

Direct execution defaults to one worker, half the memory reserved, one retry and automatic retention. Use `max_bytes`, `max_inodes`, `max_memory` and `max_attempts` to tighten bounds. Include simultaneous staging, checkpoints and recovery. The default checkpoint policy with scratch uses 32 draws or 30 seconds, whichever triggers first at a batch boundary. Set `checkpoint_every`, `checkpoint_seconds` or `adaptive` deliberately. These are implementation settings, not a measured optimum.

After interruption, exclude other writers. Preserve verified progress, necessary recovery files and any disputed fragments. Reuse the same plan, count, selection, environment, directories and stream with `resume=True` and enough remaining attempts. The example `run` commands intentionally require fresh space. A retry keeps its original identity. A numerical refusal stays attributed to the input. Recovery cannot reconstruct a lost sole copy.

On completion verify the durable result. `retention="automatic"` releases the completion receipt and checkpoint, `"receipt"` keeps completion evidence and `"manual"` also keeps the checkpoint. `api.cleanup_ensemble(saved, scratch=…)` checks the matching completion and returns a boolean. A missing receipt can give false. Inconsistent evidence can raise. Neither outcome authorizes deleting the directory. [The family driver](examples/workflow.py) demonstrates receipt cleanup after readback.
