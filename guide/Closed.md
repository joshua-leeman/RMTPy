# Spectra and states

[README](../README.md) · [Measurements](API.md#bind-the-input) · [Ensembles and unfolding](Physics.md) · [Next, widths and poles](Widths.md)

The measurement plan uses raw energies. A spectral statistic can map them to a new coordinate. A state propagates with the original energies. Select the family before choosing the clock. The settings below describe compact `statistic` dictionaries. The linked scripts give complete calls.

## Spectral power

[Two doublets](examples/first_spectrum.py) and [Gaussian window](examples/spectra.py) both use `"spectra"` with `fields=("energies",)` and `coordinate="raw"`. Request `kind="power"` and a nonempty vector `times`. The reduction defaults to `coordinate="raw"`, `window=None`, `tile=128` (1–128). Choose `"ensemble"` for a fixed count map or `"fit"` with positive integer `degree` for a complete-row fit. Degree belongs only to a fit. The conjugate units are 1/E for raw levels or 1/state for counts.

For draw $r$, let $x_{rj}$ denote the chosen coordinates. Form the amplitude first. For $n$ retained Hamiltonians,

$$
Z_r=\sum_{j=1}^D w_{rj}e^{-i x_{rj}u},\qquad
\widehat K=\frac{\overline{|Z|^2}}{B},\qquad
\widehat K_{\rm c}=\frac{\sum_r |Z_r-\overline Z|^2}{(n-1)B}.
$$

| Window | Amplitude and clock | Divisor for a mean numerator |
|---|---|---|
| `None` | Every weight 1, $u=t$ | $D^2$ |
| `hard` | Unit weight between `left` and `right`, `closed` boolean includes or excludes both boundaries, $u=t/g$ | $Dg\,\overline{\sum_j w_{rj}^2}$ |
| `gaussian` | $w=\exp[-(x-c)^2/(2s^2)]$, $u=t/g$ | Same pooled divisor as hard |

Here $g$ is the declared multiplicity. A Gaussian window requires `kind`, `center` $c$ and positive `width` $s$ in the chosen coordinate. Width is the standard deviation of the **amplitude weight**. Pool squared weights across draws including empty windows. Refitting the denominator after each whole-draw deletion keeps its covariance with the numerator. A zero denominator prevents a point, and a zero denominator on one deletion can withhold only the error. For intact doublets without further degeneracy the complete ordinary time average is $2/D$.

| Selection | Keys and qualifications |
|---|---|
| Plain power | `ordinary`, `ordinary_spread`, `connected` and `plugin`. The plug-in uses $n$ in place of $n-1$. Complete power also supplies `deficit`. Near unity use the stored deficit. |
| `contrasts` | Optional ordered index pairs into the time vector, first minus second. Read `delta_ordinary` and `delta_connected`. |
| `against` | Optional second power specification with its own times, window and mapping, same length. Align by position. Inspect `reference_` curves and `paired_ordinary`, `paired_connected` on common support. |
| `strata` | Optional disjoint nonempty lists of original one-based draw IDs. Look for a `stratum0_` prefix for the first stratum. |

For independent predictions choose `ordinary`, `connected` or available `deficit`, with applicable stratum and reference prefixes. `uniform` requires Poisson blocks. `paired_uniform` also requires multiplicity two. `bulk` requires Wigner–Dyson symmetry. On raw energies the Gaussian law must match that symmetry. The windowed bulk branch is for centered ensemble-coordinate Gaussian **connected** power. A raw Gaussian request like the example is refused. No fitted coordinate has this prediction. A bulk approximation needs a suitable density and regime. Inspect diagnostics at early times and the symplectic logarithmic singularity.

## Histograms and coefficients

* `kind="histogram"` requires increasing `edges`. `quantity` defaults to `levels`. `distinct_gaps` uses adjacent block centers. `state_spacings` divides each such gap by $g$ and repeats it $g$ times. Check unresolved multiplets. `coefficient` requires the nonnegative integer `coefficient` on raw data. Coordinate and fit degree follow the power rules. Read `density` with diagnostics. Bins include the left endpoint and exclude the right. Eligible tails enter the divisor unless `conditional=True` restricts it to captured samples.
* `kind="coefficients"` takes a nonnegative `degree` and a physical `grid`. Read `coefficients` and `spread` by degree, `profile` and `reference` in 1/E by energy. A signed fitted profile need not be everywhere positive. Check admissibility before using its integrated count map.

## State evolution

[Paired state example](examples/states.py) · [Interpret the two time positions](../README.md#a-change-on-the-same-hamiltonian)

For `"states"` choose `fields=("energies","populations")`, `coordinate="raw"`, one zero-based basis label `initial` and finite physical `times` in 1/E. `tile=128` limits time workspace. `evolution="native"` uses solver precision for multiplication. `"mixed"` changes multiplication precision. With $H=V\operatorname{diag}(E_k)V^\dagger$ and seed $i$, the mean population is

$$
p_j(t)=\left\langle\left|\sum_k V_{jk}V_{ik}^* e^{-i E_k t}\right|^2\right\rangle.
$$

All $D$ terms use $t$ even for a paired spectrum. Request `kind="populations"`. Optional `contrasts` names pairs of distinct time positions, first minus second. Read `delta_survival` directly. Rounding two large displayed probabilities before subtraction can hide small transfers.

| Setting | Output and support |
|---|---|
| No law (default) | `survival` equals `populations_i` at the prepared label. Read `populations_j`, `populations_spread_j`, `survival_spread` and `redistribution_j`. Substitute decimal labels for i or j. |
| `law="analytical"` | `prediction_j`, `predicted_survival`, `power`, `deficit` from a model. A later independent analytical overlay can target `survival`, `delta_survival` or `populations_j`. |
| `law="measured"` | Estimate spectral power and propagate its variation jointly. Also inspect `power_spread`. |
| `law="fixed"` | Use empirical power but hold it fixed in omissions. This is conditional uncertainty. |
| Measured or fixed only | Optional `states` and `reference` are distinct IDs within each list of one-based **draws**. Omitted lists use all. Overlap is allowed and the union must cover the count. Inspect state, reference and shared support separately. `compare="analytical"` adds HS and KL differences and comparison ratios. |

For an invariant frame independent of energies, let $F$ be ordinary complete raw power. A real GOE seed has predicted survival $(2+DF)/(D+2)$. Unitary and symplectic frames give $(1+DF)/(D+1)$. Share remaining mass among allowed labels. A single pair evolves by a common phase. In a symplectic frame the forbidden partner is half a basis away modulo D. Paired SYK uses a sector-specific bit flip. The SYK `benchmark` defaults to `scalar`, with `partner` available for multiplicity two. These benchmarks require a supported frame.

Read `max_norm_error`, `phase_per_relative_epsilon`, `residual_times_time` and, for pairs, `leakage` and `max_split_phase`. For $D>2$ the paired result also exposes `allowed_redistribution_j`. A zero residual slot for the forbidden partner does not erase observed leakage from escaped mass. A symmetry prediction of zero alone cannot establish the numerical origin of positive leakage.

### What the population losses measure

`purity` and `entropy` concern the diagonal mean. Compare `mean_row_purity`, `distinct_purity` and `mean_row_entropy` for other averaging orders. For a diagonal reference $q$, mean pure-state losses are

$$
L_{\rm HS}=1+\sum_j q_j^2-2\sum_j p_jq_j,\qquad
L_{\rm KL}=-\sum_j p_j\ln q_j .
$$

The empirical diagonal choice $q=p$ gives `hs_baseline` and `kl_baseline`, namely $1-\sum_j p_j^2$ and $-\sum_j p_j\ln p_j$. The excesses are squared Euclidean distance and relative entropy. Inspect `hs`, `kl` and suffixes `_excess`, `_ratio`, `_normalized` and `_scaled_excess`. A vanishing baseline can preclude ratios. With a reference, inspect `contrast` and `distance`. Half the population one-norm is a trace distance only when diagonality is justified. Common zeros contribute zero. Positive mass outside predicted support makes relative entropy divergent. Check `raw_kl` for pairs, unavailable statuses and unresolved leakage before interpreting a discrepancy.
