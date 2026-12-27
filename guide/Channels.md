# Scattering and delays

[README](../README.md) · [Physics and basis](Physics.md) · [Widths](Widths.md) · [Reading a curve](API.md#read-a-curve)

The channel matrix $W$ has $D$ rows in the Hamiltonian basis and $C$ physical columns in $\sqrt E$. Order the columns before selecting a slot. In $S_{ab}$ the incoming channel is $b$ and the outgoing channel is $a$. All labels here start at zero. The four plans require `coordinate="raw"`, `contacts` and real amplitude `multipliers`. Each opening uses $mW$. The default `tile` is 128. Amplitude plans take `fields=("amplitudes",)`. Delay plans take `fields=("packed",)`.

## Transmission

[Transmission example](examples/transmission.py) specifies `"transmission"` and physical `energies`. All diagonal amplitudes are measured. Optionally add `pairs` of the form (a,b,c,d) and distinct incoming `columns`, both empty by default. With `kind="transmission"` select measured pairs or columns (default plan selections). For each channel use the distinct-Hamiltonian estimator

$$
\widehat T_a=1-|\bar S_{aa}|^2+
\frac{\sum_r |S_{aa,r}-\bar S_{aa}|^2}{n(n-1)}.
$$

The last term corrects the finite-sample squared mean. The plug-in drops it. Keep finite excursions and their flags (`outside_unit_interval` or `outside_sum_range`). For unit-integral density $\rho$, the local spacing is $d=1/(D\rho)$, the escape sum in spacing units is $\sum_a T_a/(2\pi)$ and the Weisskopf width in E is $d\sum_a T_a/(2\pi)$.

| Key examples | Interpretation |
|---|---|
| `density`, `spacing` | Reference density and local spacing at the requested energy |
| `m0_T_0`, `m0_T_plugin_0`, `m0_sum_T`, `m0_escape`, `m0_width` | First opening, physical channel 0 or the indicated all-channel summary |
| `m0_mean_0_real`, `m0_mean_0_imag`, `m0_mean_sd_0_real`, `m0_phase_0` | Selected amplitude slot 0, component spreads and phase in radians. A zero mean has no phase. |
| `m0_flux_0`, `m0_cov_0_real`, `m0_cov_0_imag` | Selected column or pair position 0. Insert `_plugin` after `flux` or `cov` for plug-in estimates. |

For transmission and both ordered sweeps, `contrast=[1,0]` compares opening 1 minus opening 0. Omit it for separate levels. Paired contrasts use the support intersection. Independent cohorts require both `indices` and `reference`, increasing one-based lists partitioning the requested draws. Level curves then use the primary cohort and the right contrast arm uses the reference. Inspect `metadata["diagnostics"]["support"]`. On transmission curves replace `m0_` by `delta_` for differences of T, sum, escape, width or covariance.

`conditional=False` propagates reference variation by default. With `conditional=True` the right arm still enters the point, but its omission weights vanish. In the nine-draw example at zero energy, both give `delta_T_0` ≈ 0.138191. The joint SE is 0.022805, the conditional SE 0.033142. Freezing a positively correlated reference **increases** this error. Separate cohorts or conditioning require a contrast.

## Signed gaps and ordering

[Correlation request](examples/correlations.py) · [Enhancement request](examples/enhancement.py)

You can also pass a compatible compound or bound contact record. Keep its physical labels, symmetry assumptions and basis. Reject effective amplitudes that overflow or vanish through underflow in the working precision.

For `"correlations"` or `"enhancement"` choose ordered `pairs`, `directions` or explicit amplitude `slots`. Directions specify distinct channels (a,b) and include diagonal slots. The defaults are `center=0`, `loss=0`, `gaps=(0.0,)`, `normalize=False`. Optional normalization is for a nonzero compound profile. Enhancement requires the single zero gap and defaults to energy units. Correlations default to width units.

Let $x$ denote the input gap, $E_c$ the center and $\Delta$ the **full signed** separation in energy units. The ordered probes are

$$
E_-=E_c-\Delta/2,\qquad E_+=E_c+\Delta/2.
$$

| `units` | Physical separation | Placement requirements |
|---|---|---|
| `energy` | $x$ | A lossless request needs no width. |
| `spacing` | $xd$ | Positive finite center spacing |
| `width` | $xd\sum_a T_a(E_c)/(2\pi)$ for each opening | Positive verified predicted width and both real probes strictly inside the support. Placement `law` defaults to `self_consistent`, with `optical` available where supported. |

Only width units accept a placement law. Energy and spacing have no identical shifted-radius test. Nonnegative loss adds $i\,\mathrm{loss}\,d/(4\pi)$ to both probes, requiring usable spacing even for energy units. It leaves the horizontal scale unchanged. A grouped placement failure permits a recorded full solve of the **same** equations. Preserve both attempts, covariance, contacts, regulator path, retarded branch, normalization, residual checks and bound energies. Stop before dependent draws if no width verifies. An optional failed comparison cannot invalidate independently chosen probes.

At center zero, gaps −0.25, 0 and +0.25 in E give (0.125,−0.125), (0,0) and (−0.125,0.125). **Coincidence is intentional at zero.** At center 1 the nonzero gap $2^{-55}$ rounds both probes to 1 in binary64 and is rejected. `plan.binding["energies"]` preserves opening, gap and endpoint positions. `plan.energies` lists unique shifted energies. `plan.routes` maps the ordered requests to unique opening–probe work.

For `kind="correlations"`, `pairs` defaults to the plan. Take $X=S_{ab}(E_-)$ and $Y=S_{cd}(E_+)$. The normal covariance on common support is

$$
\widehat C=\frac{1}{n-1}\sum_r(X_r-\bar X)(Y_r-\bar Y)^* .
$$

The anomalous form omits the conjugation. Plug-ins use $n$. `reverse=True` swaps energies alone (default false). At +0.25 E the example’s 01,12 order gives approximately $-0.008082-0.052628i$. Energy reversal gives $0.024520-0.039291i$. Swapping both the energies and the two channel pairs conjugates the normal result on matched support.

To translate energy conventions, keep the first amplitude at $E_1=E_-$ and the conjugated amplitude at $E_2=E_+$. Then $E_2-E_1=\Delta$ and $E_1-E_2=-\Delta$. With $\hbar=1$, a frequency defined as $E_1-E_2$ therefore has the opposite sign to the input separation in energy units. Relabeling an axis leaves the amplitudes where they were. Reversing the endpoints changes which energy each channel pair samples. On the same retained Hamiltonians,

$$
\widehat C_{cd,ab}(-\Delta)=\widehat C_{ab,cd}(\Delta)^*.
$$

This identity exchanges the channel pairs **and** the endpoints. Identifying a theoretical limit additionally requires a consistent frequency convention, a choice of diagonal branch and a specified order of limits.

* Read `m0_normal_0_real` and `m0_normal_0_imag` for the first opening and first requested pair. Replace `normal` with `anomalous`, `normal_plugin` or `anomalous_plugin` as needed. Also inspect `m0_real_imag_covariance_0`, `m0_mean_x_0_real`, `m0_mean_y_0_imag` and component spreads. Contrasts use `difference_0_real` and `difference_0_imag`.
* `m0_intensity_0`, `m0_gaussian_0` and `m0_residual_0` are measured quantities. Corrected Gaussian and residual terms require at least four draws. A normal covariance prediction does not supply the residual.
* Both sweep reductions use `groups=3` by default, at least three. Group $(i-1)\bmod G$ is assigned from the original draw index before exclusions. Use surviving sizes in group deletion. Renumbering after exclusions changes the SE.

### Enhancement by direction

For `kind="enhancement"`, `directions` defaults to the measured directions. With $V_{ab}$ the centered variance of the specified amplitude, the plug-in ratio is $\sqrt{V_{aa}V_{bb}}/V_{ab}$. Reversing the channels changes the denominator to $V_{ba}$. Inspect `F_0` (corrected), `plugin_0`, `bias_0`, `denominator_0`, `minimum_denominator_0`, `influential_group_0` and `largest_fraction_0`. The suffix identifies a **direction position**. Contrast keys are `difference_0` and `difference_plugin_0`. A corrected estimate needs three occupied groups and usable omissions. Keep `zero_denominator`, `zero_deleted_denominator` and `negative_correction` visible.

With center observations, inspect `mean_0_real`, `mean_0_imag` and `variance_0` by slot against multiplier. When all diagonals are present inspect `T_0`, `sum_T` and `mean_T`, plus `width` where spacing exists.

## Poisson frames and predictions

Let $A=\operatorname{tr}(X)I$, $J=\left(\begin{smallmatrix}0&I\\-I&0\end{smallmatrix}\right)$ and $X^\sharp=JX^{\mathsf T}J^{\mathsf T}$. The dual uses transpose without complex conjugation. For the Poisson law the closure acts as follows.

| Frame | $\mathcal C[X]/R^2$ | Uniform positions |
|---|---|---|
| GOE | $(A+X+X^{\mathsf T})/[3(D+2)]$ | One per level |
| GUE | $(A+X)/[3(D+1)]$ | One per level |
| GSE, $D>2$ | $(A+2X-X^\sharp)/[3(D+1)]$ | One per adjacent pair |
| GSE, $D=2$ | $X/3$ | One for the whole doublet |

For diagonal input the dual selects the basis partner half a dimension away. Adjacent **spectral** entries and half-shifted **basis** labels are different indices. BdGC and BdGD frames are available for Poisson generation and refused by this closure.

Use `optical` where the semicircle model applies or `self_consistent` for supported physical preparations. The model uses actual contacts, independently of the measured transmission. A small numerical residual checks convergence. Physical validity still depends on the assumed covariance, channel symmetry, finite size and slow bulk variation across the probes.

* Unbranched comparisons cover supported means, transmissions, sums and widths, also transmission escape, spacing and phase or sweep `mean_T`. Unbranched sweep predictions require zero loss.
* Append `_GOE` or `_GUE` to the law for transmission covariance, normal correlations or ordered enhancement and supported differences. The suffixes `_bulk_1`, `_bulk_2` and `_bulk_4` belong only to lossless enhancement. GOE and bulk 1 require real contacts.
* Keep numerical integration diagnostics separate from sampling errors. The [VWZ integral](https://doi.org/10.1016/0370-1573(85)90070-5) and [absorption conventions](https://arxiv.org/abs/nlin/0506040) require their own checks. Historical quadrature discrepancies remain unresolved. The [form-factor approximation](https://arxiv.org/abs/1411.6211) needs a domain argument for finite structured systems.

## Delays

[Delay request](examples/delays.py) uses `"delays"` and physical `energies`. The lossless Wigner–Smith matrix $Q=-iS^\dagger dS/dE$ has proper delays as eigenvalues. Each packed record has $C^2$ real components, diagonals first then interleaved real and imaginary upper-triangle components. Use `route="auto"` by default. Explicit `"open"` requires a supplied fixed matrix on the single-observation row path with `Sequence(0)`.

For indexed `kind="delays"`, optional `paired` gives two distinct opening positions for a signed difference. Read `m0_mean` and `m0_mean_spread` versus energy, also `paired` when requested.

| `observable` | Statistic and required inputs |
|---|---|
| `trace` | $\operatorname{tr}Q/C$ in 1/E. No histogram arguments. |
| `contrast` | `channels=[a,b]` gives $Q_{aa}-Q_{bb}$ for distinct channels. No histogram arguments. |
| `proper` (default) | Unit weight per finite eligible delay mode |
| `incident` | Normalized physical `incident` vector. Weight each mode by squared overlap. |
| `incident_mean` | One expectation per draw for that incident vector |
| `adjusted` | Transmission-adjusted time delay. Specify `transmission`. Default `model="diagonal"` divides each mode by its projected transmission. `"mean"` uses the channel mean. |

The four distribution choices require finite positive increasing `edges`. Supply `coordinate="raw"` (default), `"ensemble"` or `"fit"` with a supported positive `degree` only for the fit. Optional `spacing` is positive, scalar, per energy or indexed by draw and energy. `conditional=False` propagates reference variation for differences. Inspect `m0_reference` and `m0_difference` where defined. [Bin conventions](Widths.md#bin-probabilities-before-densities) apply to `m0_e0_mass` including tails, `m0_e0_density` and `m0_e0_log_density` at opening and energy positions 0.

For transmission-adjusted time delays use supplied probabilities by opening, energy and channel in [0,1] with missing slots flagged, or `"semicircle"` or `"self_consistent"`. For measured transmission choose `"joint"` or `"independent"` and explicitly set `estimator="distinct"` or `"plugin"`. `transmission_tile` must equal 1. Independent measurement requires disjoint increasing `indices` and `reference` partitioning the one-based draws. Inspect `m0_T_0` and both support counts. The projected divisor is $\sum_a |u_{aj}|^2 T_a$. Missing or nonpositive divisors and unequal active transmissions in unresolved mode groups can withhold results. See [the interpretation of the adjustment](#transmission-adjusted-time-delay).

For positive delay $q$, unfolding uses the reciprocal level count over an interval of width $1/q$. Adjust first when requested.

$$
\widetilde q=\frac{1}{D[F(E+1/(2q))-F(E-1/(2q))]} .
$$

Require a supported interval and a finite positive count. Locally $\widetilde q\simeq d(E)q$. For the density of proper or transmission-adjusted time delays only, `equation16` uses the [many-channel reference](https://arxiv.org/abs/cond-mat/0105164). Measured transmission needs an independent `equation16_semicircle` or `equation16_self_consistent` instead. A measured raw clock needs joint treatment. Assume many equivalent channels, strong overlap and small $C/D$. At ideal coupling compare the [large-channel distribution](https://arxiv.org/abs/chao-dyn/9705015). Finite samples may extend beyond its support. This local comparison cannot validate the entire nonlinear unfolding.

### Transmission-adjusted time delay

Let $q_j$ be a proper delay and $u_j$ its normalized channel eigenvector. The `diagonal` model uses the projected transmission, while `mean` uses the same arithmetic channel mean for every mode. When every channel has the same fixed transmission $T>0$, both choices give

$$
q_j^{\rm adj}=\frac{q_j}{T}.
$$

The adjustment preserves the units of the raw delay. For example, $q_j=2$ in inverse energy units and $T=0.25$ give $q_j^{\rm adj}=8$ in the same units. A zero divisor leaves the adjustment unavailable.

**Research hypothesis.** Could the adjusted mean estimate the mean lifetime of a compound system conditional on its formation? To see the assumptions involved, suppose a specified preparation admits a description with a formation event $F$ and an excess delay $Q_{\rm obs}$. For $0<p=\Pr(F)<1$,

$$
\mathbb E[Q_{\rm obs}]=p\,\mathbb E[Q_{\rm obs}\mid F]+(1-p)\,\mathbb E[Q_{\rm obs}\mid F^c].
$$

Dividing the mean by a common $T$ recovers the conditional mean under this model if $p=T$ and the nonformation contribution vanishes. One must also justify how the measured mean relates to the mode weights and why the conditional excess delay represents a lifetime. A positive delay by itself cannot establish formation. Scaling individual modes supplies neither event labels nor a conditional lifetime distribution. For estimated or channel-dependent transmissions, a further argument is needed for the weighting and the average of ratios.

## Numerical limits

Keep the failed direct slot, attempted count, expression, reason, conditioning and residuals. Break lines and fills there. Never interpolate, draw a limit marker or count a limit as a sample. A separately verified two-sided limit needs its own ID and export, signed steps from both sides, independent evidence and convergence checks. For the eligible singular one-channel case use at least three shrinking steps. The diagonal control gives 0.8. The rotated continuation 0.08 is a different calculation without that certificate. A well-conditioned open solution at a bright bare pole remains a direct result.

Exact recovery is bounded to at most 16 states and 16 channels. A local size challenge left nine slots unavailable at dimension 32. Thirteen single-precision complex results missed a tighter historical comparison. Neither tighter numerical work nor a finite independent estimate replaces a withheld point. Check phase resolution, unresolved multiplets, leakage, tiny transmissions and weak denominators. Narrow poles can evade a coarse energy mesh. Re-measure a suspect Q from verified inputs in a new parent. Preserve the original.
