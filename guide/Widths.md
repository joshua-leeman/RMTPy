# Widths and poles

[README](../README.md) · [Spectral clocks](Closed.md#spectral-power) · [Channel construction](Physics.md#channel-construction) · [Next, scattering and delays](Channels.md)

Which width was measured? Projecting a closed eigenstate onto one channel asks where the coupling lies. Diagonalizing the open system asks how fast a resonance decays. For both families give `api.plan` the raw coordinate, a physical `contacts` matrix $W$ of size $D\times C$ in $\sqrt E$ and a sequence of real `multipliers`. The position in that sequence identifies the opening. Its value $m$ multiplies the amplitude. The intensities scale as $m^2$.

## Closed projections

[Width request](examples/widths.py) uses `"widths"`, `fields=("energies","intensity")`, distinct zero-based eigenstate labels `states`, distinct physical `channels` and a required boolean `totals`. A total requires every channel. In the measured eigenbasis $u_\mu$,

$$
w_{\mu a}=|m u_\mu^\dagger W_a|^2,\qquad w_\mu=\sum_a w_{\mu a}.
$$

The second expression adds intensities incoherently. A nondegenerate first-order expansion at weak coupling gives the corresponding pole width approximately. Degenerate levels require diagonalizing the opening within that subspace. Strong mixing can redistribute widths while their sum remains $\operatorname{Tr}(m^2WW^\dagger)$.

Use `kind="widths"` with `state` (one measured label or a list of distinct labels), `channel` (one physical label or `"total"`), `strength` (opening position, default 0) and finite increasing nonnegative `edges`. `scale="mean"` refits the pooled mean on each deletion. `"raw"` keeps E. A fixed positive energy divisor also works. Scaled axes are dimensionless. Inspect `mean`, `mean_spread` in E, `scale`, `counts` and `density`. An optional `contrast` dictionary with the same number of states and its own channel and strength adds `contrast_mean`, `contrast_mean_spread` and `contrast_density` for the primary minus the other selection.

Specify `theory="finite_frame"` or `"porter_thomas"` up front to compute `prediction` and `difference` with a fitted divisor. A later built-in prediction on `density` requires a raw or fixed scale. The finite-frame law needs a GOE or GUE frame. The [Porter–Thomas](https://doi.org/10.1103/PhysRev.104.483) comparison assumes Gaussian components. Check orthogonality, equal nonzero selected norms and real symmetry where required. A supported generator alone cannot justify these assumptions.

## Bin probabilities before densities

Compute the probability in a bin first, then divide by its width. All three one-dimensional examples keep eligible tails in the denominator. The final right edge differs. Interior edges go to the bin on their right.

| Observable | Bin probability | Edge and tail accounting | Density units |
|---|---|---|---|
| Closed intensity | $N_j/(nk)$ for $n$ eligible Hamiltonians and $k$ selected states per draw | Half-open throughout. Equality at the final edge overflows. Zeros are counted separately and may be binned. See `diagnostics.primary` for below, above and visible mass. | 1/E raw, 1 scaled |
| Pole full width | $N_j/N_{\rm eligible}$ | Final right edge included. Separate zeros, underflow, overflow and excluded conversions. A failed conversion contributes no eligible width. | 1/E raw, 1 normalized |
| [Delay distribution](Channels.md#delays) | $W_j/\sum W$ over finite accepted modes with finite positive weights | Final right edge included. `mass` includes two tail entries. Mode counts alone cannot recover weighted mass. | E for raw delay, state for unfolded delay, 1 per natural log interval |

Take samples 0.5, 1, 2, 3 and edges 0, 1, 2. For the closed projection with two states on two draws the counts are (1,1), with two above. The displayed integral is **1/2**. For four eligible pole widths they are (1,2), with one above. The integral is **3/4**. Neither displayed range needs renormalizing to one.

For delays take edges 0.5, 1, 2, samples 0.25, 1, 2, 3 and weights (1,1,2,4)/8. The four masses including tails are (1,0,3,4)/8. The inner densities are 0 and 3/8 in reciprocal delay units. Divide by the change in natural log instead for `log_density`. These arithmetic examples isolate the edge conventions.

## Open poles

[Resonance request](examples/resonances.py) uses `"resonances"` with `fields=("poles",)`. Write a pole as $z=e-i\Gamma/2$. Its center is $e$ and its full width is $-2\operatorname{Im}z$. Count every algebraic contribution. Check failures separately for each opening.

`kind="open_powers"` takes all openings and nonnegative `times`, positive `tile` (default 128), optional hard or Gaussian `window` (default none), and `coordinate`. Raw is default. Affine needs `affine=[slope,offset]` with positive slope. Ensemble and positive-degree fit maps give counts. The time units are respectively 1/E, 1/x and 1/state. In raw coordinates the two amplitudes are

$$
Z_c=\sum_j w_j e^{-ie_j u},\qquad
Z_p=\sum_j w_j e^{-ie_j u}e^{-\Gamma_j u/2}.
$$

Use the same $u$ for phase and decay. Complete sums use $t$ and $D^2$. A window uses $t/g$ and the pooled divisor with the **resolved surviving multiplicity at this opening**. Mixed or uncertain multiplicity can withhold a window. A nonlinear map with nonzero damping has no general width scale. Inspect the damping and phase diagnostics. Center power can remain available.

Read `opening1_centers_ordinary` beside `opening1_poles_ordinary`. For either prefix also inspect `ordinary_spread`, `plugin`, `connected`, `ordinary_difference` and `connected_difference` (opening minus opening 0 on shared support) and, without a window, `deficit`. `opening1_contrast` compares ordinary damped and center powers within the opening.

## Single-opening reductions

Each of these `kind` values requires a zero-based `opening`. Supply finite increasing bin edges wherever requested.

| Kind | Other selectors | Results and comparison limits |
|---|---|---|
| `resonance_histogram` | `edges` and `observable`. Use `centers` or `gaps` with the coordinate options above, `coefficient` with positive `degree`, or `widths` with optional `normalization`. | `counts`, `density`, plus `mean` and `spread` for coefficients. For widths omit normalization or pass `None`. The string `"raw"` is rejected here. |
| `complex_histogram` | `edges` for center divided by radius, positive `width_edges` for $\Gamma D\rho(e)$ | `width0_counts`, `width0_conditional_mass`, `width0_density`, `width0_log_density` by width bin. Normalize on the captured rectangle. Log widths use base 10. `conditional_mean` uses geometric representatives. `weisskopf` and `moldauer` are unconditioned benchmarks. |
| `visible_delay` | Physical `energies` | `delay`, `trace_mean`, `delay_spread` in 1/E. `closed_density` compares `delay` with the closed reference. |
| `delay_correlation` | `separations` in local spacings, optional `center` defaulting to support midpoint, both probes interior | Dimensionless `correlation`. `universal_1`, `universal_2` and the strongly overlapping `ericson_1`, `ericson_2` have different assumptions. |

`normalization="weisskopf"` uses $\Gamma D\rho(e)/[\sum_a T_a(e)/(2\pi)]$ at the pole center with unit-integral closed density. Only a usable local divisor and density admit the conversion. The resulting width and density are dimensionless. `weak` and `ideal` compare normalized width density in their respective limits. See [Kurilov and Ostrovsky](https://arxiv.org/abs/2512.18717) and [Fyodorov and Sommers](https://arxiv.org/abs/cond-mat/9507117) for reference regimes. Inequivalent channels and finite size require separate assessment.
