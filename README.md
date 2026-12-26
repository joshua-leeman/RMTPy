# RMTPy

RMTPy studies how the spectra and dynamics of random Hamiltonians appear in
quantum scattering. It constructs Sachdev–Ye–Kitaev (SYK) Hamiltonians and
reference random-matrix ensembles, couples them to external channels, and
measures spectral correlations, resonance widths, transmission, and time delay.
A complementary calculation follows the evolution of a basis state and tests
density-operator estimates derived from spectral form factors.

The common construction makes it possible to compare several aspects of the
same system: level repulsion in the closed spectrum, the redistribution of
lifetimes when channels are opened, and correlations in the resulting scattering
amplitudes. Reference ensembles separate the effects of spectral correlations,
eigenvector statistics, and channel geometry. Raw and unfolded analyses expose
how the smooth density of states affects comparisons with universal predictions.

An **ensemble** generates closed Hamiltonians. A **compound** adds channel
couplings to an ensemble. A **simulation** averages observables over independent
Hamiltonian draws and saves the accumulated statistics, numerical references,
and figures.

```text
Ensemble ──► H ──► spectra, eigenvectors, state evolution
    │
    └── + channel matrix W ──► Compound ──► H_eff, S(E), Q(E)
                                              │
                                              └── poles, widths, delays

Simulation ──► ensemble averages and uncertainties ──► NPZ + manifest + plots
```

- [Physical framework](#physical-framework)
- [Observables and their interpretation](#observables-and-their-interpretation)
- [Historical illustrations](#historical-illustrations)
- [Installation](#installation)
- [Ensembles and channels](#ensembles-and-channels) and [working examples](#working-examples)
- [Simulation reference](#simulation-reference)
- [Statistical uncertainty](#statistical-uncertainty)
- [Saved runs and plotting](#saved-runs-and-plotting)
- [Theory completion and aggregation](#theory-completion-and-aggregation)
- [Slurm jobs](#slurm-jobs)
- [Numerical limits](#numerical-limits) and [source overview](#source-overview)

## Physical framework

### SYK and reference ensembles

The SYK Hamiltonian couples every set of $`q`$ distinct Majorana modes through
an independent Gaussian interaction. For $`q=4`$, RMTPy uses

```math
H=\sum_{i<j<k<l}J_{ijkl}\chi_i\chi_j\chi_k\chi_l,
\qquad \{\chi_i,\chi_j\}=2\delta_{ij},
\qquad
\mathbb E[J_{ijkl}]=0,\quad
\mathbb E[J_{ijkl}^2]=\frac{3!J^2}{N_m^3}.
```

Here $`N_m`$ is the number of Majorana modes and $`J`$ is
`interaction_strength`. The supported even-$`q`$ models use coupling variance
$`(q-1)!J^2/N_m^{q-1}`$. The matrix builder multiplies the monomials by $`i`$
when $`q\bmod4=2`$, ensuring Hermiticity. Even-$`q`$ interactions preserve
fermion parity; calculations use one parity sector of dimension

```math
D=2^{N_m/2-1}.
```

At fixed interaction order, SYK has $`\binom{N_m}{q}`$ random couplings,
growing polynomially with $`N_m`$ while its Hilbert space grows exponentially.
This produces a structured many-body Hamiltonian. Its spectral
statistics can nevertheless approach random-matrix predictions over suitable
energy and time scales. Comparing different observables and unfolding choices
helps locate that regime and identify departures from it.

The Gaussian orthogonal, unitary, and symplectic ensembles (GOE, GUE, GSE)
provide reference Hamiltonians with Dyson indices $`\beta=1,2,4`$.
Bogoliubov–de Gennes classes C and D impose particle-hole symmetry. The Poisson
ensemble combines independent level positions with a selectable random
eigenvector basis; its GSE option repeats each position twice. This allows
uncorrelated positions to be studied with different channel projections and
degeneracy conventions. RMTPy labels its Poisson spectral reference by $`\beta=0`$.

For SYK, the implemented reference class depends on $`q`$ and $`N_m`$.
The $`q=4`$, $`N_m=24`$ configuration illustrated below has GOE symmetry.
GSE spectra have a declared twofold eigenvalue degeneracy, which enters the
spacing and form-factor conventions. The symmetry of an open system also
depends on its channel states: a channel construction can break an
antiunitary symmetry of the closed Hamiltonian.

### Channels, poles, and scattering

Let $`W`$ be the $`D\times C`$ matrix coupling the internal Hilbert space to
$`C`$ channels. Its entries have units of the square root of energy. The
channel amplitudes are energy independent, and the effective Hamiltonian is

```math
H_{\mathrm{eff}}=H-\frac{i}{2}WW^\dagger,
\qquad
\mathcal E_n=e_n-\frac{i}{2}\Gamma_n.
```

The poles $`\mathcal E_n`$ give resonance centers $`e_n`$ and decay widths
$`\Gamma_n\geq0`$. We use $`\hbar=1`$, so $`\Gamma_n^{-1}`$ is the
probability-decay time of a resonance. The anti-Hermitian term couples internal
states through their common decay channels. Increasing the opening can
therefore reorganize both resonance positions and widths, including the
formation of broad and long-lived resonance groups.

At probe energy $`E`$, the reaction matrix and scattering matrix are

```math
\mathsf K(E)=\frac12W^\dagger(E-H)^{-1}W,
\qquad
S(E)=[I+i\mathsf K(E)]^{-1}[I-i\mathsf K(E)]
    =I-iW^\dagger(E-H_{\mathrm{eff}})^{-1}W.
```

The channel-space identity $`I`$ has dimension $`C`$. For Hermitian $`H`$, real
energy, and no absorption, these equations give a unitary $`S`$ wherever the
resolvents are defined, with limiting values at removable singularities. The
implementation evaluates the reaction matrix in the closed eigenbasis and solves
the channel-space linear system; numerical behavior near a closed level is
discussed under [numerical limits](#numerical-limits). Scattering-correlation
simulations can also include uniform absorption through a positive imaginary
energy shift. Their absorption convention is specified in the simulation
reference.

### Energy and time conventions

Throughout this README, $`E_n`$ denotes a closed-system level, $`e_n`$ a pole
center, $`R`$ the number of Hamiltonian realizations, and angle brackets an
ensemble average. Overlines denote population means or finite-sample means
as specified locally; hats identify corrected finite-sample estimates.
The spectral density $`\rho(E)`$ is normalized to one;
the level-counting density is $`D\rho(E)`$. The local spacing and Heisenberg
time used by the scattering calculations are

```math
d(E)=\frac{1}{D\rho(E)},\qquad t_H(E)=\frac{2\pi}{d(E)}.
```

These definitions count all eigenvalues in the chosen sector. The declared
degeneracy is handled separately in spacings and form factors.
$`E_0`$ denotes the ensemble's nominal spectral radius, used for energy axes
and default couplings; it is a reference scale rather than the largest level
of each draw. For Gaussian, BdG, and Poisson ensembles, $`E_0=N_mJ`$.
SYK derives its radius from its $`q`$-Hermite density model.

## Observables and their interpretation

### Density, unfolding, and level spacings

A raw spacing contains both the local density variation and fluctuations about
that density. Unfolding removes a chosen smooth profile. If $`F(E)`$ is its
normalized cumulative density, RMTPy maps energies to

```math
x=D[F(E)-F(0)],\qquad \frac{\mathrm dx}{\mathrm dE}=D\rho(E).
```

For a smooth positive density, the local spacing is then of order one, with
physical zero fixing the origin. The derivative identity describes the
continuous map; numerical CDF interpolation approximates it.
The choice of density determines which fluctuations remain in the result:

| Analysis | Density used | Interpretation |
| --- | --- | --- |
| Raw | Original energy coordinates | Includes the global density profile and its fluctuations |
| Weight-unfolded | A fixed reference density for the ensemble | Removes the common profile while retaining fluctuations between realizations |
| Variate-unfolded | A polynomial density fitted to each realization | Also removes the smooth modes represented by the fitted polynomial terms |

The reference weight $`\rho_0`$ is a semicircle for Gaussian and BdG
ensembles, uniform for Poisson, and $`q`$-Hermite for SYK. The latter is an
approximate finite-$`N_m`$ spectral density, as derived by
[García-García and Verbaarschot](https://arxiv.org/abs/1701.06593);
[higher-order moment corrections](https://arxiv.org/abs/1801.02696) delimit
its exactness. For realization
$`r`$, the fitted density is

```math
\rho_{L,r}(E)=\rho_0(E)\sum_{n=0}^{L}c_n^{(r)}\widehat P_n(E/E_0),
\qquad
c_n^{(r)}=\frac1D\sum_{j=1}^{D}\widehat P_n(E_{rj}/E_0).
```

The polynomial systems are normalized to their theoretical reference weights,
and $`c_0=1`$. The SYK weight evaluates a 100-factor truncation of the
$`q`$-Hermite infinite product. Legendre functions include $`\sqrt{2n+1}`$; odd
coefficients retain asymmetry. For a closed spectrum request a fit degree
explicitly. The count map integrates in arcsine coordinates with Simpson
quadrature and interpolates within the density support. Inspect
`estimate.details["excluded"]` before comparing coordinates. An unsupported
or decreasing map leaves the original energy row intact. Use `eligible`
to select the intersection by position in the sorted run. The coefficient
analysis includes samples beyond the plotted histogram range.

Nearest-neighbor spacings probe correlations on the scale of one level
separation. Wigner–Dyson references exhibit level repulsion, whereas the
Poisson reference has finite density at zero spacing. RMTPy accounts for
the declared eigenvalue degeneracy when forming spacings. For doublets,
`distinct_gaps` uses adjacent block centers. `state_spacings` divides the
gap by two and counts it twice. Inspect block splittings before interpreting
those spacings. Use edges in the selected coordinate for closed histograms.
The Wigner surmises
are reference approximations to bulk spacing laws; particle-hole symmetry
and spectral edges introduce additional structure.
The classical ensemble framework and bulk two-level correlations originate in
[Dyson's three-ensemble theory](https://doi.org/10.1063/1.1703773) and
[correlation-function calculation](https://doi.org/10.1063/1.1703775).

### Spectral form factors

For each draw retain the complex amplitude until after pooling. The entire
spectrum has unit weights, argument $`u=t`$ and normalization $`B=D^2`$.
An explicit hard or Gaussian window uses $`u=t/g`$ and
$`B=Dg\overline{\sum_j w_{rj}^2}`$, where $`g`$ counts exact multiplicity.
Empty rows remain in the ensemble average.

```math
Z_r=\sum_j w_{rj} e^{-i x_{rj}u},\qquad
\widehat K=\frac{\overline{|Z|^2}}B,\qquad
\widehat K_{\rm c}=\frac{\sum_r |Z_r-\overline Z|^2}{(R-1)B}.
```

Here $`R`$ counts retained Hamiltonians. The connected point needs two
draws. Its plug-in version uses $`R`$ in place of $`R-1`$. A measured
window denominator can still introduce ratio bias. Whole-draw deletion
recomputes both the centering and the denominator. Zero support prevents
the point, and a single supporting row can prevent its error bar alone.

Use `coordinate="raw"` for energy, `"ensemble"` for the fixed count map or
`"fit"` with a positive `degree` for a complete-row fit. Raw time has units
of inverse energy. Unfolded arguments are conjugate to level counts.
Use `window=None`, `dict(kind="hard", left=-1., right=1., closed=False)`
or `dict(kind="gaussian", center=0., width=2.)`. The boundary flag applies
to both endpoints. Width is the standard deviation of the amplitude weight.

Complete GSE has unit ordinary power at zero and time average $`2/D`$
for intact pairs without additional degeneracies. A constant nonzero window
gives $`K(t/g)/g`$. Bulk comparisons describe the band center under a fixed
density model. The disconnected transform depends on that density.
A fitted map changes fluctuations. A stationary bulk curve cannot predict
them without a model for fitting. Inspect analytical diagnostics near the
origin and at the GSE logarithmic singularity.


### Closed-state partial widths

For a closed eigenstate $`|n\rangle`$, the channel-resolved coupling strengths
are

```math
\gamma_{na}=|\langle n|W|a\rangle|^2,
\qquad \gamma_n=\sum_{a=1}^{C}\gamma_{na}.
```

Partial-width simulations measure these quantities and divide each selected
distribution by its observed mean. Their Porter–Thomas references describe
the squared eigenvector projections expected from Gaussian amplitude
statistics, following [Porter and Thomas](https://doi.org/10.1103/PhysRev.104.483).
The implemented closed-state reference uses one real component
per channel for GOE and two otherwise; Poisson takes this choice from its
eigenvector ensemble. A single gamma-law reference for total widths further
assumes equivalent channel strengths. Nonuniform strengths and contacts that
break the relevant antiunitary symmetry require separate interpretation.
In weak opening, nondegenerate first-order perturbation theory gives
$`\Gamma_n\simeq\gamma_n`$. Within a degenerate eigenspace, the opening
must first be diagonalized; projections onto arbitrary eigenvectors need not
be the perturbative pole widths. At stronger opening, mixing through
$`WW^\dagger`$ changes the pole eigenvectors and individual decay widths.
The total-width sum remains fixed by
$`\sum_n\Gamma_n=\operatorname{Tr}WW^\dagger`$.

### Resonance centers and pole widths

Resonance statistics measure the eigenvalues of $`H_{\mathrm{eff}}`$.
Their center histogram and form factor describe the real coordinates
$`e_n`$ of the poles. The resonance form factor contains phases from those
centers; it has no factor $`e^{-\Gamma_nt/2}`$. Its departure from the
closed-system form factor measures a change in center correlations.
The code uses the closed ensemble's declared degeneracy for this statistic,
so interpreting its plateau also requires checking whether the opening
preserves that degeneracy.

The open-system density provides a complementary observable:

```math
\rho_{\mathrm{open}}(E)=\frac{1}{2\pi D}
\sum_{n:\Gamma_n>0}
\frac{\Gamma_n}{(E-e_n)^2+\Gamma_n^2/4}.
```

Each positive-width pole contributes a Lorentzian distributed over real energy,
with integrated weight $`1/D`$. Exactly zero-width states make no contribution
to this scattering density. Broad resonances can contribute appreciable weight
outside a finite plot interval even when their centers lie inside it. This
density is related to the Wigner delay evaluated by the resonance simulation.
Current center histograms compare with the reference weight or fitted center
density; unfolded plots compare with a uniform density.

Current width outputs use two distinct normalizations:

| Output | Coordinates and normalization |
| --- | --- |
| Pole-width histogram | $`y_n=\Gamma_n/\Gamma_{\mathrm W}(e_n)`$, using the theoretical local Weisskopf width |
| Complex-energy histogram | $`e_n/E_0`$ and $`\log_{10}[\Gamma_n/d(e_n)]`$, using the closed reference density |

Both are stored in the raw resonance buffers. Here “raw” identifies the
physical-energy calculation; the displayed widths are dimensionless. There are
no separate unfolded width or complex-energy archives. Center histograms,
spacings, and form factors have raw, weight-unfolded, and variate-unfolded
versions. The complex histogram stores probability mass per occupied
two-dimensional bin, normalized over captured counts. Pole-width plots include
weak- and perfect-coupling references when checks of the actual opening
accept its symmetry. GSE checks use the physical Kramers partners in
$`WW^\dagger`$, independently of the requested contact mode. These curves
describe equivalent-channel RMT limits; their
presence does not establish that arbitrary nonuniform couplings or finite
structured Hamiltonians satisfy those limits. The default saved width support is
0 to 10 with 200 bins, controlled by `width_histogram_support` and
`width_histogram_num_bins`. Its PDF is normalized by the eligible pole count;
underflow, overflow, and excluded local normalizations have separate counters.
`zero_width_count` additionally counts eligible zero widths, which also enter
the first bin when the support starts at zero.

The isolated-resonance reference uses Gaussian eigenvector projections.
Perfect-coupling width laws and their GOE/GSE generating functions are given
by [Kurilov and Ostrovsky](https://arxiv.org/abs/2512.18717), with the
equivalent-channel GUE crossover derived by
[Fyodorov and Sommers](https://arxiv.org/abs/cond-mat/9507117). The saved
local Weisskopf normalization is used for both limit curves; finite-size,
inequivalent-channel, and structured-ensemble deviations remain model errors.

### Transmission and escape

The population transmission coefficient is formed from the ensemble-mean amplitude:

```math
T_a(E)=1-|\overline{S_{aa}(E)}|^2.
```

It measures the deficit in coherent reflection into channel $`a`$. For a
diagonal optical scattering matrix, it is the channel transmission used in
statistical scattering theory. Averaging amplitudes before taking the modulus is
essential: $`1-\overline{|S_{aa}|^2}`$ is a different observable. Ideal coupling
has $`T_a=1`$; weak coupling and strong coherent reflection both produce small
transmission. Finite runs use an unbiased estimate of this population quantity,
given under [finite-sample
corrections](#finite-sample-corrections-for-scattering-observables); the primary
stored curve is not simply the squared sample-mean formula.

Summing over all channels gives the Weisskopf escape estimate,

```math
\frac{\Gamma_{\mathrm W}(E)}{d(E)}=
\frac{1}{2\pi}\sum_{a=1}^{C}T_a(E),
\qquad
t_{\mathrm W}(E)=\frac{1}{\Gamma_{\mathrm W}(E)}
=\frac{t_H(E)}{\sum_aT_a(E)}.
```

This estimate relates the number and transparency of escape channels to a
characteristic decay scale. It is a reference for resonance overlap and delay,
not an identity for every pole width. Transmission runs save the dimensionless
sum $`\Gamma_{\mathrm W}/d`$, including all channels even when only selected
$`T_a`$ curves are retained. The sum itself remains defined where the reference
density vanishes, although a local spacing cannot then be assigned.

### Scattering correlations and elastic enhancement

Energy-dependent scattering correlations measure how rapidly resonance
fluctuations lose memory as the probe energy changes. With
$`\delta S=S-\overline{S}`$, RMTPy's channel convention is

```math
C_{ab;cd}(\epsilon;E)=
\overline{\delta S_{ab}(E-\epsilon/2)
\delta S_{cd}(E+\epsilon/2)^*}.
```

This simulation accepts separations in $`\epsilon/\Gamma_{\mathrm W}`$
and converts them to physical energies using the theoretical midpoint width. A quadruple
`(a, b, c, d)` selects one complex component. The mean is removed at each
energy; real and imaginary parts retain separate uncertainties. Transmission
simulations also measure selected zero-separation covariances along their
energy grid.

Elastic enhancement compares fluctuations returning to their entrance
channel with fluctuations connecting distinct channels. For $`a\ne b`$,
the population ratio is

```math
F_{ab}=\frac{\sqrt{\operatorname{var}(S_{aa})
                         \operatorname{var}(S_{bb})}}
                   {\operatorname{var}(S_{ab})},
\qquad \operatorname{var}(S_{ab})=\overline{|\delta S_{ab}|^2}.
```

The primary measured `enhancement_factor` applies a group-jackknife
correction to the corresponding sample-variance ratio. The population ratio
is sensitive to time-reversal symmetry and resonance overlap. The
standalone enhancement calculation evaluates lossless scattering at $`E=0`$
and compares the same measurements against coupling and total transmission.
Full GOE/GUE correlation references and the Ericson approximation are kept
separate, since the latter assumes strongly overlapping resonances.

### Proper delays, Wigner delay, and collision times

The Wigner–Smith matrix resolves the energy dependence of scattering into
channel-space delay modes:

```math
Q(E)=-iS^\dagger(E)\frac{\mathrm dS(E)}{\mathrm dE},
\qquad Q(E)u_j=\tau_j(E)u_j.
```

Its eigenvalues $`\tau_j`$ are the proper delay times. Their distribution
retains the spread among delay modes at a fixed energy. The channel-averaged
Wigner delay is

```math
\tau_{\mathrm{Wig}}(E)=\frac{\operatorname{Tr}Q(E)}{C}
=\frac1C\sum_{n:\Gamma_n>0}
\frac{\Gamma_n}{(E-e_n)^2+\Gamma_n^2/4}
=\frac{2\pi D}{C}\rho_{\mathrm{open}}(E).
```

Resonance simulations evaluate this pole expression at physical energies
without artificial broadening, and measure its connected energy correlations.
Very narrow resonances can be missed by a coarse pointwise grid. The saved
Wigner-delay curve is a pointwise measurement, not an integral over energy bins.
Its comparison curve is $`2\pi D\rho_0(E)/C`$ from the closed reference
density; it is not computed from the ensemble-averaged open density.
Exactly zero-width poles are omitted from the scattering contribution.

The transmission-rescaled quantity is available as `adjusted`.

```math
\tau_j^{\mathrm{coll}}=
\frac{\tau_j}{\sum_a |u_{aj}|^2T_a^{\mathrm{th}}}.
```

The denominator uses channel transmissions and the delay mode's channel
weights. The explicit mean-transmission approximation agrees with this
expression when all channel transmissions coincide. Equal amplitudes alone
need not ensure that equivalence for arbitrary contacts.
The plotted reference scales are $`t_H/C`$ for proper delays and
$`t_{\mathrm W}`$ for adjusted times.

Delay unfolding uses a finite-interval energy map. For an inverse-time
interval $`\Delta`$ centered at $`E`$,

```math
\mathcal U_E(\Delta)=D\left[F(E+\Delta/2)-F(E-\Delta/2)\right],
\qquad \widetilde\tau=\frac{1}{\mathcal U_E(1/\tau)}.
```

Locally, $`\widetilde\tau\simeq d(E)\tau`$. Finite positive delays and
finite positive transformed intervals contribute to unfolded histograms.
Adjusted times are formed before this transformation.

The compact-support delay reference is the many-channel expression in
Eq. (16) of [Sommers, Savin, and Sokolov](https://arxiv.org/abs/cond-mat/0105164),
with coupling parameter $`2/\overline T-1`$, where
$`\overline T=C^{-1}\sum_aT_a^{\mathrm{th}}`$. Its derivation assumes
many equivalent channels, strongly overlapping resonances, and a small
channel-to-level ratio $`C/D`$. It reduces at ideal transmission
to the large-channel limit associated with the
[Brouwer–Frahm–Beenakker distribution](https://arxiv.org/abs/chao-dyn/9705015).
Using a mean transmission for unequal channels is an approximation. The
finite-support curve is a limiting reference; finite-channel samples can
have tails beyond its edges. Unfolded plots use this reference with
$`t_H=2\pi`$, rather than applying the finite-interval CDF map to its entire
PDF. Their comparison is therefore local even though the samples use the
finite-interval transformation.

### Ensemble dynamics and density-operator estimates

A basis seed $`i`$ evolves at physical time under the same Hamiltonian
whose levels supply the reference. In the eigenbasis of $`H=VEV^\dagger`$,

```math
p_j(t)=\overline{\left|\sum_k V_{jk}\overline{V_{ik}}e^{-i E_k t}\right|^2}.
```

For an invariant frame independent of the energies, write $`F`$ for the
ordinary complete raw power. A real GOE seed has predicted survival
$`(2+DF)/(D+2)`$. Unitary and symplectic frames give $`(1+DF)/(D+1)`$.
Share the remaining mass among the other allowed labels. In the symplectic
basis the time-reversed partner receives zero. A sole pair evolves by a
common phase. For Poisson use the selected frame and one uniform energy per
block. The Majorana SYK scalar comparison is a benchmark.

The returned purity and entropy describe the diagonal mean. The population
distance $`\frac12\sum_i |p_i-q_i|`$ is a trace distance when symmetry
justifies diagonality. The other diagnostics
compare each evolved pure state with a diagonal reference
$`\operatorname{diag}(q_i)`$, then average the loss:

```math
L_{\mathrm{HS}}(p,q)=1+\sum_iq_i^2-2\sum_ip_iq_i,\qquad
L_{\mathrm{KL}}(p,q)=-\sum_ip_i\ln q_i.
```

Within this diagonal estimator family, the empirical choice $`q=p`$ gives
$`B_{\mathrm{HS}}=1-\sum_i p_i^2`$ and
$`B_{\mathrm{KL}}=H(p)=-\sum_i p_i\ln p_i`$. The excess losses compare
the mean populations with the reference:

```math
L_{\mathrm{HS}}-B_{\mathrm{HS}}=\sum_i(p_i-q_i)^2,\qquad
L_{\mathrm{KL}}-H(p)=\sum_ip_i\ln(p_i/q_i).
```

A common zero contributes zero. Positive mass outside predicted support
makes the relative entropy divergent. Inspect leakage diagnostics and
unavailable values before interpreting an apparent support failure.

## Historical illustrations

The retained figures are labeled as even-parity SYK with $`q=4`$ and
$`N_m=24`$, corresponding to $`D=2048`$. The open-system labels specify
$`N_f=2`$, hence $`C=\binom{12}{2}=66`$. They illustrate earlier
calculations and plotting conventions. The image files have no accompanying
run manifests, so their realization counts, seeds, and precise channel
construction cannot be verified from these assets. They should not be used
as numerical validation of the current implementation.

![Weight-unfolded SYK nearest-neighbor spacings compared with GOE, GUE, GSE, and Poisson references](assets/readme/syk-level-spacings.png)

*Nearest-neighbor spacings after unfolding with the SYK reference weight.
The suppression of small spacings shows level repulsion. The GOE curve is
the symmetry-matched reference. The historical GUE and GSE overlays differ
from the unit-mean surmises now evaluated by `rmtpy.universal.wigner_surmise`.*

![Historical weight-unfolded SYK pole distribution with an energy-resolved mean-width curve](assets/readme/syk-resonance-poles.png)

*Pole centers and widths. The horizontal coordinate is $`e/E_0`$ and the
vertical coordinate is labeled $`\log_{10}\gamma`$ in the historical
weight-unfolded convention. The cyan curve gives the
energy-resolved mean width in that convention. The broad vertical spread
shows that poles at similar energies can have substantially different
lifetimes. Current complex-energy output instead uses
$`\Gamma/d(e)`$ in the raw archive.*

![Historical SYK proper-delay distribution with spectral form factors on a separate vertical axis](assets/readme/syk-time-delay-sff-overlay.png)

*Weight-unfolded proper delays at $`E=0`$. The yellow distribution and black
BFB reference use the linear left axis. The ordinary and connected spectral
form factors use the logarithmic right axis; the dotted line is the GOE
connected reference. Their common time coordinate compares scattering and
spectral time scales without equating the observables. Current delay plots
use logarithmic bins, two density panels, and transmission-dependent references.*

![SYK channel-zero transmission as a function of physical energy](assets/readme/syk-transmission-coefficient.png)

*Channel-zero transmission, $`T_0(E)=1-|\overline{S_{00}(E)}|^2`$.
Transmission is close to unity near the spectral center and falls toward
the edges. Current runs use 27 Monte Carlo energies and a separate
401-point theory grid. Transmission is evaluated in physical energy and has
no unfolding variants.*

## Installation

Run RMTPy from a source checkout with Python 3.14 or later:

```bash
git clone https://github.com/joshua-leeman/RMTPy.git
cd RMTPy

conda create -n rmtpy-env -c conda-forge \
  python=3.14 numpy scipy numba attrs cattrs matplotlib psutil
conda activate rmtpy-env
```

NumPy and SciPy provide arrays, sparse operators, special functions, and
BLAS/LAPACK routines. Numba compiles numerical kernels; `attrs` and `cattrs`
provide validated records and conversion. Matplotlib generates the figures.
Run Python from the repository root so the source packages are importable.

The scientific rendering checks use LaTeX with `amsmath`, `amssymb` and
Latin Modern Roman. Numerical execution and saving do not require TeX.
Import `api` from `rmtpy` and physical models from `rmtpy.ensembles`
and `rmtpy.compounds`.

## Ensembles and channels

### Ensemble catalogue

The short aliases and full class names are both exported by `rmtpy.ensembles`.
All concrete ensembles use `num_majoranas` to set $`D=2^{N_m/2-1}`$, including
those constructed directly as random matrices.

| Alias | Class | Construction | Spectral reference | Weight and polynomials |
| --- | --- | --- | --- | --- |
| `GOE` | `GaussianOrthogonalEnsemble` | Real symmetric Gaussian matrix | $`\beta=1`$ | Semicircle; Chebyshev-$`U`$ |
| `GUE` | `GaussianUnitaryEnsemble` | Complex Hermitian Gaussian matrix | $`\beta=2`$ | Semicircle; Chebyshev-$`U`$ |
| `GSE` | `GaussianSymplecticEnsemble` | Self-dual Hermitian matrix with Kramers degeneracy | $`\beta=4`$ | Semicircle; Chebyshev-$`U`$ |
| `BdGC` | `BogoliubovDeGennesCEnsemble` | Particle-hole-symmetric block matrix | $`\beta=2`$ bulk reference | Semicircle; Chebyshev-$`U`$ |
| `BdGD` | `BogoliubovDeGennesDEnsemble` | Imaginary antisymmetric Hermitian matrix | $`\beta=2`$ bulk reference | Semicircle; Chebyshev-$`U`$ |
| `Poisson` | `PoissonEnsemble` | Independent uniform positions, repeated for GSE, and a random eigenvector basis | $`\beta=0`$ | Uniform; Legendre |
| `SYK` | `SachdevYeKitaevEnsemble` | Random even-$`q`$ Majorana interactions | Determined by $`q,N_m`$ | $`q`$-Hermite |

Constructors are keyword-only. Their common parameters are:

| Parameter | Meaning and default |
| --- | --- |
| `num_majoranas` | Required even integer from 4 to 32, subject to the SYK limits below |
| `interaction_strength` | Positive energy scale $`J`$; default 1 |
| `max_spectral_polynomial_degree` | Largest realization-density truncation; default 4; zero disables variate unfolding |
| `dtype` | Numerical dtype; default `complex128`, with corresponding real and complex working types |
| `seed` | Unsigned 128-bit integer required for sampling |
| `stream` | Unsigned 128-bit integer identifying a sequence within a seed, default 0 |

`matrix_stream(indices)`, `eigsys_stream(indices)`, and `eigvals_stream(indices)`
yield one Hamiltonian, eigensystem, or spectrum per distinct positive global
index. Poisson's
`eigvec_ensemble_flag` selects `"GOE"`, `"GUE"`, `"GSE"`, `"BdGC"` or `"BdGD"`, defaulting to
`"GUE"`. Its levels and eigenvectors use separate random draws. The GSE option
diagonalizes a GSE draw and assigns sorted uniform positions in adjacent
doublets. The declared degeneracy is therefore two for this option, although
its spectral reference remains Poisson. Requesting eigenvectors leaves the
levels unchanged at every index.

SYK accepts `q` in `{2, 4, 6, 8, 10}`, with `q < num_majoranas`, and selects
its sector through `is_even_parity`, defaulting to `True`. Storage for the
decomposed Majorana monomials imposes these constructor limits:

| $`q`$ | Maximum $`N_m`$ |
| ---: | ---: |
| 2 or 4 | 32 |
| 6 | 26 |
| 8 | 24 |
| 10 | 22 |

For `q=2`, the code uses Poisson spectral references. For higher `q`, it uses
GOE when `q % 4 == 0` and `num_majoranas % 8 == 0`, GSE when
`q % 4 == 0` and `num_majoranas % 8 == 4`, and GUE otherwise. These are the
implemented reference assignments; they do not imply that every finite
spectrum or observable follows the corresponding limiting law.

### Channel construction

The public compound classes are exported by `rmtpy.compounds`:

| Class | Closed source and channel states |
| --- | --- |
| `CompoundEnsemble` | Gaussian or BdG ensemble; basis-state contacts, Kramers-paired by default for GSE |
| `PoissonCompoundEnsemble` | Poisson spectrum; projections determined by its eigenvector ensemble, with paired contacts by default for its GSE option |
| `SYKCompoundEnsemble` | SYK Hamiltonian; parity-sector Fock-state contacts with optional symmetry adaptation |

Supply exactly one of these channel selectors:

- `num_free_complex_fermions=Nf` selects $`C=\binom{N_m/2}{N_f}`$ channels,
  with $`0\leq N_f\leq N_m/2`$.
- `num_open_channels=C` selects any integer $`1\leq C\leq D`$ directly.

For example, `SYKCompoundEnsemble(ensemble=ensemble, num_open_channels=3)`
creates three channels. The resolved count is always available as
`compound.num_open_channels`; `compound.num_free_complex_fermions` is `None`
in direct-count mode.

For Gaussian GSE and Poisson with a GSE eigenvector basis,
`symmetry_preserving_contacts=True` is the default. In the Hamiltonian's
block basis the channel states are ordered
$`(|0\rangle,|D/2\rangle),(|1\rangle,|D/2+1\rangle),\ldots`$.
Both selectors retain their specified channel count; paired mode requires it
to be even and requires exactly equal amplitudes within each adjacent pair,
including paired zeros. Invalid inputs are rejected before sampling.
Set `symmetry_preserving_contacts=False` for contacts on the first $`C`$
basis coordinates, allowing odd counts and independent amplitudes in
intentional symmetry-breaking studies. The option does not change Gaussian
GOE/GUE, BdG, or Poisson/GOE/GUE basis contacts. Contact selection is
deterministic and consumes no random numbers.

Before symmetry adaptation, the SYK fermion-number selector includes every state
with exactly $`N_f`$ occupied complex modes, and its parity must match the
Hamiltonian sector. Direct-count selection orders states by particle number and
then lexicographically by occupied-mode indices within that sector. Even parity
begins with the vacuum and then pairs; odd parity begins with single-particle
states and then triples. Selection can end within a particle-number group. The
two selectors can therefore produce different contacts at the same channel
count.

`SYKCompoundEnsemble` defaults to `symmetry_preserving_contacts=True`.
For GOE-class SYK it forms orthonormal real combinations of canonical states
and their antiunitary partners. Complementary seeds use independent real and
imaginary combinations, including at half filling. For GSE-class SYK it forms
adjacent Kramers pairs; the channel count must be even and strengths within
each pair must agree. In this mode $`N_f`$ selects the seed sector: the
contacts can combine different occupation sectors. Construction is
deterministic and does not consume random numbers.

Set `symmetry_preserving_contacts=False` to retain distinct canonical Fock
contacts. This permits odd GSE channel counts and independent strengths, but
can break the closed Hamiltonian's antiunitary symmetry. Other SYK classes
use canonical states under either setting. Hamiltonian and channel matrices
share a basis, with `conjugated_coupling_matrix` equal to the coupling adjoint.
Width-reference availability checks the relevant opening symmetry;
these checks do not establish the applicability of the reference distribution
to a particular finite system. An explicit opt-out can still give a
symmetry-preserving opening, for example a fully open, uniformly coupled GSE.

Saved compounds record the boolean and matching `channel_model`.
Gaussian and Poisson models are `"kramers-paired"` or `"basis-state"`;
SYK models are `"symmetry-preserving"` or `"canonical-fock"`.
Contact labels have no version suffix. Output paths and aggregation configuration
distinguish these models. Theory integration controls are retained in manifests
without adding an `inner_...` directory level.
Serialized configurations missing either provenance field, and contradictory
flags, are rejected. There is no migration or inference of older defaults.

`couplings` supplies the amplitudes $`v_a`$: either a positive finite scalar
for every channel or a finite nonnegative real sequence of length $`C`$.
The constructor copies sequences. The default is $`v_a=\sqrt{E_0}`$.
A useful dimensionless strength label is

```math
\alpha=\log_{10}\left(\frac{C^{-1}\sum_a v_a^2}{E_0}\right).
```

It labels the opening amplitude relative to the spectral scale; transmission
is calculated separately from the scattering matrix.

Compounds provide `effective_hamiltonian_stream()` and `partial_widths_stream()`. Energy-dependent
methods include `reaction_matrix_stream()`, `reaction_matrix_pair_stream()`,
`scattering_matrix_stream()` and `wigner_smith_matrix_stream()`.

## Working examples

### A closed spectrum and an open compound

This small SYK system has eight levels in its even-parity sector and six
channels formed from states with two complex fermions:

```python
import numpy as np

from rmtpy import api
from rmtpy.compounds import SYKCompoundEnsemble
from rmtpy.ensembles import SYK
from rmtpy.families.delays import unpack

ensemble = SYK(
    q=4,
    num_majoranas=8,
    is_even_parity=True,
    max_spectral_polynomial_degree=0,
    seed=2025,
)
levels = next(ensemble.eigvals_stream(indices=(1,))).copy()
print(ensemble.dimension, ensemble.universality_class)  # 8, GOE
print(np.diff(levels).shape)                            # (7,)

compound = SYKCompoundEnsemble(
    ensemble=ensemble,
    num_free_complex_fermions=2,
)
pole_plan = api.plan(
    ensemble,
    "resonances",
    sequence=ensemble.sequence,
    measurements=dict(fields=("poles",), coordinate="raw", contacts=compound,
                      multipliers=(1.0,)),
)
poles = api.sample(pole_plan, indices=(2,), workers=1).rows[0].poles[0]
centers, widths = poles.real, -2 * poles.imag

delay_plan = api.plan(
    ensemble,
    "delays",
    sequence=ensemble.sequence,
    measurements=dict(fields=("packed",), coordinate="raw", contacts=compound,
                      energies=[0.0], multipliers=(1.0,)),
)
draw = api.sample(delay_plan, indices=(3,), workers=1).rows[0]

delays = np.linalg.eigvalsh(unpack(draw.packed[0]))
paired_levels = draw.energies
print(compound.num_open_channels, poles.shape)  # 6, (8,)
print(delays.shape)                            # (1, 6)
```

The pole and delay calculations use different indices here. Repeating
an index reuses the same Hamiltonian. The spectrum `paired_levels` belongs
to the same draw as `delays` and can be used for realization-specific
unfolding. Streams can reuse working arrays, so copy values that must
survive the next iteration.

The ensemble also exposes its `MajoranaFermionBasis`:

```python
basis = ensemble.majorana_fermion_basis
majoranas = basis.majorana_fermions
annihilation, creation = basis.complex_fermions
vacuum = basis.vacuum_state
parity_slice = basis.parity_block_slice
print(basis.dimension, majoranas[0].shape, vacuum.shape)  # 16, (16, 16), (16, 1)
```

These sparse operators act on the full Fock space. The basis also supplies
charge conjugation. The Hamiltonian uses monomials restricted to the selected
parity block. Operators and monomial data are built lazily and cached for
reuse across realizations.

### Execute, inspect, save, and reload

The paired path saves every population and the exact raw levels used in
the evolution. A separate spectra-only plan needs only the energies.

```python
from tempfile import TemporaryDirectory
from matplotlib.figure import Figure
from rmtpy import api
from rmtpy.ensembles import GSE

source = GSE(num_majoranas=8, seed=7)
times = [0., 0.2, 0.8, 2.]
spec = api.plan(source, "states", sequence=source.sequence, measurements=dict(
    fields=("energies", "populations"), coordinate="raw", initial=0, times=times))
with TemporaryDirectory() as store:
    run = api.save(api.sample(spec, indices=range(1, 9), workers=1), store=store)
    empirical = api.estimate(run, statistic=dict(kind="populations"), uncertainty="delete_draw")
    measured = api.predict(run, model=dict(law="measured"), reference=None)
    estimate = api.load(api.attach(run, empirical), store=store)
    prediction = api.load(api.attach(run, measured), store=store)
    api.plot(estimate, predictions=[prediction], axes=Figure().subplots())
    print(prediction.values["contrast"], prediction.values["contrast_se"])
```

## Simulation reference

### Families and result access

Use `rmtpy.api` for all eight entries in `api.EXPERIMENTS`. Each plan requires
an ensemble, sequence and measurement settings. The six contact experiments
take `contacts` and `multipliers`. Specify `coordinate="raw"` at measurement.

| Experiment | Fields | Additional inputs |
| --- | --- | --- |
| `spectra` | `energies` | Select the clock and window when estimating power |
| `states` | `energies`, `populations` | `initial`, `times` |
| `widths` | `energies`, `intensity` | `states`, `channels`, `totals` |
| `resonances` | `poles` | Select an opening for a histogram or delay |
| `transmission` | `amplitudes` | `energies`, optional `pairs` and `columns` |
| `correlations` | `amplitudes` | Ordered `pairs`, `gaps` and their `units` |
| `enhancement` | `amplitudes` | Directed channel pairs in `directions` |
| `delays` | `packed` | Physical `energies` |

### Coupling sweeps

A multiplier $`m`$ replaces $`W`$ by $`mW`$, so squared-coupling terms
scale as $`m^2`$. Strengths share each draw. The saved rows retain their
dependence for paired analysis. This example estimates proper delays.

```python
import numpy as np

from rmtpy import api
from rmtpy.ensembles import GOE

source = GOE(num_majoranas=8, max_spectral_polynomial_degree=0, seed=11)
spec = api.plan(
    source,
    "delays",
    sequence=source.sequence,
    measurements=dict(
        fields=("packed",),
        coordinate="raw",
        contacts=np.eye(source.dimension, 2),
        energies=[0.0],
        multipliers=(0.1, 1.0, 10.0),
    ),
)
sample = api.sample(spec, indices=range(1, 17), workers=1)
run = api.save(sample, store="outputs/delays")
histogram = api.estimate(
    run,
    statistic=dict(kind="delays", observable="proper", edges=np.geomspace(0.001, 1000, 161)),
    uncertainty="delete_draw",
)
print(histogram.values["mean"])
```

### Delay histograms and overlays

`edges` specifies positive increasing bin boundaries. Bins include their
lower edge. The final bin also includes its upper edge. The mean includes
retained underflow and overflow. Wider bins can be evaluated on the saved run.

Each figure has a linear-density upper panel and logarithmic-density lower
panel sharing a logarithmic time axis. Both show the same bins and reference
curves. Solid markers show the sample means. Dashed markers show the
proper-delay or adjusted-time reference. `scale` sets the time unit on the plot.
Unfolded markers undergo the same finite-interval transformation as samples, with valid
realization-dependent references averaged for variate fits. The reference PDF
is resolved up to its support edges and is not extended into the measured tails.
`ylim` and `log_ylim` set upper- and lower-panel density limits in density units.

Pass `overlay={"store": str(store), "estimates": ids}` to `api.plot`.
Select complete powers from one matching run for the requested coordinates.
A positive part of each curve must overlap the displayed delay range.
The overlay uses separate logarithmic right axes.

### Transmission predictions

Supply the measurement energies and any zero-gap correlation quadruples.
The opening index selects a strength for prediction. Individual channel
transmissions and the all-channel Weisskopf sum share the physical opening.

The deterministic prediction uses a covariance operator for the Hamiltonian
and the actual opening matrix. For SYK and Poisson it uses a
covariance–density closure. In the notation of the physical framework,
its equations are

```math
M=\left[(E+i0-\lambda)I+\frac{i}{2}WW^\dagger-\mathcal C[M]\right]^{-1},
\qquad m=\frac{\operatorname{Tr}M}{D}=G_0(\zeta),
```

```math
\lambda=\zeta-\frac1m-\sigma^2m,\qquad
\overline S=I-iW^\dagger MW,\qquad T_a^{\mathrm{th}}=1-|\overline S_{aa}|^2.
```

For SYK, $`\mathcal C[X]=\overline{HXH}`$ is obtained from the Majorana
monomials, $`\sigma^2=D^{-1}\overline{\operatorname{Tr}H^2}`$, and
$`G_0(z)=\int\rho_0(x)/(z-x)\,\mathrm dx`$ is the transform of the
reference weight. The Poisson closure uses the diagonal covariance
$`\mathcal C[X]_{ii}=E_0^2[\operatorname{Tr}X+\kappa X_{ii}]/[3(D+\kappa)]`$,
with $`\kappa=2`$ for a GOE eigenvector basis and $`\kappa=1`$ otherwise.
In particular, the GSE option uses this same complex-basis closure; it does
not supply a separate covariance incorporating its Kramers-pair structure.
Gaussian and BdG ensembles use a dedicated finite-opening
Gaussian approximation: the matrix equation above with $`\lambda=0`$,
without the additional constraint $`m=G_0(\zeta)`$. This allows the mean
resolvent to respond to a finite fraction of open channels. An optional
low-level `reference_model="semicircle-optical"` supplies the optical comparison.
These predictions use the physical Hamiltonian and coupling matrix without
fitting the measured transmissions. Each is an approximation whose finite-size
and edge errors must be assessed against
Monte Carlo data. A small nonlinear residual establishes numerical convergence
of the closure, rather than its physical accuracy.

Internally, energies and openings are scaled by $`E_0`$. The SYK reference
transform is evaluated by a continued fraction, whose depth is refined; the
Poisson transform is evaluated analytically. The nonlinear solves use
Newton–Krylov iteration with at most 180 iterations per attempt. Accepted
solutions must satisfy a residual below `1e-9` and the retarded condition.
Regularization refinement checks successive amplitudes and transmissions
against absolute `1e-8` and relative `1e-6` tolerances. The Gaussian backend
also has a damped fixed-point fallback. Failure to meet these numerical
criteria raises an error; the tolerances do not bound model error.

The solver reuses suitable neighboring-energy solutions and retries its original
initialization if a continued solution fails or violates the retarded condition.
Clifford block problems with at most 128 complex matrix entries (excluding the
auxiliary scalar) precompute covariance and channel-contraction maps; larger
block problems apply these maps without storing a dense operator. Starting
guesses have a separate 8 MiB storage budget. Each prediction saves its grid,
model identifier, mean scattering amplitudes, backend, and convergence
diagnostics. Loading and plotting use these saved values. Attach a prediction to the appropriate numerical parent.

Transmission theory uses the actual contact matrix in both modes. The
symmetry-preserving GOE/GSE opening uses the existing Clifford block solver in
the Hamiltonian's working basis, retaining partner coherences. Canonical
contacts retain their particle-number or diagonal Fock optimizations. For
$`N_m=16,N_f=2`$ the symmetry-preserving opening uses 64 blocks of size two; it
has 257 complex unknowns including the auxiliary scalar, versus six for the
uniform canonical-sector calculation. This increases theory cost, particularly
for larger systems and full energy grids. Scattering correlations reuse a single
midpoint transmission prediction per coupling strength.

Transmission figures show Monte Carlo points with one-standard-error bars.
The theory label identifies the backend: “Self-consistent approx.,”
“Finite-opening Gaussian approx.,” or “Semicircle optical theory.”
Weisskopf figures show the dimensionless sum on a logarithmic vertical axis. Use
`api.compare_transmission` with explicit parent and comparison IDs.

### Correlation theory and enhancement scans

Use `units="energy"` for physical gaps, `"spacing"` for local level spacings
or `"width"` for separations scaled by the predicted escape width. The last
choice requires a verified placement before sampling.
The center defaults to zero. For width units, with local
spacing $`d(E)`$, the physical separation is
$`\varepsilon=x\Gamma_{\mathrm W}(E)`$ where
$`\Gamma_{\mathrm W}/d=\sum_cT_c/(2\pi)`$. Each coupling therefore has its
own physical probes $`E\pm\varepsilon/2`$. Reaction calculations share the
union of these probes and each coupling uses its own route through that union.
Both measurement and theory probes must remain inside the spectral support;
zero or unrepresentable Weisskopf widths are rejected.

These are stationary local bulk comparisons. Density and optical amplitudes
must vary little across the probes; being inside the spectral support alone
does not establish locality. All scales and references use the midpoint, never
a separate transmission prediction at each shifted energy. `loss=gamma`
adds $`i\gamma d/(4\pi)`$ to the probes. The horizontal Weisskopf escape
width excludes this absorption contribution.

Saved archives retain unscaled correlations and sufficient statistics, Weisskopf
grids, theoretical transmission and escape-width references, physical separations,
and quadrature diagnostics. There is no theoretical-intercept normalization or
normalization-reference selection.

Save GOE/GUE comparisons separately. Inspect quadrature diagnostics
alongside the prediction. See [scattering accuracy](docs/scattering_accuracy.md).

Theoretical inputs include all-channel transmissions and complex mean
scattering amplitudes predicted for the given ensemble and opening. GOE/GUE
kernels provide comparisons. The GOE kernel follows [Verbaarschot, Weidenmüller, and Zirnbauer](https://doi.org/10.1016/0370-1573(85)90070-5);
the GOE/GUE and absorption conventions are given by
[Savin, Fyodorov, and Sommers](https://arxiv.org/abs/nlin/0506040).
A symmetry label alone does not establish their accuracy for a finite structured Hamiltonian
with arbitrary contacts. Numerical integration diagnostics are saved
separately from Monte Carlo errors. The low-level
`model.correlations(epsilon_over_d, correlation_indices, **options)` returns
`CorrelationGridResult` values of shape `(components, separations)` and
matching diagnostics. Inspect the recorded axes for indexed results.

For enhancement, supply at least two channels and an explicit strength scan.
The form-factor enhancement comparison follows
[Sokolov and Zhirov](https://arxiv.org/abs/1411.6211). Its applicability to a
finite SYK system needs separate assessment.

### CDO spectral references

With `reference=None`, `law="measured"` uses the vector solve from each
state row. `law="analytical"` requests a distinct model prediction.
An independent run or a partial overlap requires a loaded `reference` from
the same store and an explicit `reference_id` in the model. Shared keys must
identify the same state observations. `law="fixed"` conditions on a chosen
calibration. It omits reference uncertainty.

Specify `tile` to bound the time workspace. `evolution="native"` uses the
solver precision for multiplication. `"mixed"` switches the multiplication
between single and double precision. Phases use binary64 energies. State
rows retain the measured grid only. Use a new run for a different seed
label or evolution grid.

### Measured transmission

This example saves the parent before computing a transmission estimate.
The first estimator is corrected and the second is the plug-in estimate.

```python
from tempfile import TemporaryDirectory

import numpy as np

from rmtpy import api
from rmtpy.ensembles import GOE

source = GOE(num_majoranas=8, seed=17)
transmission_plan = api.plan(
    source, "transmission", sequence=source.sequence,
    measurements=dict(fields=("amplitudes",), coordinate="raw",
                      contacts=np.eye(source.dimension, 2),
                      multipliers=(1.0,), energies=(-0.5, 0.5)),
)
with TemporaryDirectory() as store:
    run = api.save(api.sample(transmission_plan, indices=range(1, 9), workers=1), store=store)
    measured = api.estimate(run, statistic=dict(kind="transmission"), uncertainty="delete_draw")
    estimate_id = api.attach(run, measured)
    transmission = api.load(estimate_id, store=store)
    print(transmission.values["T"][0], transmission.values["T_se"][0])
```

## Statistical uncertainty

### Finite-sample corrections for scattering observables

New scattering, transmission, and elastic-enhancement runs use corrected
estimates in their primary result fields and plots. Inspect the estimator axis for the matching plug-in values. Affected archives from older
versions must be regenerated; there is no automatic conversion.

Connected scattering correlations already use the unbiased sample covariance,
with denominator $`R-1`$. Their estimator is unchanged. Measured transmission
now uses

```math
\widehat T_a=1-|\overline S_{aa}|^2+
\frac{1}{R(R-1)}\sum_r|S_{aa,r}-\overline S_{aa}|^2.
```

Here $`\overline S_{aa}=R^{-1}\sum_r S_{aa,r}`$ is the sample mean.
This is exactly unbiased for independent realizations and requires at least
two draws. The correction also enters total transmissions, dimensionless
Weisskopf estimates, and the measured horizontal coordinates of enhancement
plots. Corrected transmissions are not clipped: a finite-sample estimate can
exceed one. `transmission_coefficients_plugin`, `total_transmission_plugin`,
and `weisskopf_estimate_plugin` retain the previous clipped estimates wherever
the corresponding primary quantity is stored.

The Gaussian cross-section contraction is evaluated using distinct-realization
products (order-two and order-four U-statistics). Its target includes nonzero
amplitude means and anomalous correlations. Both `gaussian_cross_section` and
`non_gaussian_residual` are exactly unbiased for their population targets,
for independent, identically distributed samples with the required finite
moments, without assuming Gaussian amplitudes, and require at least four draws.
For amplitudes $`X=S_{ab}(E-\epsilon/2)`$ and
$`Y=S_{ab}(E+\epsilon/2)`$, the contraction target is
$`|\mathbb E[XY^*]|^2+|\mathbb E[XY]|^2-2|\mathbb EX|^2|\mathbb EY|^2`$.
The residual subtracts this from
$`\operatorname{cov}(|X|^2,|Y|^2)`$. Their
`*_plugin` counterparts retain the previous estimates. The residual need not
be positive, and a corrected Gaussian contraction can also be negative in a
finite sample. Residual errors recompute this correction inside every
delete-group replicate; they require at least three occupied groups and at
least four retained draws in every replicate.

`enhancement_factor` is the weighted group-jackknife estimate of the ratio of
elastic to inelastic variances. `enhancement_factor_plugin` retains the
original ratio, and `enhancement_bias_estimate` is the original ratio minus
the corrected estimate. This removes the leading bias in the regular
large-sample regime; it is not an exactly unbiased ratio estimator. The
corrected factor and its approximate pseudovalue standard error require three
occupied groups, at least two retained draws per replicate, and finite ratios
with positive inelastic denominators in the full sample and every replicate.
Otherwise they are `NaN`, while the original ratio remains available when
defined. Negative corrected factors are displayed without clipping.

These corrections use pooled realization moments. Aggregation recomputes the
estimates after merging accumulators, including between-worker mean changes;
it does not average worker estimates. Archives store a
`statistics_method_identifier`, also recorded in the manifest's
`execution.statistics_methods`, to identify the convention and reject
incompatible contributions. Deterministic theoretical curves receive no
Monte Carlo correction. The corrections do not resolve possible finite-size
effects or discrepancies with universal theoretical references.

### Standard errors

The independent sampling unit is the Hamiltonian realization. Levels, channels,
probe energies, and coupling strengths obtained from one draw are correlated
measurements. The form-factor, scattering, pole-width, and Wigner-delay
uncertainty summaries group contributions by realization. Delay histogram
means use whole-realization deletions, including accepted tails.

For indexed power use `ordinary_se` and `connected_se` from whole-draw
deletions. The pole calculation retains its own window delta method.
The conditional mean-width curve uses widths represented by occupied histogram bins and groups their
curve uses widths represented by occupied histogram bins and groups their
contributions by realization. Transmission errors propagate the joint
covariance of the real and imaginary mean amplitude; Weisskopf errors also
retain covariance between channels.
Transmission and Weisskopf errors remain guarded, first-order delta-method
approximations for the corrected estimates. They are not exact finite-sample
errors, and remain unavailable near a noise-dominated zero mean amplitude.

| Quantity | Standard-error property |
| --- | --- |
| Closed spectral powers | `ordinary_se` and `connected_se` |
| Pole powers | `form_factor_standard_error` and `connected_form_factor_standard_error` |
| Conditional mean width | `conditional_average_vertical_values_standard_error` |
| Pole-width PDF | `histogram_standard_error` |
| Mean Wigner delay from poles | `standard_error` |
| Channel transmission | `transmission_coefficients_standard_error` |
| Dimensionless Weisskopf estimate | `weisskopf_estimate_standard_error` |

Each error array follows its curve's grid. `NaN` marks unavailable estimates.
Ordinary form-factor errors require at least two realizations; connected
errors require at least three. A conditional mean-width error requires
contributions from at least two realizations in the energy bin. Transmission
and Weisskopf errors can be undefined when the first-order propagation is
unsuitable, including when the mean amplitude is dominated by sampling noise.

Bands and error bars represent one **pointwise** Monte Carlo standard error.
They quantify sampling uncertainty, excluding bias from finite dimension,
unfolding choices, histogram truncation, and approximate reference theories.
Errors at different coordinates can be correlated. A logarithmic axis draws
a band only when both endpoints are positive; missing errors suppress the
band or bar while retaining the measurement.

Use `np.isfinite` when processing errors. Families with uncertainty rendering
accept `show_uncertainty=False` in their plot methods and corresponding run
helpers; custom plot objects also accept
`uncertainty_band_alpha`. For a saved indexed spectrum use the numerical
arrays directly or draw the estimates with `api.plot`.

```python
from rmtpy.ensembles import Poisson

source = Poisson(num_majoranas=4, seed=123, eigvec_ensemble_flag="GSE")
levels = api.plan(source, "spectra", sequence=source.sequence,
                  measurements=dict(fields=("energies",), coordinate="raw"))
request = dict(kind="power", times=[0., 0.3, 1.], window=None)
with TemporaryDirectory() as store:
    run = api.save(api.sample(levels, indices=range(1, 9), workers=1), store=store)
    result = api.estimate(run, statistic=request, uncertainty="delete_draw")
    print(result.ordinary_se)
```

## Saved runs and plotting

### Archives and naming

Indexed runs, estimates and predictions use immutable manifests and
numerical arrays under `objects/<id>/`. Keep the referenced parent objects
together. `api.load(id, store=store)` verifies the dependencies. An export
with `selection="values_and_errors"` is a summary table.

Each numerical parent records its physical inputs, indexed draws, fingerprints,
precision and statuses. Estimates and predictions have their own IDs.
Keep the store and ID together. Historical NPZ files are outside this workflow.

### Plot controls and conventions

Pass an estimate, its compatible predictions and a Matplotlib axis to
`api.plot`. Save the figure separately. The following display conventions
describe individual diagnostic views. Check the labels on the selected view.

Plot titles identify the sampled ensemble, for example
$`H \sim \mathrm{SYK}^{+}_{4}(16)`$ or
$`S \sim \Phi[\mathrm{SYK}^{+}_{4}(16); 28, 0.00]`$.
The signs denote even/odd parity; the compound arguments after the semicolon
are the actual open-channel count and coupling alpha. A plot spanning
couplings uses $`\lambda`$ in the alpha argument. Only disabled
symmetry-preserving contacts carry an SPC-off annotation. Monte Carlo legend
entries give the accumulated number of realizations, and overlines denote
ensemble averages.

Scattering-correlation figures display
$`\Lambda\operatorname{Re}C_{ab;cd}(\varepsilon)`$ and
$`-\Lambda\operatorname{Im}C_{ab;cd}(\varepsilon)`$ against
$`\varepsilon/\Gamma_{\mathrm W}`$. Cross-section autocorrelations and
non-Gaussian residuals display $`\Lambda^2 C_\sigma(\varepsilon)`$ and
$`\Lambda^2\delta_4(\varepsilon)`$. The same factors apply to measurements,
reference curves, and Monte Carlo error bars, without changing saved values.
There are no intercept ratios or Ericson curves in these figures. GOE/GUE
cross-section references retain their Gaussian-approximation labels; residuals
retain a blue dashed zero line labeled "Gaussian reference". Center energy
remains in the title and is omitted from the correlation argument labels.
An exactly zero center energy is written as $`E=0`$; nonzero energies retain
their usual decimal formatting.

The horizontal range is `[0,5.5]` with major ticks `0.0,1.0,...,5.0`.
Ordinary vertical axes start at `-0.1`, with major ticks starting at `0.0`.
The upper limit is 1.10 times the highest finite displayed curve, Monte Carlo
point, or upper endpoint of a visible error bar; it defaults to `0.1` when no
positive finite value exists. Negative tails do not increase the upper limit.
Neat ticks are selected independently and cannot enlarge the limits. Values
below the lower limit may be clipped. When both completed GOE/GUE curves remain
within `±0.001` across the entire theory grid in displayed channel-scaled units,
the figure instead uses fixed limits `[-1.2,1.2]` and ticks
`-1.0,-0.5,0.0,0.5,1.0`. Both reference curves must be finite throughout;
classification uses the displayed part and does not depend on Monte Carlo
values. All residual figures also use these fixed limits. Pending-theory
amplitude and cross-section figures use ordinary axes. Explicit axis overrides
remain available. Axis sizing is silent; minor ticks and additional padding
are off.

Zero-separation correlations in **transmission simulations** retain their
$`\Lambda\operatorname{Re}C`$ / $`\Lambda\operatorname{Im}C`$ convention and
their existing automatic axes. These changes do not affect other simulations.

Closed-state partial- and total-width PDFs use widths divided by their
observed mean and the corresponding dimensionless density. Pole-width PDFs
use the local Weisskopf normalization described above.
Base-ten logarithmic axes display unity as $`10^{0}`$.
Raw spectral and resonance PDFs start at dimensionless vertical limits
(0.0, 3.25) and expand for taller peaks; explicit limits take precedence.
Transmission plots use the fixed vertical range (0.0, 1.25), with major ticks
from 0.0 to 1.2 in steps of 0.2. Positive-only Wigner delay, linear Weisskopf,
and enhancement plots start at zero; negative central estimates retain signed
views. Uncertainty tails do not move a positive-only baseline below zero.

Form-factor ordinates use the range $`D^{-2.2}`$ to $`D^{0.2}`$, with major
ticks at $`D^{-2}`$, $`D^{-1}`$, and 1. Spacing plots display the normalized
range 0 to 2.5. Pole-width plots display $`\Gamma/\Gamma_{\mathrm W}`$
on linear axes, with a default visible range 0 to 5; plotting limits do
not change saved bins or normalization.

Axes generally leave at least 5% padding beyond outer major ticks, measured in
display coordinates. A nonnegative ordinate starting at zero retains that
boundary, clipping negative uncertainty tails in the figure only. Explicit
limits take precedence. Standalone drawing helpers can declare this behavior
with `nonnegative=True`. Partial-width and complex-width logarithms use base
ten. Form-factor axes and delay time axes use base $`D`$; the lower
delay-density panel uses base ten. Entropy uses natural logarithms and is
measured in nats.

### CDO discrepancy plots

Choose `quantity="contrast"` for the observed survival minus the calibrated
prediction, `"distance"` for the mean population distance, `"hs"` or `"kl"`
for absolute losses, or `"hs_excess"` and `"kl_excess"` for the respective
empirical excesses. Pointwise errors refit the calibration and empirical
baseline on matched deletions. They are descriptive at cusps or boundaries.

## Independent predictions and pooling

Reopen the numerical parent by ID and attach a comparison. If the calculation
fails, the measured rows remain available for a retry. This example uses the
transmission plan above.

```python
with TemporaryDirectory() as store:
    parent_id = api.save(api.sample(transmission_plan, indices=[1, 2, 3], workers=1), store=store).id
    parent = api.load(parent_id, store=store)
    model = dict(law="self_consistent", opening=0)
    comparison = api.predict(parent, model=model, reference=None)
    prediction_id = api.attach(parent, comparison)
    assert api.load(prediction_id, store=store).parent_id == parent_id
```

### Pooling disjoint runs

Continue the spectral sequence above and combine the disjoint rows before estimating.

```python
with TemporaryDirectory() as store:
    first = api.save(api.sample(levels, indices=[1, 2], workers=1), store=store)
    tail = api.continue_sequence(first, sequence=levels.sequence, count=3)
    pooled = api.save(api.pool([first, tail]), store=store)
    print(api.estimate(pooled, statistic=request, uncertainty="delete_draw").connected)
```

To add an independent sequence, sample the same measurement with a distinct
seed or stream. Pooling checks the measurement and rejects duplicate draws.

## Slurm jobs

The top-level `slurm` package validates a scientific configuration locally
and generates a batch script. Independent workers draw Hamiltonians, save
their rows, and a coordinator verifies and merges the results.
This four-task spectral job divides eight draws evenly across the workers.

```bash
python -m slurm \
  --simulation spectra \
  --ensemble "{'name': 'SYK', 'q': 4, 'N': 16, 'seed': 123}" \
  --realizs 8 \
  --directory outputs/slurm_tutorial \
  --job-name syk_smoke \
  --output syk_smoke.slurm \
  --nodes 1 \
  --tasks-per-node 4 \
  --cpus-per-task 2 \
  --time 01:00:00 \
  --no-plot

bash -n syk_smoke.slurm
sbatch syk_smoke.slurm
```

Generic resource defaults are one node, one task, one CPU per task, a
one-hour limit, and cyclic distribution. Set partition, memory, environment,
and CPU binding for the cluster. `--no-plot` avoids the TeX requirement on
compute nodes.

### Cluster configuration

Copy [slurm/profile.example.toml](slurm/profile.example.toml) to a private
`.rmtpy-slurm.toml` and supply site-specific modules, environment setup,
queue limits, and memory settings. Select it with `--profile-file` or:

```bash
export RMTPY_SLURM_PROFILE_FILE=.rmtpy-slurm.toml
python -m slurm --help
```

Command-line settings override profile values, which override generic
defaults. Help lists module, conda, CPU-binding, and NUMA controls. Generation
creates the log directory and requires `--force` to replace an existing script.
Notification addresses are supplied at submission time:

```bash
export RMTPY_SLURM_MAIL_USER=user@example.com
sbatch --mail-user="$RMTPY_SLURM_MAIL_USER" \
  --mail-type=BEGIN,END,FAIL syk_smoke.slurm
```

### Scientific configuration and worker execution

Mappings accept JSON or Python-literal syntax. Ensemble aliases are `N`
for `num_majoranas`, `J` for `interaction_strength`, `max_degree` for
`max_spectral_polynomial_degree`, and `parity` for `is_even_parity`.

Use the experiment names in [Families and result access](#families-and-result-access)
for `--simulation`. For `spectra` the measurement is fixed and `--simulation-args`
takes the power settings, including `times` for plotting. For the other seven
experiments supply the corresponding measurement dictionary. Use a `histogram`
for width or delay plots and `power` for a resonance power plot.

Supply an explicit master seed and a total through `--realizs` or a list of
global indices through `--indices`. A `--prefix` run ID in `--directory` with
`--realizs` selects just the next draws. Pool the saved tail with the prefix
for the full sample. Workers receive balanced slices of sorted indices.
Empty ranks return a receipt. Attach optional predictions separately.

Submit from the repository root: the generated script changes to
`$SLURM_SUBMIT_DIR` and imports the source packages there. Any selected conda
environment must be activatable in the batch shell.

The batch script prepares a workspace, launches workers with `srun`, waits
for completion, and merges their saved observations. Temporary worker data live
under `<directory>/.rmtpy-slurm/$SLURM_JOB_ID`; they are removed after the
combined run and requested figures succeed, and retained on failure.

## Numerical limits

Dense diagonalization costs $`O(D^3)`$, while $`D=2^{N_m/2-1}`$ grows
exponentially. Sparse fermion operators and channel matrices reduce the cost
of construction, but the Hamiltonians used for diagonalization remain dense.
SYK also stores $`D`$ entries and their matrix indices for each of
$`\binom{N_m}{q}`$ monomials, giving $`O(D\binom{N_m}{q})`$ storage. Constructor
limits are broad bounds; an accepted configuration may still exceed a
machine's available memory.

Indexed spectra retain every level. State runs also retain a population for
each draw, basis label and time. Summary families stream one draw at a time.
Memory nevertheless grows with the selected grids, observables, channels,
and coupling strengths. The Weisskopf covariance summary grows quadratically
with channel count.
Numba's first call includes compilation time, which should be separated from
steady-state timing.

Closed-system and pole eigensolvers check LAPACK status and reject
nonfinite results. The reaction-matrix streams form
$`(E-E_n)^{-1}`$ without a real-axis regulator, so an exactly coincident
probe and closed level can produce nonfinite values even when the physical
scattering limit exists. Near-pole conditioning and eigensolver residuals
therefore warrant separate checks in demanding calculations. Resonance
statistics clip negative widths within a dtype-dependent roundoff tolerance
to zero and reject larger negative widths.

Histogram supports are fixed and half-open. Inspect the relevant coverage
counters and normalization before interpreting a truncated distribution.
Closed level and spacing histograms normalize over eligible values by default.
Use `conditional=True` to normalize over captured values. Closed-state width
PDFs normalize over captured counts.
Coefficient histograms retain underflow and overflow for additive aggregation.
Delay histograms retain tails and separate unresolved entries.

For fixed scientific inputs, the seed, stream and global index determine
the draw independently of worker allocation. NumPy, SciPy, Numba, and BLAS/LAPACK versions can affect
bitwise results. Begin with a small dimension, modest realization count,
and polynomial degree zero; inspect density fits, supports, and theory
diagnostics before increasing the calculation.

## Source overview

```text
rmtpy/
├── ensembles/       # Gaussian, BdG, Poisson, and SYK Hamiltonians
├── compounds/       # channel construction and open-system streams
├── families/        # measurements and family statistics
├── api.py           # indexed operations
├── store.py         # verified runs and attachments
├── scattering.py    # deterministic scattering-correlation kernels
├── density.py       # reference and fitted densities, CDFs, interpolation
├── fermions.py      # sparse Majorana and complex-fermion algebra
├── polynomials.py   # Chebyshev, Legendre, and q-Hermite systems
├── universal.py     # spacing, width, form-factor, and CDO references
├── grids.py         # numerical supports and grids
├── conversion.py    # structured physical-source conversion
├── serialization.py # physical input encoding
├── naming.py        # paths and physical labels
└── validators.py    # numerical input validation

slurm/               # batch generation, workers, and aggregation
tests/               # numerical and workflow checks
assets/readme/       # retained figures shown above
```

The [tests](tests/) cover numerical
identities, reference comparisons, persistence, plotting, and aggregation.
The [scientific validation note](docs/scientific_validation.md) gives the
derivations, section-by-section evidence, reproduction command, and limits of
the recorded local validation. Its machine-readable results include source
hashes and the tested software environment.

## License

RMTPy is available under the [MIT License](LICENSE).
Copyright © 2025 Joshua Leeman.
