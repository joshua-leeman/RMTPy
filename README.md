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
coefficients retain asymmetry. `max_spectral_polynomial_degree=M` calculates
every truncation from 1 through $`M`$ on the same spectra. Degree zero produces
raw and weight-unfolded results only. Increasing the degree removes additional
smooth fluctuations and can change long-range correlations. Agreement with a
reference after unfolding must therefore be interpreted together with the chosen
density fit.

`DensityModel` evaluates PDFs, CDFs, and polynomials. Both reference and fitted
CDFs use trapezoidal integration on a default 1000-point grid extending to
$`\pm1.2E_0`$, followed by PCHIP interpolation with extrapolation. These CDFs
are not renormalized to impose an exact unit endpoint mass. A truncated density
can become negative; the implementation integrates the supplied expansion
without enforcing positivity or monotonicity of the resulting map. Inspect
fitted densities when increasing the degree. Coefficient histograms retain
`average_coefficient` over all observations, including coefficients outside
their displayed support; those means determine the fitted density drawn over the
raw histogram.

Nearest-neighbor spacings probe correlations on the scale of one level
separation. Wigner–Dyson references exhibit level repulsion, whereas the
Poisson reference has finite density at zero spacing. RMTPy accounts for
the declared eigenvalue degeneracy when forming spacings. For a declared
doublet it discards within-pair gaps, divides each inter-pair gap by two, and
counts it twice. Pairing is taken from sorted level order, without testing
whether the degeneracy survives. Raw spacing plots divide by the nominal
global spacing $`2E_0/D`$; unfolded plots use unit spacing. The Wigner surmises
are reference approximations to bulk spacing laws; particle-hole symmetry
and spectral edges introduce additional structure.
The classical ensemble framework and bulk two-level correlations originate in
[Dyson's three-ensemble theory](https://doi.org/10.1063/1.1703773) and
[correlation-function calculation](https://doi.org/10.1063/1.1703775).

### Spectral form factors

The spectral form factor resolves correlations in time. With declared
level degeneracy $`g`$, RMTPy defines

```math
Z_r(t)=\frac{1}{D\sqrt g}\sum_{j=1}^{D}e^{-iE_{rj}t/g},
\qquad
K(t)=\frac1R\sum_{r=1}^{R}|Z_r(t)|^2.
```

For unfolded results, $`E_{rj}`$ is replaced by $`x_{rj}`$.
The coherent mean amplitude contains the Fourier transform of the smooth
density. Subtracting it isolates fluctuations about that mean:

```math
K_{\mathrm c}(t)=\frac{1}{R-1}\sum_{r=1}^{R}|Z_r(t)-\overline Z(t)|^2,
\qquad
\overline Z(t)=\frac1R\sum_{r=1}^{R}Z_r(t).
```

This is the unbiased sample variance for $`R>1`$; a one-realization run
reports zero for the connected curve. The degeneracy convention gives a
reference long-time plateau of $`1/D`$ when the assumed multiplets remain
intact. Plots also retain $`|Z_1(t)|^2`$ to show fluctuations in one draw.
The connected rise toward the plateau probes spectral rigidity over a range
of separations, complementing the nearest-neighbor statistic.

A Gaussian window restricts the calculation to a central spectral region.
For unfolded levels, `gaussian_window_width_fraction=f` sets $`w=fD`$,
with default $`f=0.2`$. Define

```math
a_w(x)=e^{-x^2/(2w^2)},\qquad
B_r(t)=\sum_j a_w(x_{rj})e^{-ix_{rj}t/g},\qquad
\overline A_2=\frac1R\sum_{r,j}a_w(x_{rj})^2.
```

The windowed curves are

```math
K_w(t)=\frac{R^{-1}\sum_r|B_r(t)|^2}{Dg\overline A_2},
\qquad
K_{\mathrm c,w}(t)=
\frac{\sum_r|B_r(t)-\overline B(t)|^2}{(R-1)Dg\overline A_2}.
```

The normalization uses the ensemble-averaged squared window weight, so
fluctuations in the weight contributed by individual spectra remain present.
A numerically empty window requires a larger width. Unfolded buffers expose
both ordinary and `gaussian_windowed_form_factors`; raw buffers contain the
ordinary result. For intact multiplets, the distinct-level coordinate is
$`y=x/g`$, so its Gaussian window has width $`w/g`$. The connected bulk
reference assumes translation-invariant correlations in $`y`$. Integrating
the product of two windows over their center coordinate multiplies the
separation correlator at separation $`r`$ by
$`\exp[-g^2r^2/(4w^2)]`$. Fourier transformation therefore convolves its
unwindowed time dependence:

```math
K_{\mathrm c,w}^{\mathrm{bulk}}(t)=\frac1{\sqrt\pi}
\int_{-\infty}^{\infty}e^{-u^2}
K_{\mathrm c}^{\mathrm{bulk}}(t-gu/w)\,\mathrm du.
```

The degeneracy affects the convolution width as well as the measured phases.
GOE, GUE, and GSE references use piecewise adaptive quadrature, split at the
bulk-curve boundaries and the GSE logarithmic singularities. The Gaussian
integration interval is $`[-12,12]`$. Convergence is checked on $`DK`$ with
absolute tolerance `1e-11` and relative tolerance `1e-9`; failure raises an
error. Poisson's constant connected reference is returned analytically.
This convolution is a stationary bulk approximation. Density fitting, finite
spectral extent, broken multiplets, and window normalization fluctuations
still affect comparison with a finite ensemble.

At the data level, `FormFactorsData` and the analytical reference functions
accept an absolute `gaussian_window_width` in the measured $`x`$ coordinate.
The stored time-grid scale is $`s=j_{1,1}/E_0`$ for raw data and $`s=2\pi`$
for unfolded data; $`j_{1,1}`$ is the first positive zero of $`J_1`$.
Raw figures display `times / (num_majoranas * scale)`, with $`t_0=N_ms`$;
unfolded figures display `times / scale`. These display conventions do not
change the phase time $`t/g`$ in the calculation. Raw delay and CDO figures
use the same $`t_0`$ convention.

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

Time-delay simulations also report a transmission-rescaled quantity called
the **collision time** in the API:

```math
\tau_j^{\mathrm{coll}}=
\frac{\tau_j}{\sum_a |u_{aj}|^2T_a^{\mathrm{th}}}.
```

The denominator uses deterministic theoretical transmissions and the delay
mode's channel weights. For equal coupling amplitudes, the implementation
instead divides every delay by the arithmetic mean of the theoretical
transmissions and avoids computing delay eigenvectors. This agrees with the
mode-resolved expression when all channel transmissions coincide; equal
amplitudes alone need not ensure that equivalence for arbitrary contacts.
The plotted reference scales are $`t_H/C`$ for proper delays and
$`t_{\mathrm W}`$ for collision times.

Delay unfolding uses a finite-interval energy map. For an inverse-time
interval $`\Delta`$ centered at $`E`$,

```math
\mathcal U_E(\Delta)=D\left[F(E+\Delta/2)-F(E-\Delta/2)\right],
\qquad \widetilde\tau=\frac{1}{\mathcal U_E(1/\tau)}.
```

Locally, $`\widetilde\tau\simeq d(E)\tau`$. Finite positive delays and
finite positive transformed intervals contribute to unfolded histograms.
Collision times are formed before this transformation and have raw and
weight-unfolded outputs; proper delays also have variate-unfolded outputs.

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

`CDOEstimateSimulation` evolves a chosen basis state under each closed Hamiltonian:

```math
|\psi_r(t)\rangle=e^{-iH_rt/g}|i_0\rangle,
\qquad
\overline{\varrho}(t)=\overline{|\psi_r(t)\rangle\langle\psi_r(t)|}.
```

The stored time coordinate follows the form-factor convention: physical
evolution time is $`t/g`$. Unfolded evolution substitutes the mapped levels
while retaining the eigenvectors. The simulation records mean basis
populations $`p_i(t)`$, selected mean coherences,
and survival probability $`p_{i_0}(t)`$. The calculation tests how much of
the average evolution is captured by a density-operator estimate based on
spectral correlations. Its reference states have the depolarizing form

```math
\sigma(t)=[1-a(t)]|i_0\rangle\langle i_0|+\frac{a(t)}{D}I,
```

where $`a(t)`$ is obtained from the ordinary, unwindowed spectral form factor
and a symmetry-dependent eigenvector average. For the measured spectral
reference, the implemented parameter is $`a=A_\beta(1-gK)`$, with
$`A_\beta=D^2/[(D-1)(D+2/\beta)]`$ for $`\beta=1,2`$ and
$`A_4=D^2/[(D+1)(D+1/2)]`$. The Poisson branch sets $`a=0`$ as an
experimental placeholder, irrespective of its selected eigenvector ensemble.
Runs use a frozen spectral reference.
Applying these eigenvector averages to finite SYK is a model assumption that
the measured populations and coherences can test.

The saved `purity` and `von_neumann_entropy` are computed as
$`\sum_i p_i^2`$ and $`-\sum_i p_i\ln p_i`$. They describe the diagonal
mean-state representation used by this estimator. Selected coherences are
stored separately and are not included in those formulas. Identifying them
with full mean-state purity and entropy requires the ensemble mean to be
diagonal in the chosen basis. Each realization remains pure under unitary
evolution, so these quantities characterize mixing under ensemble averaging.

Likewise, `mean_state_trace_distance` is
$`\tfrac12\sum_i|p_i-\sigma_{ii}|`$, comparing the mean populations with
the measured-form-factor estimate. It differs from the average distance
between individual evolved states and an estimate. The other diagnostics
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

The empirical curve in the HS/KL figures uses $`q=p`$; GOE/GUE/GSE comparison
curves use populations derived from their analytic, unwindowed form factors.
The measured-form-factor estimate introduced above instead defines the saved
`mean_state_trace_distance` diagnostic. Vanishing reference populations can
produce infinite relative-entropy losses when $`p_i>0`$.
Poisson and GSE CDO channel formulas are marked experimental in the plots.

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
  python=3.14 numpy scipy numba attrs cattrs matplotlib
conda activate rmtpy-env
```

NumPy and SciPy provide arrays, sparse operators, special functions, and
BLAS/LAPACK routines. Numba compiles numerical kernels; `attrs` and `cattrs`
provide validated records and conversion. Matplotlib generates the figures.
Run Python from the repository root so the source packages are importable.

Plotting uses LaTeX with `amsmath`, `amssymb`, and Latin Modern Roman.
Install a TeX distribution with these components before calling `plot()`
or a run helper with `plot=True`. Numerical execution and saving do not
require TeX. Public classes are imported from `rmtpy.ensembles`,
`rmtpy.compounds`, and `rmtpy.simulations`; the top-level package has no
convenience imports.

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

Compounds provide `effective_hamiltonian_stream()`, `resonances_stream()`,
`resonance_real_parts_stream()`, and `partial_widths_stream()`. Energy-dependent
methods include `reaction_matrix_stream()`, `reaction_matrix_pair_stream()`,
`scattering_matrix_stream()`, `wigner_smith_matrix_stream()`, and
`time_delays_stream()`.

## Working examples

### A closed spectrum and an open compound

This small SYK system has eight levels in its even-parity sector and six
channels formed from states with two complex fermions:

```python
import numpy as np

from rmtpy.compounds import SYKCompoundEnsemble
from rmtpy.ensembles import SYK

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
poles = next(compound.resonances_stream(indices=(2,))).copy()
centers, widths = poles.real, -2 * poles.imag

delays, paired_levels = next(
    compound.time_delays_stream(indices=(3,), energies=np.array([0.0]))
)
delays, paired_levels = delays.copy(), paired_levels.copy()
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

The following calculation produces raw and weight-unfolded spectral
statistics, including Gaussian-windowed form factors:

```python
from pathlib import Path

from rmtpy.ensembles import SYK
from rmtpy.simulations import SpectralStatisticsSimulation

simulation = SpectralStatisticsSimulation(
    ensemble=SYK(
        q=4, num_majoranas=8, is_even_parity=True,
        max_spectral_polynomial_degree=0, seed=7,
    ),
    realizs=64,
)
simulation.execute()

levels = simulation.raw_buffers.levels
print(levels.bins[:5], levels.histogram[:5])
windowed = simulation.wgt_unfolded_buffers.gaussian_windowed_form_factors
print(windowed.form_factor[:5])

run_dir = simulation.save(Path("outputs"))
simulation.plot(run_dir)  # Requires the TeX installation described above.
restored = SpectralStatisticsSimulation.load(run_dir)
print(restored.raw_buffers.levels.histogram[:5])
```

`execute()` fills the simulation in place and returns `None`. `save()`
returns the exact run directory. Loading restores the finalized data and
indexed draw records. The equivalent function interface exports
`run_spectral_statistics_simulation`, `load_spectral_statistics_simulation`,
and `plot_spectral_statistics_simulation`. Run helpers execute and save,
return the completed simulation, and default to `plot=False`.

To compare fitted-density truncations, set
`max_spectral_polynomial_degree=2` and inspect
`simulation.var_unfolded_buffers`, whose `polynomial_degree` values are 1
and 2. `gaussian_window_width_fraction` controls the window for every unfolded
view; `simulation.gaussian_window_width` reports its absolute width $`fD`$.

## Simulation reference

### Families and result access

All classes below are exported by `rmtpy.simulations`. Every standalone
family has matching `run_*_simulation`, `load_*_simulation`, and
`plot_*_simulation` helpers.

| Simulation | Required scientific inputs | Main products |
| --- | --- | --- |
| `SpectralStatisticsSimulation` | `ensemble`, `realizs` | Density coefficients, levels, spacings, ordinary and windowed form factors |
| `ResonanceStatisticsSimulation` | `compound`, `realizs` | Pole centers, widths, complex histogram, center form factors, Wigner delay and its correlations |
| `PartialWidthsStatisticsSimulation` | `compound`, `width_indices`, `realizs` | Mean-scaled partial and total closed-state widths |
| `TimeDelayStatisticsSimulation` | `compound`, `energies`, `realizs` | Proper-delay and collision-time histograms across a coupling sweep |
| `TransmissionCoefficientsSimulation` | `compound`, `channel_indices`, `correlation_indices`, `realizs` | Channel transmissions, all-channel Weisskopf estimate, zero-separation correlations |
| `ScatteringCorrelationsSimulation` | `compound`, `correlation_indices`, `epsilon_over_gamma_w`, `realizs` | Complex correlations and cross-section fluctuation diagnostics, with optional absorption |
| `ElasticEnhancementFactorSimulation` | `compound`, `realizs` | Connected-variance ratios at $`E=0`$ across an opening scan |
| `CDOEstimateSimulation` | `ensemble`, `spectral_reference`, `realizs` | Mean populations and selected coherences, survival, state estimates, and loss comparisons |

A partial-width selector `(state, channel)` chooses $`\gamma_{na}`$;
`(state,)` chooses $`\gamma_n`$. Selectors must be unique and in range.
Spectral and resonance families expose `raw_buffers`,
`wgt_unfolded_buffers`, and tuples of `var_unfolded_buffers`. CDO holds one
archive per analysis in `raw_data`, `wgt_unfolded_data`, and
`var_unfolded_data`. Elastic enhancement holds its complete scan in `data`.
The three scattering sweep families use the result mapping described next.

### Coupling sweeps

Transmission, scattering correlations, and time-delay simulations accept
`coupling_multipliers`, defaulting to `(0.1, 1.0, 10.0)`. A multiplier $`m`$
replaces $`W`$ by $`mW`$, so squared-coupling terms scale as $`m^2`$.
The baseline `compound.couplings` remains the input profile. Supply a positive
finite scalar or a nonempty one-dimensional collection of distinct positive
finite values; `(1.0,)` requests a single strength.

Each strength receives all `realizs` draws. Within a realization, the strengths
share the closed Hamiltonian, eigensystem, and baseline reaction matrices.
Their statistical errors are consequently correlated. Strengths are processed
sequentially through a reusable channel-space workspace; accumulators grow
with the number of strengths, while individual realizations are discarded.

`simulation.results` is a read-only mapping keyed by multiplier, in input
order. Its values expose:

| Family | Fields of `simulation.results[m]` |
| --- | --- |
| Transmission | `transmission_data`, `weisskopf_data`, `correlation_data` |
| Scattering correlations | `data` |
| Time delay | `raw_buffers`, `wgt_unfolded_buffers`, `var_unfolded_buffers`, `raw_collision_buffers`, `wgt_unfolded_collision_buffers` |

For example:

```python
from rmtpy.compounds import CompoundEnsemble
from rmtpy.ensembles import GOE
from rmtpy.simulations import TimeDelayStatisticsSimulation

simulation = TimeDelayStatisticsSimulation(
    compound=CompoundEnsemble(
        ensemble=GOE(num_majoranas=8, max_spectral_polynomial_degree=0, seed=11),
        num_open_channels=2,
    ),
    energies=[0.0],
    realizs=16,
    coupling_multipliers=(0.1, 1.0, 10.0),
    raw_log_delay_range=(-3.0, 3.0),
    unfolded_log_delay_range=(-4.0, 2.0),
    delay_num_bins=160,
)
simulation.execute()
histogram = simulation.results[0.1].raw_buffers.time_delays[0]
print(histogram.mean_time_delay)
```

Execution metadata separates sampling and reference calculations. Transmission
and scattering-correlation runs record `monte_carlo_seconds`,
`transmission_theory_seconds_by_multiplier`, and `theory_seconds_by_multiplier`.
Time-delay runs record `monte_carlo_seconds` and `weisskopf_theory_seconds`.

### Delay histograms and overlays

`energies` is copied into a contiguous, read-only `float64` array. Scalar or
one-dimensional input must be finite, nonempty, and free of duplicates.
The logarithmic histogram ranges are bounds on $`\log_D(\tau/s)`$, where
$`s`$ is the histogram's saved `scale`:

| Parameter | Default | Bin scale $`s`$ |
| --- | --- | --- |
| `raw_log_delay_range` | `(-0.5, 1.5)` | $`j_{1,1}/E_0`$, where $`j_{1,1}`$ is the first positive zero of $`J_1`$ |
| `unfolded_log_delay_range` | `(-1.5, 0.5)` | $`2\pi`$ in unfolded units |
| `delay_num_bins` | `100` | Number of logarithmically spaced bins |

The PDF is normalized by all samples, so its integral over the saved bins
is the captured probability. `sample_count`, `underflow`, `overflow`, and
`rejected_count` retain the missing fractions, including invalid unfolded
samples. Bins include their lower edge and exclude their upper edge.
`mean_time_delay` averages all accepted samples, including those outside the
bin range. Tail counters retain mass, but resolving tail structure requires
rerunning with a wider range.

Each figure has a linear-density upper panel and logarithmic-density lower
panel sharing a logarithmic time axis. Both show the same bins and reference
curves. Solid markers show the sample means; dashed markers show the
proper-delay or collision-time reference. Raw density ordinates and numerical
marker labels use $`t_0=N_m s`$; unfolded labels use $`t_0=s=2\pi`$.
Unfolded markers undergo the same finite-interval transformation as samples, with valid
realization-dependent references averaged for variate fits. The reference PDF
is resolved up to its support edges and is not extended into the measured tails.
`ylim` and `log_ylim` set upper- and lower-panel density limits in density units.

Pass `spectral_statistics_directory` to the plotting helper or a run helper
with `plot=True` to overlay matching spectral form factors. The ensemble
configuration and analysis must match; seed and realization count may differ.
The saved time ranges must overlap, and curves are never extrapolated.
Form factors use separate logarithmic right axes in both panels.

### Transmission predictions

Transmission and zero-separation correlations are sampled at **27 equally
spaced physical energies** across the ensemble density's plotting range.
A separate **401-point grid** resolves the theoretical transmission and
Weisskopf curves. `channel_indices` selects which individual transmissions
are saved; every open channel enters the scattering calculation and the
Weisskopf sum. Correlation quadruples select $`C_{ab;cd}(0;E)`$ on the same
measurement grid.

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
diagnostics. Loading and plotting use these saved values. Aggregation requires
matching saved transmission references and reuses them.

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
Weisskopf figures show the dimensionless sum on a logarithmic vertical axis. An optional
`resonance_statistics_manifest` imports a compatible raw resonance histogram
and its saved normalization reference; exact matching theory nodes are reused.

### Correlation theory and enhancement scans

`ScatteringCorrelationsSimulation` takes a strictly increasing
`epsilon_over_gamma_w` grid starting at zero within `[0, 5.5]`.
`theory_epsilon_over_gamma_w` is an independent grid covering the measurements;
it defaults to 101 uniformly spaced base points with 50 additional points
concentrated in the first 10% of the interval, for 151 total. The scattering
notebooks use the same refined theory grid over `[0, 5.5]`, alongside 42
uniformly spaced measurement points. Explicit theory grids are used unchanged.

For each coupling multiplier, theoretical transmissions are prepared at the
single `center_energy` before any sampling, even with `compute_theory=False`.
The center defaults to the midpoint of the spectral support. With its local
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
a separate transmission prediction at each shifted energy. `absorption=gamma`
adds $`i\gamma d/(4\pi)`$ to the probes. The horizontal Weisskopf escape
width excludes this absorption contribution.

Saved archives retain unscaled correlations and sufficient statistics, Weisskopf
grids, theoretical transmission and escape-width references, physical separations,
and quadrature diagnostics. There is no theoretical-intercept normalization or
normalization-reference selection.

Full GOE/GUE integrations can be deferred and completed later. Pending-theory
runs can render Monte Carlo-only figures; completing theory adds both comparison
curves. Existing quadrature controls remain: `theory_inner_order=64`,
`theory_atol=1e-7`, `theory_rtol=1e-6`, and automatic inner refinement by default.
Zero is an ordinary theory-grid point; there are no separate zero-separation
normalization integrations. Integration diagnostics remain separate from Monte
Carlo errors; see [scattering accuracy](docs/scattering_accuracy.md).

`jackknife_blocks=16` sets the block count for fluctuation diagnostics.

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
matching diagnostics. Simulation correlation arrays use the same component-first
organization; `results[m].data.mean_s` contains all midpoint channel means.

Elastic enhancement uses a separate scan and one `data` object. It requires
at least two channels and defaults to `channel_pairs=((0, 1),)`. The simulation
copies the coupling profile and normalizes its arithmetic mean to
$`\sqrt{E_0}`$ before applying its multipliers. The default scan has **25
logarithmically spaced multipliers from 0.1 to 10**, including 1.
`theory_coupling_multipliers` supplies an independent dense theory grid;
`ericson_t` controls the approximation's total-transmission grid.

Enhancement is evaluated at zero energy without absorption. Coupling figures
compare with full zero-separation GOE/GUE correlation ratios. Both transmission
figures use $`\Lambda^{-1}\sum_c T_c(0;\lambda)`$, the channel average at zero
energy as the coupling multiplier varies. Horizontal standard errors use the
same normalization; stored statistics and `ericson_t` remain total transmissions.
The full correlation curve retains coupling order, including branches with
similar transmissions at different opening strengths. The separate Ericson
comparison is restricted to $`\alpha\leq0`$;
its GSE substitution is provisional. The form-factor enhancement comparison
follows [Sokolov and Zhirov](https://arxiv.org/abs/1411.6211); it does not
establish finite-SYK universality. The default enhancement tolerances are
`theory_atol=1e-9` and `theory_rtol=1e-8`, with inner order 64.

New runs precompute additional theory for the padded horizontal views, with and
without uncertainty bars, in `elastic_enhancement_factor/plot_theory.npz`.
Plotting fixes those limits before drawing the extended curves. Transmission
limits are trimmed at the profile's reachable maximum; the full correlation
ratio uses a small positive numerical endpoint when a margin reaches zero,
where both variances vanish. The Ericson reference includes zero. The auxiliary
archive also retains integration errors, accuracy diagnostics, and messages.
Saved figures require no further theory evaluation. Existing archives without
this file continue using their original saved support. For direct
`ElasticEnhancementFactorPlot` use, pass the simulation's `plot_references`;
custom horizontal limits must be within the precomputed support.

### CDO spectral references

`CDOEstimateSimulation` requires a completed spectral reference through
`spectral_reference`, as a reference object or saved-run path. The reference
is checked for compatible configuration, unfoldings, and time grids and is
frozen for the calculation. Its ordinary form factor is converted to the
CDO normalization, including the declared degeneracy. `initial_state_index`
defaults to zero; `coherence_indices` selects mean off-diagonal entries.

Form factors and CDO use 3,072 time points by default. Their time ranges are
unchanged. A new CDO run needs a spectral reference on the same grid; saved
6,144-point references do not match the new default.

`CDOEstimateSimulation` and `run_cdo_estimate_simulation` accept
`evolution_dtype="complex64"` (the default) or `"complex128"`, including the
equivalent NumPy dtypes. Each realization's eigenvectors are converted once
for CDO evolution and reused across unfoldings. Real eigensystems use the
corresponding `float32` or `float64` arithmetic. Weighted phases and evolved
amplitudes use that evolution precision; times and phase calculations remain
double precision. Populations, moments, batch statistics, and other real
accumulators remain `float64`, and coherence accumulators remain `complex128`.
The ensemble setting still controls Hamiltonian and diagonalization precision
(normally `complex128`). Use `evolution_dtype="complex128"` for double-precision
evolution.
The setting is saved in CDO manifests and must match when aggregating runs.
Older CDO manifests without `evolution_dtype` are unsupported; no archive
migration is performed.

CDO population arrays are usually the largest persistent contribution.
Its survival and analytic-reference
curves have uncertainty estimates; purity, entropy, and mean-state trace
distance have no standard-error bands. The empirical loss baselines remain
`1 - purity` and entropy.

### Execution lifecycle and direct accumulation

Each simulation instance permits one execution attempt:

```text
NEW ──► RUNNING ──► COMPLETE
              └──► FAILED
```

Completion and failure are terminal. Saving and plotting require a complete
simulation; plotting also requires its saved NPZ files. Iteration exposes a
standalone simulation's `Data` objects in storage order; they are finalized
after successful execution. Run helpers default to saving under `outputs/` with
plotting disabled.

For direct use of a data class, adding contributions invalidates derived
statistics; call `compute_statistics()` after accumulation. Execution and
aggregation finalize automatically. For example:

```python
import numpy as np

from rmtpy.simulations.transmission_coefficients.transmission_coefficients import (
    TransmissionCoefficientsData,
)

transmission = TransmissionCoefficientsData.create(
    energies=np.array([-0.5, 0.5]), channel_index=0,
)
for amplitude in (0.4 + 0.1j, 0.5 + 0.2j, 0.6 + 0.25j):
    transmission.add_scattering_diagonal(np.full(2, amplitude))
transmission.compute_statistics()
print(transmission.transmission_coefficients)
print(transmission.transmission_coefficients_standard_error)
```

This accumulator computes measured statistics. Its optional `theory_energies`
argument defaults to the measurement grid; accumulation alone does not solve
the transmission model. Realization fields use the abbreviation `realiz`,
including `single_realiz_form_factor`, `realiz_feature_mean`,
`realiz_cross_products`, and `occupied_realiz_counts`; the draw count is
`realizs`.

## Statistical uncertainty

### Finite-sample corrections for scattering observables

New scattering, transmission, and elastic-enhancement runs use corrected
estimates in their primary result fields and plots. The previous estimates
remain available in matching `*_plugin` fields. Affected archives from older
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
uncertainty summaries group contributions by realization. The errors printed
with delay-histogram means are an exception: they divide the sample standard
deviation of all accepted individual delays by the square root of their count.
They do not account for correlations among delay modes from the same
Hamiltonian, and should not be interpreted as realization-based Monte Carlo
standard errors.

Ordinary form-factor errors are the sample standard deviation of
$`|Z_r(t)|^2`$ divided by $`\sqrt R`$. Connected form factors use a
realization jackknife. Windowed form factors use a delta method that includes
fluctuations in the measured window normalization. The conditional mean-width
curve uses widths represented by occupied histogram bins and groups their
contributions by realization. Transmission errors propagate the joint
covariance of the real and imaginary mean amplitude; Weisskopf errors also
retain covariance between channels.
Transmission and Weisskopf errors remain guarded, first-order delta-method
approximations for the corrected estimates. They are not exact finite-sample
errors, and remain unavailable near a noise-dominated zero mean amplitude.

| Quantity | Standard-error property |
| --- | --- |
| Ordinary form factor | `form_factor_standard_error` |
| Connected form factor | `connected_form_factor_standard_error` |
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
`uncertainty_band_alpha`. These controls change rendering only:

```python
from tempfile import TemporaryDirectory

import numpy as np

from rmtpy.ensembles import Poisson
from rmtpy.simulations import SpectralStatisticsSimulation

with TemporaryDirectory() as output_root:
    simulation = SpectralStatisticsSimulation(
        ensemble=Poisson(num_majoranas=4, max_spectral_polynomial_degree=0, seed=123),
        realizs=8,
    )
    simulation.execute()
    directory = simulation.save(output_root)
    restored = SpectralStatisticsSimulation.load(directory)
    errors = restored.raw_buffers.form_factors.form_factor_standard_error
    print(errors[np.isfinite(errors)][:5])
    restored.plot(directory, show_uncertainty=False)
```

## Saved runs and plotting

### Archives and naming

`save(root)` creates a path from the simulation family and physical parameters,
ending in a UTC timestamp. A spectral run has a structure such as:

```text
outputs/
└── spectral_statistics_simulation/
    └── SYK_4_even/Nm_8/J_p1/max_polydeg_0/realizs_64/
        └── gaussian_width_fraction_p0d2/
            └── <UTC timestamp>/
                ├── manifest.json
                ├── spectral_histogram/
                │   ├── spectral_histogram_data.npz
                │   └── spectral_histogram_plot.png
                └── spectral_form_factors_gaussian_windowed_weight_unfolded/
                    ├── spectral_form_factors_gaussian_windowed_weight_unfolded_data.npz
                    └── spectral_form_factors_gaussian_windowed_weight_unfolded_plot.png
```

SYK directory names such as `SYK_4_even` encode both the interaction order
`q` and parity, so there is no additional `q_4` directory. The complete
ensemble parameters, including `q`, are retained in the manifest.

PNGs are written by `plot()`. Result names identify their analysis:
`weight_unfolded`, `variate_unfolded_degree_2`, or
`gaussian_windowed_weight_unfolded`, for example. Compound paths identify
`Nf` or `Lambda` according to the channel selector. Equal couplings use an
`alpha_...` label; nonuniform profiles use a stable `couplingsID_...` hash.

Numeric path tokens use `p` for positive or zero, `n` for negative, and `d`
for the decimal point, with at most five decimal places: `p0`, `p1`, `n1`,
`p0d31623`. Integer counts and indices retain ordinary notation. Alpha values
within `1e-12` of zero are normalized to zero; an all-zero coupling vector
has `alpha_ninf`. Timestamps use `YYYYMMDDTHHMMSSffffffZ`. These abbreviated
labels do not reduce the precision of stored inputs or results.

A coupling sweep shares one manifest and timestamp directory. Strengths
occupy effective-alpha subfolders such as `alpha_n2`, `alpha_p0`, and
`alpha_p2`, containing ordinary observable names. For example:
`alpha_n2/scattering_correlations/scattering_correlations_data.npz`.
Rounded-label collisions receive stable `_ID_<id>` suffixes; strengths
with indistinguishable normalized alpha values are rejected.

Scattering-correlation paths also record center energy, absorption, and
inelastic selections. Complete measurement and theory grids, correlation
indices, and jackknife settings live in the manifest and archives.
Component plots are grouped under `indices_<a>_<b>_<c>_<d>`;
long index labels use a count and hash. Ericson comparison filenames end
in `_ericson_real_plot.png` or `_ericson_imag_plot.png`. Elastic enhancement
has its own simulation and archive.

The manifest records the class, constructor configuration, sequences,
draw indices and fingerprints, dtypes, completion state, and timestamp.
Each compressed NPZ contains the data-class identity, parameters,
accumulators, and computed statistics. Loading uses `allow_pickle=False`
and restores saved curves and errors without resampling. Current loaders
require the corresponding current data fields, sweep layout, and channel
model; incompatible older archives are not migrated automatically.

### Plot controls and conventions

`plot_<family>_simulation(directory=...)` loads a completed run and renders
its figures beside the NPZ files. Saving over an existing run is rejected.
Plotting also protects existing figures by default; helpers that expose
`overwrite=True` permit deliberate regeneration. Theory completion has its
own controlled replacement behavior, described below.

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
Unfolded delay/collision plots use $`\tau/\tau_0`$. Their mean legends
include the individual-delay error described under [standard errors](#standard-errors),
including accepted underflow/overflow samples. Computing it requires a saved
centered second moment; older delay/collision archives must be rerun.

Form-factor ordinates use the range $`D^{-2.2}`$ to $`D^{0.2}`$, with major
ticks at $`D^{-2}`$, $`D^{-1}`$, and 1. Spacing plots display the normalized
range 0 to 2.5. Pole-width plots display $`\Gamma/\Gamma_{\mathrm W}`$
on linear axes, with a default visible range 0 to 5; plotting limits do
not change saved bins or normalization. CDO purity and entropy figures
pair the observable with its departure from $`1/D`$ or $`\ln D`$.
Mean-survival filenames begin with `mean_survival_probability`.

Axes generally leave at least 5% padding beyond outer major ticks, measured in
display coordinates. A nonnegative ordinate starting at zero retains that
boundary, clipping negative uncertainty tails in the figure only. Explicit
limits take precedence. Standalone drawing helpers can declare this behavior
with `nonnegative=True`. Partial-width and complex-width logarithms use base
ten. Form-factor axes and delay time axes use base $`D`$; the lower
delay-density panel uses base ten. Entropy uses natural logarithms and is
measured in nats.

### CDO discrepancy plots

The HS and KL divergence figures use the losses defined under
[density-operator estimates](#ensemble-dynamics-and-density-operator-estimates).
Upper panels show $`L_{\mathrm{HS}}/(1-1/D)`$ or $`L_{\mathrm{KL}}/\ln D`$;
lower panels show $`D^2(L_{\mathrm{HS}}-B_{\mathrm{HS}})`$ or
$`D(L_{\mathrm{KL}}-H(p))`$. Standalone ratio plots divide the absolute
loss by its empirical baseline and report undefined zero-baseline ratios
as `NaN`. These scalings change presentation, not the underlying estimates.
When the full discrepancy range is at least ten times its late-time
range, the lower panel automatically zooms its linear y-axis. The late-time
interval starts at the logarithmic midpoint of the standard time range:
`scale * sqrt(dimension)` for raw data, or `scale / sqrt(dimension)` for
unfolded data, and extends to the plotted right edge. Custom horizontal limits
do not move this midpoint. Curve and displayed uncertainty-band values at an
unsampled midpoint are interpolated linearly in logarithmic time.
The lower limit is the interval's minimum minus 10% of its span, including
displayed uncertainty bands. The upper limit is 1.10 times the larger GOE/GUE
central curve value at the midpoint, excluding uncertainty. No zero lower
bound is imposed on the zoom. GSE-only plots and plots without usable GOE/GUE
midpoint values retain their existing Heisenberg-time zoom bounds.
Both panels retain the same time axis; an inset labeled "All times" preserves
the early peak and uses integer y-tick labels without plus signs or decimals.
Only the upper panel displays a legend; standalone excess plots retain theirs.
Small-system figures with comparable peak and tail ranges keep their
full-range presentation.

For direct plotting, `CDOEstimatePlot` in
`rmtpy.simulations.cdo_estimate.cdo_estimate.cdo_estimate_plot` accepts
`scaled_excess_view="auto"` (the default), `"full"` to retain the full-range
view, or `"late_time"` to request the zoom whenever usable late-time data exist.
This also applies to standalone `mode="scaled_excess"` figures. Explicit
`scaled_excess_ylim` in paired figures, or `ylim` in standalone figures, takes
precedence and disables the zoom. Insufficient or constant late-time data fall
back to the full-range view. Plotting from saved data needs no new realizations;
the zoom preserves finite-sample discrepancies and overlapping uncertainty bands.

## Theory completion and aggregation

### Completing deferred references

Correlation and enhancement integrations can be substantially more expensive
than accumulating Monte Carlo measurements. `compute_theory=False` allows
transmission, scattering-correlation, elastic-enhancement, and resonance
runs to save measurements while deferring their expensive correlation
references. Deterministic transmissions, mean scattering amplitudes, and
Weisskopf references needed during execution are still computed.

Resonance runs require the local Weisskopf reference before sampling because
it defines the saved pole-width normalization. Their `compute_theory` flag
controls Wigner-delay correlation references only. An adaptive reference
serves both width normalization and the complex-energy plot, and distributed
workers share it. Once sampling begins, that normalization is immutable.

For a saved run with pending theory:

```python
from rmtpy.simulations import compute_simulation_theory

completed = compute_simulation_theory("outputs/.../manifest.json")
```

The function fills the run's archives and refreshes its generated figures,
preserving measured statistics, unfolding fits, RNG records, and the original
timestamp. `replot=False` saves completed theory without rendering;
`force=True` recomputes the deferrable integrations while preserving completed
transmission and Weisskopf references. Otherwise, completed theory is reused.

`manifest.execution["theory_status"]` and `data.theory_computed` record
correlation availability separately from Monte Carlo completion.
`transmission_theory_status="complete"` records the required transmission
phase; mixed data also store `transmission_theory_computed=True`.
A completed numerical phase can still contain `NaN` predictions where the
model or evaluator has no valid result; inspect its diagnostics.

Calculation failures before persistence leave the saved measurements intact.
Completed archives are staged and replaced one file at a time; this is not
a transaction across the whole run directory. If rendering fails after
calculation, the theory remains saved for a later plotting retry. Completion
replaces only the run's generated figures, and an advisory lock prevents
concurrent completion of the same run. It can run locally or inside a
separately scheduled job.

### Pooling independent runs

Call the desired family's `aggregate(superfolder, compute_theory=None)`
method on a directory whose immediate children are named
`job_<integer>_outputs`. Each child must contain exactly one saved run of
that family. Scientific settings and dtypes must match. Seeds, streams and
realization counts may differ. Aggregation checks the numerical environment
within each sequence and rejects overlapping index ranges for that sequence.

```python
from rmtpy.simulations import SpectralStatisticsSimulation

aggregate = SpectralStatisticsSimulation.aggregate("syk_cluster_results")
directory = aggregate.save("syk_aggregated_outputs")
aggregate.plot(directory)
```

The returned simulation is complete. Its realization count is the sum of
worker counts, and its curves and errors are calculated from pooled counts,
moments, and covariance summaries. Between-worker mean differences enter
the uncertainty calculation. The manifest records contributing directories,
job indices, realization counts, completion times, and seeds.

For families with deferred theory, `compute_theory` can override the pooled
run's completion policy. Without an override, source policies must agree.
Compatible completed references can be reused; theoretical curves are never
averaged. Diagnostics depending on measurements use pooled statistics, and
width data must retain a compatible normalization reference.

## Slurm jobs

The top-level `slurm` package validates a scientific configuration locally
and generates a batch script. Independent workers draw Hamiltonians, save
their summaries, and a coordinator merges the results and plots once.
This four-task spectral job divides eight draws evenly across the workers.

```bash
python -m slurm \
  --simulation spectral-statistics \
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
Compound aliases are `Nf` for `num_free_complex_fermions` and `v` for
`couplings`; the appropriate compound class is inferred when `name` is
omitted. Compound simulations require exactly one channel selector, such
as `--compound "{'num_open_channels': 3}"`.

Supply family options through `--simulation-args`:

| `--simulation` | Required arguments and useful optional controls |
| --- | --- |
| `spectral-statistics` | No additional required inputs; optional `gaussian_window_width_fraction` |
| `resonance-statistics` | Optional window fraction, width support/bin count, center energy, separation grids, jackknife count, and theory controls |
| `partial-widths-statistics` | `width_indices`, e.g. `[[0, 0], [0]]` |
| `time-delay-statistics` | `energies`; optional sweep, delay ranges/bin count, and spectral overlay directory |
| `transmission-coefficients` | `channel_indices`, `correlation_indices`; optional sweep, theory controls, and resonance manifest |
| `scattering-correlations` | `correlation_indices`, `epsilon_over_gamma_w`; optional sweep, center energy, absorption, inelastic selections, grids, jackknife count, and theory controls |
| `elastic-enhancement-factor` | Optional channel pairs, coupling and theory scans, `ericson_t`, jackknife count, and theory controls |

The CLI supports these seven standalone families. CDO is a Python workflow. Local generation constructs
the scientific objects and checks their constructor inputs. Validations that
require lazily built matrices or numerical execution can still fail in a worker.
The ensemble requires an explicit master seed. The job specifies a total
through `--realizs` or a list of global indices through `--indices`. Workers
receive balanced slices of the sorted indices. Empty ranks return a receipt.

Each worker samples every requested coupling strength for its assigned draws.
Aggregation checks coverage and pools strengths separately. Resonance workers
share the prepared Weisskopf reference. Workers leave expensive correlation integrations
to the merge. The master `compute_theory` policy determines whether the merge
finishes them or leaves the combined run ready for a separate theory job.
For example, transmission arguments can include:

```text
{'channel_indices': [0], 'correlation_indices': [[0, 0, 0, 0]], 'compute_theory': False}
```

Submit from the repository root: the generated script changes to
`$SLURM_SUBMIT_DIR` and imports the source packages there. Any selected conda
environment must be activatable in the batch shell.

The batch script prepares a workspace, launches workers with `srun`, waits
for completion, and merges their saved summaries. Temporary worker data live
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

Streams process one realization at a time. Histogram counts, form-factor
moments, and uncertainty summaries avoid retaining all sampled spectra.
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
Ordinary level, spacing, and closed-state width PDFs normalize over captured
counts, so their integral does not reveal omitted mass.
Coefficient histograms retain underflow and overflow for additive aggregation;
delay histograms additionally distinguish rejected values and normalize by
all samples. A wider plot axis cannot recover samples omitted by the saved
histogram support.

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
├── simulations/     # measurements, uncertainty, persistence, and plots
├── scattering.py    # deterministic scattering-correlation kernels
├── density.py       # reference and fitted densities, CDFs, interpolation
├── fermions.py      # sparse Majorana and complex-fermion algebra
├── polynomials.py   # Chebyshev, Legendre, and q-Hermite systems
├── universal.py     # spacing, width, form-factor, delay, and CDO references
├── grids.py         # numerical supports and grids
├── conversion.py    # structured physical-source conversion
├── serialization.py # JSON and NumPy archive encoding
├── naming.py        # paths and physical labels
└── validators.py    # numerical input validation

slurm/               # batch generation, workers, and aggregation
tests/               # numerical and workflow checks
assets/readme/       # retained figures shown above
```

Simulation subpackages pair observable data with their plots. Shared
statistics, unfolding, and time-scale utilities support the family-specific
buffers. `base_simulation.py` manages execution and manifests;
`base_plot.py` manages rendering. The [tests](tests/) cover numerical
identities, reference comparisons, persistence, plotting, and aggregation.
The [scientific validation note](docs/scientific_validation.md) gives the
derivations, section-by-section evidence, reproduction command, and limits of
the recorded local validation. Its machine-readable results include source
hashes and the tested software environment.

## License

RMTPy is available under the [MIT License](LICENSE).
Copyright © 2025 Joshua Leeman.
