# Physical framework

[README](../README.md) · [Closed observables](Closed.md) · [Widths and poles](Widths.md) · [Channels](Channels.md)

Here $D$ is the Hilbert space dimension in one parity sector, $R$ the nominal spectral radius in energy units and $n$ the retained Hamiltonian count. For Gaussian, BdG and Poisson models $R=N_m J$. For SYK the reference density supplies the radius. The zero of physical energy fixes the origin for count maps.

## SYK and reference ensembles

The SYK Hamiltonian couples every set of $q$ distinct Majorana modes through
an independent Gaussian interaction. For $q=4$, RMTPy uses

$$
H=\sum_{i<j<k<l}J_{ijkl}\chi_i\chi_j\chi_k\chi_l,
\qquad \{\chi_i,\chi_j\}=2\delta_{ij},
\qquad
\mathbb E[J_{ijkl}]=0,\quad
\mathbb E[J_{ijkl}^2]=\frac{3!J^2}{N_m^3}.
$$

Here $N_m$ is the number of Majorana modes and $J$ is
`interaction_strength`. The supported even-$q$ models use coupling variance
$(q-1)!J^2/N_m^{q-1}$. The matrix builder multiplies the monomials by $i$
when $q\bmod4=2$, ensuring Hermiticity. Even-$q$ interactions preserve
fermion parity. Calculations use one parity sector of dimension

$$
D=2^{N_m/2-1}.
$$

At fixed interaction order, SYK has $\binom{N_m}{q}$ random couplings,
growing polynomially with $N_m$ while its Hilbert space grows exponentially.
This produces a structured many-body Hamiltonian. Its spectral
statistics can nevertheless approach random-matrix predictions over suitable
energy and time scales. Comparing different observables and unfolding choices
helps locate that regime and identify departures from it.

The Gaussian orthogonal, unitary, and symplectic ensembles (GOE, GUE, GSE)
provide reference Hamiltonians with Dyson indices $\beta=1,2,4$.
Bogoliubov–de Gennes classes C and D impose particle-hole symmetry. The Poisson
ensemble combines independent level positions with a selectable random
eigenvector basis. Its GSE option repeats each position twice. This allows
uncorrelated positions to be studied with different channel projections and
degeneracy conventions. RMTPy labels its Poisson spectral reference by $\beta=0$.

For SYK, the implemented reference class depends on $q$ and $N_m$.
The $q=4$, $N_m=24$ configuration has GOE symmetry.
GSE spectra have a declared twofold eigenvalue degeneracy, which enters the
spacing and form-factor conventions. The symmetry of an open system also
depends on its channel states. A channel construction can break an
antiunitary symmetry of the closed Hamiltonian.

## Channels, poles, and scattering

Let $W$ be the $D\times C$ matrix coupling the internal Hilbert space to
$C$ channels. Its entries have units of the square root of energy. The
channel amplitudes are energy independent, and the effective Hamiltonian is

$$
H_{\mathrm{eff}}=H-\frac{i}{2}WW^\dagger,
\qquad
\mathcal E_n=e_n-\frac{i}{2}\Gamma_n.
$$

The poles $\mathcal E_n$ give resonance centers $e_n$ and decay widths
$\Gamma_n\geq0$. We use $\hbar=1$, so for positive width $\Gamma_n^{-1}$ is the
probability-decay time of a resonance. The anti-Hermitian term couples internal
states through their common decay channels. Increasing the opening can
therefore reorganize both resonance positions and widths, including the
formation of broad and long-lived resonance groups.

At probe energy $E$, the reaction matrix and scattering matrix are

$$
\mathsf K(E)=\frac12W^\dagger(E-H)^{-1}W,
\qquad
S(E)=[I+i\mathsf K(E)]^{-1}[I-i\mathsf K(E)]
    =I-iW^\dagger(E-H_{\mathrm{eff}})^{-1}W.
$$

These identities hold where the indicated inverses exist. A failed closed expression can coexist with a direct open solve. Keep a limit separate from either route. In these equations $W$ includes any selected amplitude multiplier. For the [measurement interface](Channels.md), pass the unscaled columns and multipliers separately.

## Ensemble catalogue

The short aliases and full class names are both exported by `rmtpy.ensembles`.
All concrete ensembles use `num_majoranas` to set $D=2^{N_m/2-1}$, including
those constructed directly as random matrices.

| Alias | Class | Construction | Spectral reference | Weight and polynomials |
| --- | --- | --- | --- | --- |
| `GOE` | `GaussianOrthogonalEnsemble` | Real symmetric Gaussian matrix | $\beta=1$ | Semicircle. Chebyshev-$U$ |
| `GUE` | `GaussianUnitaryEnsemble` | Complex Hermitian Gaussian matrix | $\beta=2$ | Semicircle. Chebyshev-$U$ |
| `GSE` | `GaussianSymplecticEnsemble` | Self-dual Hermitian matrix with Kramers degeneracy | $\beta=4$ | Semicircle. Chebyshev-$U$ |
| `BdGC` | `BogoliubovDeGennesCEnsemble` | Particle-hole-symmetric block matrix | $\beta=2$ bulk reference | Semicircle. Chebyshev-$U$ |
| `BdGD` | `BogoliubovDeGennesDEnsemble` | Imaginary antisymmetric Hermitian matrix | $\beta=2$ bulk reference | Semicircle. Chebyshev-$U$ |
| `Poisson` | `PoissonEnsemble` | Independent uniform positions, repeated for GSE, and a random eigenvector basis | $\beta=0$ | Uniform. Legendre |
| `SYK` | `SachdevYeKitaevEnsemble` | Random even-$q$ Majorana interactions | Determined by $q,N_m$ | $q$-Hermite |

Constructors are keyword-only. Their common parameters appear below.

| Parameter | Meaning and default |
| --- | --- |
| `num_majoranas` | Required even integer from 4 to 32, subject to the SYK limits below |
| `interaction_strength` | Positive energy scale $J$, default 1 |
| `max_spectral_polynomial_degree` | Largest realization-density truncation, default 4. Zero disables variate unfolding |
| `dtype` | Numerical dtype, default `complex128`, with corresponding real and complex working types |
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
decomposed Majorana monomials imposes the limits below.

| $q$ | Maximum $N_m$ |
| ---: | ---: |
| 2 or 4 | 32 |
| 6 | 26 |
| 8 | 24 |
| 10 | 22 |

For `q=2`, the code uses Poisson spectral references. For higher `q`, it uses
GOE when `q % 4 == 0` and `num_majoranas % 8 == 0`, GSE when
`q % 4 == 0` and `num_majoranas % 8 == 4`, and GUE otherwise. These are the
implemented reference assignments. They do not imply that every finite
spectrum or observable follows the corresponding limiting law.

## Channel construction

The public compound classes are exported by `rmtpy.compounds`.

| Class | Closed source and channel states |
| --- | --- |
| `CompoundEnsemble` | Gaussian or BdG ensemble with basis-state contacts, Kramers-paired by default for GSE |
| `PoissonCompoundEnsemble` | Poisson spectrum with projections determined by its eigenvector ensemble, with paired contacts by default for its GSE option |
| `SYKCompoundEnsemble` | SYK Hamiltonian with parity-sector Fock-state contacts with optional symmetry adaptation |

Supply exactly one of these channel selectors.

- `num_free_complex_fermions=Nf` selects $C=\binom{N_m/2}{N_f}$ channels,
  with $0\leq N_f\leq N_m/2$.
- `num_open_channels=C` selects any integer $1\leq C\leq D$ directly.

The resolved count is always available as
`compound.num_open_channels`. `compound.num_free_complex_fermions` is `None`
in direct-count mode.

For Gaussian GSE and Poisson with a GSE eigenvector basis,
`symmetry_preserving_contacts=True` is the default. In the Hamiltonian's
block basis the channel states are ordered
$(|0\rangle,|D/2\rangle),(|1\rangle,|D/2+1\rangle),\ldots$.
Both selectors retain their specified channel count. Paired mode requires it
to be even and requires exactly equal amplitudes within each adjacent pair,
including paired zeros. Invalid inputs are rejected before sampling.
Set `symmetry_preserving_contacts=False` for contacts on the first $C$
basis coordinates, allowing odd counts and independent amplitudes in
intentional symmetry-breaking studies. The option does not change Gaussian
GOE/GUE, BdG, or Poisson/GOE/GUE basis contacts. Contact selection is
deterministic and consumes no random numbers.

Before symmetry adaptation, the SYK fermion-number selector includes every state
with exactly $N_f$ occupied complex modes, and its parity must match the
Hamiltonian sector. Direct-count selection orders states by particle number and
then lexicographically by occupied-mode indices within that sector. Even parity
begins with the vacuum and then pairs. Odd parity begins with single-particle
states and then triples. Selection can end within a particle-number group. The
two selectors can therefore produce different contacts at the same channel
count.

`SYKCompoundEnsemble` defaults to `symmetry_preserving_contacts=True`.
For GOE-class SYK it forms orthonormal real combinations of canonical states
and their antiunitary partners. Complementary seeds use independent real and
imaginary combinations, including at half filling. For GSE-class SYK it forms
adjacent Kramers pairs. The channel count must be even and strengths within
each pair must agree. In this mode $N_f$ selects the seed sector. The
contacts can combine different occupation sectors. Construction is
deterministic and does not consume random numbers.

Set `symmetry_preserving_contacts=False` to retain distinct canonical Fock
contacts. This permits odd GSE channel counts and independent strengths, but
can break the closed Hamiltonian's antiunitary symmetry. Other SYK classes
use canonical states under either setting. Hamiltonian and channel matrices
share a basis, with `conjugated_coupling_matrix` equal to the coupling adjoint.
Width-reference availability checks the relevant opening symmetry.
These checks do not establish the applicability of the reference distribution
to a particular finite system. An explicit opt-out can still give a
symmetry-preserving opening, for example a fully open, uniformly coupled GSE.

`couplings` supplies the amplitudes $v_a$. Use either a positive finite scalar
for every channel or a finite nonnegative real sequence of length $C$.
The constructor copies sequences. The default is $v_a=\sqrt{R}$.
A useful dimensionless strength label is

$$
\alpha=\log_{10}\left(\frac{C^{-1}\sum_a v_a^2}{R}\right).
$$

It labels the opening amplitude relative to the spectral scale. Transmission
is calculated separately from the scattering matrix.

## Density, unfolding, and level spacings

A raw spacing contains both the local density variation and fluctuations about
that density. Unfolding removes a chosen smooth profile. If $F(E)$ is its
normalized cumulative density, RMTPy maps energies to

$$
x=D[F(E)-F(0)],\qquad \frac{\mathrm dx}{\mathrm dE}=D\rho(E).
$$

For a smooth positive density, the local spacing is then of order one, with
physical zero fixing the origin. The derivative identity describes the
continuous map. Numerical CDF interpolation approximates it.
The choice of density determines which fluctuations remain in the result.

| Analysis | Density used | Interpretation |
| --- | --- | --- |
| Raw | Original energy coordinates | Includes the global density profile and its fluctuations |
| Weight-unfolded | A fixed reference density for the ensemble | Removes the common profile while retaining fluctuations between realizations |
| Variate-unfolded | A polynomial density fitted to each realization | Also removes the smooth modes represented by the fitted polynomial terms |

The reference weight $\rho_0$ is a semicircle for Gaussian and BdG
ensembles, uniform for Poisson, and $q$-Hermite for SYK. The latter is an
approximate finite-$N_m$ spectral density, as derived by
[García-García and Verbaarschot](https://arxiv.org/abs/1701.06593).
[Higher-order moment corrections](https://arxiv.org/abs/1801.02696) delimit
its exactness. For realization
$r$, the fitted density is

$$
\rho_{L,r}(E)=\rho_0(E)\sum_{n=0}^{L}c_n^{(r)}\widehat P_n(E/R),
\qquad
c_n^{(r)}=\frac1D\sum_{j=1}^{D}\widehat P_n(E_{rj}/R).
$$

The polynomial systems are normalized to their theoretical reference weights,
and $c_0=1$. The SYK weight evaluates a 100-factor truncation of the
$q$-Hermite infinite product. Legendre functions include $\sqrt{2n+1}$. Odd coefficients retain asymmetry. Inspect the support of each fit. A failed map can exclude a draw from a mapped statistic while its raw spectrum remains meaningful.

Nearest-neighbor spacings probe correlations on the scale of one level
separation. Wigner–Dyson references exhibit level repulsion, whereas the
Poisson reference has finite density at zero spacing. RMTPy accounts for
the declared eigenvalue degeneracy when forming spacings. For doublets,
`distinct_gaps` uses adjacent block centers. `state_spacings` divides the
gap by two and counts it twice. Inspect block splittings before interpreting
those spacings. Use edges in the selected coordinate for closed histograms.
The Wigner surmises
are reference approximations to bulk spacing laws. Particle-hole symmetry
and spectral edges introduce additional structure.
The classical ensemble framework and bulk two-level correlations originate in
[Dyson's three-ensemble theory](https://doi.org/10.1063/1.1703773) and
[correlation-function calculation](https://doi.org/10.1063/1.1703775).

## Which density predicts a delay?

For a lossless system away from singular points, the pole sum gives the channel-averaged Wigner delay at physical energy $E$,

$$
\tau_{\rm Wig}(E)=\frac{\operatorname{Tr} Q(E)}{C}
=\frac{1}{C}\sum_{j:\Gamma_j>0}
\frac{\Gamma_j}{(E-e_j)^2+\Gamma_j^2/4}.
$$

A pole with zero width makes no scattering contribution to this sum. Compare a directly evaluated delay with a pole calculation only at supported points of the same preparation. A value on an energy grid is a point measurement. Quadrature over a coarse grid can miss a narrow resonance. The model $2\pi D\rho_0(E)/C$ uses the **closed** unit-integral density. It is the reference Heisenberg time divided by the channel count. The open-system spectrum can have a different density.

## Choosing a feasible example

Dense diagonalization costs order $D^3$ even when sparse operators simplify the construction. For SYK the decomposed monomials carry order $D\binom{N_m}{q}$ entries and indices. A constructor limit is no guarantee of available memory. Start small and inspect support, conditioning, density fits and phase diagnostics before increasing the count, time grid or dimension. Separate first-call compilation from [steady-state timings](Evidence.md#timing-evidence). Indexed generation preserves draw identity across worker allocations. Library versions and precision can still affect numerical results.

In a configured checkout, follow `rmtpy/api.py` to `plans.py` and `draws.py` for physical inputs, the family modules for measurements, grid modules for reductions and `ensemble_store.py` for compact publication. `sampling.py` and `store.py` handle the separate retained-row path. The local scientific validation and scattering accuracy notes describe particular calculations in their own editions.

## Reading older illustrations

The earlier spacing, pole, delay and transmission figures were labeled even-parity SYK with $q=4$ and $N_m=24$, hence $D=2048$. The open labels used $N_f=2$, hence $C=66$. Their labels alone cannot establish the exact channel preparation, seeds or draw counts. Interpret the spacing overlay with its original normalization, and check whether a width axis means a log width or a width divided by local spacing. A shared horizontal time axis for a delay density and a form factor does not equate the vertical quantities. Treat those figures as historical illustrations. The [state walkthrough](../README.md#a-change-on-the-same-hamiltonian) produces a new figure linked to its saved summaries.
