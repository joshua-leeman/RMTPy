# RMTPy

RMTPy is a Python library for numerical studies of Sachdev–Ye–Kitaev (SYK)
many-body Hamiltonians, classical random-matrix ensembles, and open quantum
systems. It generates closed Hamiltonians, couples them to decay channels, and
accumulates Monte Carlo statistics for spectra, scattering poles, decay widths,
proper delay times, and transmission coefficients.

A calculation has three main layers. An ensemble supplies one closed random
Hamiltonian realization. A compound couples open channels to that Hamiltonian. A
simulation repeats the calculation and combines the resulting measurements.

```text
closed system
    Ensemble ──► H ──► eigenvalues and eigenvectors
        │                       │
 + open channels                └──► densities, spacings, form factors
        │
        └──► CompoundEnsemble ──► H_eff, K(E), S(E), Q(E)
                                      │
                                      └──► poles, widths, delays, transmissions

physical source ──► Simulation ──► finalized Data ──► NPZ + manifest + plots
```

| Part of the calculation | Implemented capabilities |
| --- | --- |
| Closed ensembles | The Sachdev–Ye–Kitaev model, GOE, GUE, GSE, Bogoliubov–de Gennes classes C and D, and Poisson spectra |
| Fermionic construction | Sparse Majorana and complex-fermion operators, parity blocks, charge conjugation, few-fermion states, and decomposed $`q`$-body monomials |
| Open systems | Effective non-Hermitian Hamiltonians, resonances, partial widths, reaction and scattering matrices, Wigner–Smith matrices, and proper delay times |
| Statistical experiments | Spectral, resonance, partial-width, time-delay, and transmission-coefficient simulations |
| Density analysis | Semicircle, uniform, and $`q`$-Hermite weights; polynomial density expansions; and weight and variate unfolding |
| Analytical references | Wigner surmises, Porter–Thomas laws, connected form factors, eigenvalue degeneracies, and a proper-delay density |
| Output | Timestamped run directories containing a manifest, compressed NumPy data, and Matplotlib PNG figures |

## Physical picture

### Closed random Hamiltonians

One realization is one random draw of a Hamiltonian $`H`$. Diagonalizing it
gives an eigenspectrum,

```math
H\lvert n\rangle = E_n\lvert n\rangle.
```

Random matrix theory asks for statistical properties shared by many such
draws. The random couplings or matrix-entry distribution fix a global energy
scale. Symmetries fix the allowed matrix structure and the correlations among
its eigenvalues.
The latter are organized by the Dyson index $`\beta`$: $`\beta=1`$ for GOE,
$`\beta=2`$ for GUE, and $`\beta=4`$ for GSE. Poisson spectra provide the
uncorrelated reference case with $`\beta=0`$.

Universality means that local spectral fluctuations are governed mainly by
the symmetry class and remain insensitive to many microscopic details. Level
correlations describe how the location of one energy level changes the likely
locations of the others. Their short-range behavior distinguishes correlated
Wigner–Dyson spectra from independent Poisson levels.

All concrete ensembles use `num_majoranas` as their size parameter. For SYK,
$`N_m`$ Majorana modes give a Hamiltonian in one fermion-parity sector with
matrix dimension

```math
D=2^{N_m/2-1}.
```

The classical ensembles use the same relation to choose their matrix dimension.
For example, `num_majoranas=8` gives an $`8\times8`$ matrix.

The Gaussian and Bogoliubov–de Gennes ensembles supply symmetry-controlled
random matrices directly. The SYK ensemble constructs a Hamiltonian from
random even-$`q`$ products of Majorana operators. The Poisson ensemble draws
independent levels and combines them with a random Wigner–Dyson eigenvector
basis.

Different statistics probe different parts of a spectrum:

- The level density records the broad distribution of energies.
- Nearest-neighbor spacings are adjacent differences in the sorted spectrum
  and measure short-range level repulsion. RMTPy accounts for the ensemble's
  declared eigenvalue degeneracy when forming them.
- A spectral form factor measures correlations in the time domain.

To form a spectral form factor, attach a phase to each level and add the
phases. Their sum depends on the time scale being probed. For realization
$`r`$, RMTPy uses

```math
Z_r(t)=\frac{1}{D\sqrt g}\sum_{j=1}^{D}e^{-iE_{rj}t/g},
```

where $`D`$ counts all eigenvalues in the chosen sector and $`g`$ is
the declared eigenvalue degeneracy. Most ensembles have $`g=1`$; GSE and
SYK configurations with GSE symmetry have $`g=2`$. The time and amplitude
factors account for the repeated levels and give a reference plateau of
$`1/D`$.

Averaging over $`R`$ realizations gives the ordinary and connected form
factors:

```math
K(t)=\frac{1}{R}\sum_{r=1}^{R}\lvert Z_r(t)\rvert^2,
\qquad
K_{\mathrm{c}}(t)=\frac{1}{R-1}\sum_{r=1}^{R}\lvert Z_r(t)-\overline Z(t)\rvert^2,
\qquad
\overline Z(t)=\frac{1}{R}\sum_{r=1}^{R}Z_r(t).
```

The connected expression measures fluctuations about the ensemble-mean
amplitude. Its factor $`1/(R-1)`$ makes it the unbiased sample variance
for $`R>1`$; a run with one realization reports zero for this curve.
Standalone form-factor plots also show the first realization's
$`K^{(1)}(t)=\lvert Z_1(t)\rvert^2`$, so its fluctuations can be
compared with the averages.

### SYK Hamiltonians and fermions

SYK couples $`N_m`$ Majorana fermions through random interactions among every
set of $`q`$ distinct modes. For the $`q=4`$ model used here, RMTPy's convention
is

```math
H=\sum_{1\le i<j<k<l\le N_m}J_{ijkl}\chi_i\chi_j\chi_k\chi_l,
\qquad \lbrace\chi_i,\chi_j\rbrace=2\delta_{ij}.
```

The couplings are independent real Gaussian variables with

```math
\mathbb{E}[J_{ijkl}]=0,
\qquad \mathbb{E}[J_{ijkl}^2]=\frac{3!J^2}{N_m^3},
```

where $`J`$ is `interaction_strength`. Other supported even-$`q`$ models use
variance $`(q-1)!J^2/N_m^{q-1}`$; the matrix builder includes an imaginary
prefactor when `q % 4 == 2` to keep the Hamiltonian Hermitian. Even-$`q`$
interactions preserve fermion parity, so `is_even_parity` selects one block of
dimension $`D=2^{N_m/2-1}`$. The SYK model and its symmetry class are distinct:
the $`q=4`$, $`N_m=24`$ results below have GOE symmetry, while other supported
configurations can have GUE, GSE, or Poisson references.

[rmtpy/fermions.py](rmtpy/fermions.py) supplies `MajoranaFermionBasis`, which
lazily builds and caches sparse Majorana operators, complex-fermion creation
and annihilation operators, the vacuum, charge conjugation, and a parity slice.
The operators act on the full $`2^{N_m/2}`$-dimensional Fock space. SYK uses
decomposed $`q`$-body monomials restricted to the selected parity block to
assemble each dense Hamiltonian. `SYKCompoundEnsemble` uses the same basis to
create few-fermion channel states, symmetry-compatible couplings, and the
sparse width matrix that opens the system.

### Opening the system

An open system can exchange probability with external channels. RMTPy
represents the channel amplitudes by a coupling matrix $`W`$ and uses the
effective Hamiltonian

```math
H_{\mathrm{eff}}=H-\frac{i}{2}WW^\dagger.
```

Its complex eigenvalues are scattering poles,

```math
\mathcal E_n=E_n-\frac{i}{2}\Gamma_n.
```

The real part $`E_n`$ is a resonance center. The nonnegative quantity
$`\Gamma_n=-2\mathrm{Im}\,\mathcal E_n`$ is its total decay width.
Resolving the coupling in the eigenbasis of the closed Hamiltonian gives the
partial width of each state into each channel. In units with $`\hbar=1`$, width
sets an inverse lifetime, so a narrow resonance is long lived.

At a real probe energy $`E`$, the code evaluates the reaction and scattering
matrices with the conventions

```math
K(E)=\frac{1}{2}W^\dagger(E-H)^{-1}W,
\qquad
S(E)=[I+iK(E)]^{-1}[I-iK(E)].
```

The Wigner–Smith matrix

```math
Q(E)=-iS^\dagger(E)\frac{\mathrm dS(E)}{\mathrm dE}
```

describes the energy sensitivity of the scattering response. Its eigenvalues
are the proper delay times. Channel transmission is calculated from the
ensemble-averaged diagonal scattering amplitude,

```math
T_a(E)=1-\left\lvert\left\langle S_{aa}(E)\right\rangle\right\rvert^2.
```

$`T_a=0`$ describes a closed or fully reflected channel, while $`T_a=1`$
describes ideal transmission.

## Representative results

The following figures show statistics of the even-parity SYK model with
$`q=4`$, $`N_m=24`$, $`J=1`$, and 100 realizations.

![Weight-unfolded even-parity SYK nearest-neighbor spacing histogram with GOE, GUE, GSE, and Poisson references](assets/readme/syk-level-spacings.png)

*Weight-unfolded nearest-neighbor spacings from 100 even-parity SYK
realizations with $`q=4`$, $`N_m=24`$, and $`J=1`$. The histogram is compared
with GOE, GUE, and GSE Wigner surmises and the Poisson reference. GOE is the
symmetry class of this SYK configuration.*

![Weight-unfolded two-dimensional histogram of even-parity SYK scattering poles with the energy-resolved average width](assets/readme/syk-resonance-poles.png)

*Weight-unfolded complex-energy histogram from 100 even-parity SYK compound
realizations with $`q=4`$, $`N_m=24`$, $`J=1`$, $`N_f=2`$, and equal couplings
$`v_a=\sqrt{E_0}\approx2.14384`$, giving $`\binom{12}{2}=66`$ open channels.
Here $`E_0`$ is the SYK spectral radius. The horizontal coordinate is
$`E/E_0`$; the vertical coordinate is $`\log_{10}\gamma`$, where $`\gamma`$
is the width unfolded with the SYK $`q`$-Hermite weight. The cyan curve is the
energy-resolved mean of the weight-unfolded widths.*

![Weight-unfolded even-parity SYK proper-delay histogram at energy zero with matching weight-unfolded spectral form factors overlaid](assets/readme/syk-time-delay-sff-overlay.png)

*Weight-unfolded proper-delay distribution at $`E=0`$ from 100 even-parity SYK
compound realizations with $`q=4`$, $`N_m=24`$, $`J=1`$, $`N_f=2`$, and
$`v_a=\sqrt{E_0}\approx2.14384`$ for all 66 channels. The yellow histogram and
black Brouwer–Frahm–Beenakker (BFB) reference use the linear left axis. The
matching weight-unfolded spectral run supplies the blue $`K(\upsilon)`$ and
orange $`K_{\mathrm{c}}(\upsilon)`$ on the logarithmic right axis; the
dotted curve is the universal GOE connected form factor for this SYK symmetry
class.*

![Energy-dependent channel-zero transmission coefficient for an even-parity SYK compound](assets/readme/syk-transmission-coefficient.png)

*Channel-zero transmission from 100 even-parity SYK compound realizations
with $`q=4`$, $`N_m=24`$, $`J=1`$, $`N_f=2`$, and
$`v_a=\sqrt{E_0}\approx2.14384`$ for all 66 channels. The 500-point grid spans
1.5 times the density plotting interval. The calculation averages $`S_{00}(E)`$
before forming $`T_0(E)=1-\lvert\langle S_{00}(E)\rangle\rvert^2`$. The
horizontal coordinate is $`E/E_0`$; transmission has no unfolding variant.*

## Installation

Run RMTPy from a source checkout with Python 3.14 or later. Create an environment
with the runtime dependencies, then run Python from the repository root:

```bash
git clone https://github.com/joshua-leeman/RMTPy.git
cd RMTPy

conda create -n rmtpy-env -c conda-forge \
  python=3.14 numpy scipy numba attrs cattrs matplotlib
conda activate rmtpy-env
```

NumPy supplies arrays and random generators. SciPy supplies sparse matrices,
interpolation, special functions, and BLAS/LAPACK access. Numba compiles the
matrix and polynomial kernels. `attrs` and `cattrs` provide validated records
and structured conversion. Matplotlib produces the figures.

Numerical calculations use no TeX subprocess. Plot generation configures
Matplotlib to use LaTeX, `amsmath`, and the Latin Modern Roman font. Install a
TeX distribution containing those components before calling the plotting
methods or the `run_*_simulation` helpers with `plot=True`.

Public imports begin at `rmtpy.ensembles`, `rmtpy.compounds`, and
`rmtpy.simulations`. The top-level `rmtpy` package defines no convenience
imports.

```python
from rmtpy.compounds import SYKCompoundEnsemble
from rmtpy.ensembles import SYK
from rmtpy.simulations import SpectralStatisticsSimulation
```

## Quick start

### Stream one closed and one open realization

This example draws an even-parity $`q=4`$ SYK spectrum, opens the same ensemble
with six channels, and evaluates its poles and delay times.

```python
import numpy as np

from rmtpy.compounds import SYKCompoundEnsemble
from rmtpy.ensembles import SYK

# N_m = 8 gives one parity block with dimension D = 8.
ensemble = SYK(
    q=4,
    num_majoranas=8,
    is_even_parity=True,
    max_spectral_polynomial_degree=0,
    seed=2025,
)

levels = next(ensemble.eigvals_stream(realizs=1)).copy()
spacings = np.diff(levels)

print(ensemble.dimension)           # 8
print(ensemble.universality_class)  # GOE: the symmetry class of this SYK model
print(levels.shape)                 # (8,)
print(spacings.shape)               # (7,)

# Even N_f matches even parity; N_f = 2 gives C = binom(4, 2) = 6 channels.
compound = SYKCompoundEnsemble(
    ensemble=ensemble,
    num_free_complex_fermions=2,
)

poles = next(compound.resonances_stream(realizs=1)).copy()
resonance_centers = poles.real
resonance_widths = -2.0 * poles.imag

delay_times, closed_levels = next(
    compound.time_delays_stream(
        realizs=1,
        energies=np.array([0.0]),
    )
)
delay_times = delay_times.copy()
closed_levels = closed_levels.copy()

print(compound.num_open_channels)  # 6
print(poles.shape)                 # (8,)
print(delay_times.shape)            # (1, 6): one energy, six channels
```

Each stream call above draws a fresh realization from the same ensemble. The
poles belong to one open Hamiltonian; `time_delays_stream()` returns delays and
the closed eigenvalues from another draw. Those paired eigenvalues are useful
when unfolding the delays with that realization's density.

Methods ending in `_stream` yield one realization at a time. Several streams
reuse their working arrays for subsequent draws. Copy a yielded array when it
must remain unchanged after the iterator advances.

### Inspect the fermionic basis

The SYK `ensemble` above owns a `MajoranaFermionBasis`. Access its sparse
operators and vacuum directly:

```python
basis = ensemble.majorana_fermion_basis
majoranas = basis.majorana_fermions
annihilation, creation = basis.complex_fermions
vacuum = basis.vacuum_state
parity_slice = basis.parity_block_slice

print(basis.num_complex_fermions)  # 4
print(basis.dimension)             # 16: the full Fock space
print(majoranas[0].shape)           # (16, 16)
print(vacuum.shape)                # (16, 1)
print(ensemble.dimension)          # 8: the selected parity block
```

The basis reuses these cached objects when building the SYK interactions and
the compound's few-fermion channel states.

### Run, save, plot, and reload a simulation

A simulation combines many realizations into histograms and averaged curves.
The following example uses a small degree-zero configuration, which produces
raw and weight-unfolded statistics. The weight-unfolded view includes both
ordinary and Gaussian-windowed form factors.

```python
from pathlib import Path

from rmtpy.ensembles import SYK
from rmtpy.simulations import (
    SpectralStatisticsSimulation,
    load_spectral_statistics_simulation,
)

simulation = SpectralStatisticsSimulation(
    ensemble=SYK(
        q=4,
        num_majoranas=8,
        is_even_parity=True,
        max_spectral_polynomial_degree=0,
        seed=7,
    ),
    realizs=64,
)

simulation.execute()

# Finalized Data objects remain on the completed simulation.
raw_levels = simulation.raw_buffers.levels
print(raw_levels.bins[:5])
print(raw_levels.histogram[:5])

run_dir = simulation.save(Path("outputs"))
simulation.plot(run_dir)  # Requires the LaTeX setup described above.

restored = load_spectral_statistics_simulation(directory=run_dir)
print(restored.raw_buffers.levels.histogram[:5])
```

`execute()` fills the simulation in place and returns `None`. The completed
simulation exposes its results through buffers such as `raw_buffers.levels`
and `wgt_unfolded_buffers.form_factors`. `save()` returns the exact run
directory, and `plot()` writes each PNG beside the corresponding NPZ file in
that directory. The loader restores the results and final random-generator
state without drawing new Hamiltonians.

Standalone Data objects use explicit statistics: contributions reset derived
results, and `compute_statistics()` recomputes them from the accumulated state.
Simulation execution and aggregation perform this finalization automatically.
Shared form-factor Data and drawing code live in `rmtpy.simulations.form_factors`;
the spectral and resonance subpackages supply their own plot titles.

Realization fields consistently use the abbreviation `realiz`: form-factor
data exposes `single_realiz_form_factor`, and covariance summaries use
`realiz_feature_mean` and `realiz_cross_products`. Two-dimensional histograms
also track `occupied_realiz_counts`. The realization count remains `realizs`.
These names also identify the corresponding fields in newly saved NPZ archives.

Every family also exports a `run_*_simulation` helper. For example,
`run_spectral_statistics_simulation(...)` constructs the simulation, executes
it, saves it under `outputs/`, and returns the completed in-memory simulation.
All run helpers accept `plot: bool = False`. Pass `plot=True` to generate
plots after saving the run.

## Ensemble catalogue

The concise aliases in the first column are exported alongside the full class
names.

| Alias | Class | Matrix or spectral structure | $`\beta`$ | Density weight and polynomial basis |
| --- | --- | --- | ---: | --- |
| `GOE` | `GaussianOrthogonalEnsemble` | Real symmetric Gaussian matrix | 1 | Semicircle and Chebyshev-$`U`$ |
| `GUE` | `GaussianUnitaryEnsemble` | Complex Hermitian Gaussian matrix | 2 | Semicircle and Chebyshev-$`U`$ |
| `GSE` | `GaussianSymplecticEnsemble` | Self-dual Hermitian matrix with Kramers degeneracy | 4 | Semicircle and Chebyshev-$`U`$ |
| `BdGC` | `BogoliubovDeGennesCEnsemble` | Particle-hole-symmetric block matrix | 2 | Semicircle and Chebyshev-$`U`$ |
| `BdGD` | `BogoliubovDeGennesDEnsemble` | Imaginary antisymmetric Hermitian matrix | 2 | Semicircle and Chebyshev-$`U`$ |
| `Poisson` | `PoissonEnsemble` | Independent uniform levels with a selectable Wigner–Dyson eigenvector basis | 0 | Uniform and Legendre |
| `SYK` | `SachdevYeKitaevEnsemble` | Random even-$`q`$ Majorana Hamiltonian | Derived from $`q`$ and $`N_m`$ | $`q`$-Hermite |

All concrete constructors are keyword-only. They share these controls:

- `num_majoranas` is even and lies between 4 and 32. It sets
  $`D=2^{N_m/2-1}`$.
- `interaction_strength` is positive and defaults to 1. For the Gaussian,
  BdG, and Poisson ensembles, the nominal spectral radius is $`E_0=N_mJ`$.
- `max_spectral_polynomial_degree` is nonnegative and defaults to 4.
  Realization-dependent densities sweep truncations from 1 through this
  maximum; degree zero produces only raw and weight views.
- `dtype` defaults to `complex128`. The ensemble derives the corresponding
  real and complex working dtypes.
- `seed` accepts the forms supported by `numpy.random.default_rng`.

At the lowest level, `matrix_stream()`, `eigsys_stream()`, and
`eigvals_stream()` produce matrices, eigensystems, and eigenvalues one
realization at a time.

`PoissonEnsemble.eigvec_ensemble_flag` accepts `"GOE"`, `"GUE"`, or `"GSE"`
and defaults to `"GUE"`. The level and eigenvector generators share one NumPy
random generator, so their sampling order is reproducible from the same initial
state.

SYK accepts `q` in `{2, 4, 6, 8, 10}` with `q < num_majoranas` and an
`is_even_parity` flag. Its supported size limits reflect storage for the
decomposed Majorana monomials:

| $`q`$ | Maximum $`N_m`$ |
| ---: | ---: |
| 2 or 4 | 32 |
| 6 | 26 |
| 8 | 24 |
| 10 | 22 |

For `q=2`, the code uses Poisson spectral references. For larger `q`, it uses
GOE when `q % 4 == 0` and `num_majoranas % 8 == 0`, GSE when `q % 4 == 0` and
`num_majoranas % 8 == 4`, and GUE for the remaining cases.

The `MajoranaFermionBasis` builds its expensive sparse objects lazily. These
include the Majorana operators, creation and annihilation operators, the
vacuum, charge conjugation, the selected parity slice, and decomposed
$`q`$-body monomials.

## Compound ensembles and open channels

Three public compound classes cover the open-system constructions:

| Class | Closed source and coupling construction |
| --- | --- |
| `CompoundEnsemble` | A Gaussian or BdG ensemble with basis-state channel couplings |
| `PoissonCompoundEnsemble` | A Poisson spectrum with channel rotation supplied by its selected eigenvector ensemble |
| `SYKCompoundEnsemble` | An SYK model with few-fermion channel states and a sparse width matrix |

If `num_free_complex_fermions` is $`N_f`$, the number of open channels is

```math
C=\binom{N_m/2}{N_f}.
```

The integer $`N_f`$ ranges from zero through $`N_m/2`$ and defaults to one. The
channel count must fit within the Hilbert-space dimension. Use
`PoissonCompoundEnsemble` for Poisson spectra, `SYKCompoundEnsemble` for SYK,
and `CompoundEnsemble` for the Gaussian and BdG ensembles. The `couplings`
argument accepts one positive finite scalar or a real, finite, nonnegative
sequence of length $`C`$. RMTPy copies a supplied sequence. The default
coupling for every channel is the square root of the ensemble spectral radius.

`SYKCompoundEnsemble` requires the parity of $`N_f`$ to match the selected SYK
parity sector. A symplectic SYK compound also requires equal coupling strengths
within each Kramers pair.

Compound objects expose the following streams:

- `effective_hamiltonian_stream()` and `resonances_stream()`;
- `resonance_real_parts_stream()` and `partial_widths_stream()`;
- `reaction_matrix_stream()`, `reaction_matrix_pair_stream()`, and
  `scattering_matrix_stream()` over an energy array;
- `wigner_smith_matrix_stream()` and `time_delays_stream()`.

## Simulations

RMTPy provides five Monte Carlo simulation families. Each class is
available from `rmtpy.simulations` and from its family subpackage.

| Simulation | Required scientific inputs | Finalized products |
| --- | --- | --- |
| `SpectralStatisticsSimulation` | `ensemble`, `realizs` | Density-coefficient histograms, levels, spacings, and ordinary, connected, and Gaussian-windowed spectral form factors |
| `ResonanceStatisticsSimulation` | `compound`, `realizs` | Resonance-density coefficients, centers, widths, spacings, complex-energy histograms, and ordinary, connected, and Gaussian-windowed resonance form factors |
| `PartialWidthsStatisticsSimulation` | `compound`, `width_indices`, `realizs` | Selected partial-width and total-width histograms, each scaled by its observed mean |
| `TimeDelayStatisticsSimulation` | `compound`, `energies`, `realizs` | Proper-delay histograms for every requested probe energy, with optional matching spectral-form-factor overlays |
| `TransmissionCoefficientsSimulation` | `compound`, `channel_indices`, `realizs` | Energy-resolved transmission for selected channels and one all-channel Weisskopf estimate |

Partial-width selectors have two forms. `(state, channel)` selects one partial
width. `(state,)` selects the total width of that state, summed over all
channels. These widths refer to closed-Hamiltonian eigenstates coupled to the
channels; resonance statistics measure the poles of the effective Hamiltonian.
Selectors must be unique and within the state and channel bounds.

Time-delay probe energies are copied into a contiguous, read-only `float64`
array. The input must be scalar or one-dimensional, finite, nonempty, and free
of duplicate values. Pass a completed spectral run as
`spectral_statistics_directory` when plotting or using the run helper with
`plot=True` to overlay its matching raw and unfolded form factors. The ensemble
configuration and time range must match; its seed and realization count may
differ.

Transmission simulations use a fixed 500-point grid spanning 1.5 times the
ensemble density's plotting range. `channel_indices` chooses the individual
$`T_a(E)`$ curves retained for output. The accompanying Weisskopf estimate

```math
\Gamma_{\mathrm W}(E)=\frac{d(E)}{2}\sum_{a=1}^{C}T_a(E),
\qquad
d(E)=\frac{1}{D\rho_{\mathrm{weight}}(E)},
```

always includes every channel in the compound. This estimates the overall
resonance-width scale from local spacing and channel transmission. Points with
zero spectral weight have `NaN` values.

### Execution lifecycle

Each simulation instance accepts one execution attempt:

```text
NEW ──► RUNNING ──► COMPLETE
              └──► FAILED
```

Completion and failure are terminal states. A completed simulation is
iterable; iteration yields each finalized `Data` object in its defined storage
order. Saving and plotting require `COMPLETE`. Plotting also requires the NPZ
files already written by `save()`.

Every family exports the same function pattern:

- `run_<family>_simulation(..., plot=False)` executes, saves, and returns the
  completed simulation; `plot=True` also generates plots;
- `load_<family>_simulation(directory=...)` reconstructs a saved simulation;
- `plot_<family>_simulation(directory=...)` loads a run and dispatches every
  stored data object to its plot class.

## Density estimation and unfolding

Imagine sorting the eigenvalues of one Hamiltonian. Levels near the center
may be close together, while levels near an edge are farther apart. A raw
spacing therefore reflects both the smooth density and the fluctuations
being studied. Unfolding expresses these gaps in local mean-spacing units.

Let $`p(E)`$ be a smooth probability density and $`F(E)`$ its cumulative
distribution function. The fraction of levels below $`E`$ is approximately
$`F(E)`$, so $`DF(E)`$ is the corresponding expected level count. RMTPy
chooses physical zero as the origin and maps each level to

```math
x=D[F(E)-F(0)].
```

Locally, $`\mathrm dx/\mathrm dE=Dp(E)`$. An interval containing roughly
one mean spacing becomes an interval of length one. Dense parts of the
spectrum are stretched and sparse parts are compressed.

Spectral, resonance, and time-delay simulations calculate these views:

| View | Density used | What it measures |
| --- | --- | --- |
| Raw | Physical energies or delays, without a CDF transformation | Statistics with the original density variation |
| Weight-unfolded | The same reference weight for every realization | Fluctuations after removing the reference density profile |
| Variate-unfolded | A polynomial density fitted to each realization | Fluctuations after absorbing selected smooth changes of that realization's density |

The reference weight is a semicircle for Gaussian and BdG ensembles, uniform
for Poisson, and $`q`$-Hermite for SYK. These describe the broad energy
distribution. Level correlations are then studied through spacings and
form factors.

### Realization-specific densities

One SYK spectrum may be wider or have a different smooth shape than another.
To describe that variation, RMTPy expands the density in polynomials
orthonormal with respect to its reference weight $`p_0(E)`$:

```math
p_{L,r}(E)=p_0(E)\sum_{n=0}^{L}c_n^{(r)}\widehat P_n(E/E_0),
\qquad
c_n^{(r)}=\frac1D\sum_{j=1}^{D}\widehat P_n(E_{rj}/E_0).
```

Here $`E_0`$ is the spectral radius, $`r`$ labels the realization, and $`L`$
is the truncation degree. The zeroth coefficient is one. Every polynomial
family uses the orthonormal convention; in particular, the Legendre functions
include the factor $`\sqrt{2n+1}`$. Odd coefficients are retained, allowing
the fitted density to describe asymmetry as well as changes in width.

Set `max_spectral_polynomial_degree=M` on the ensemble to calculate every
variate truncation from $`L=1`$ through $`L=M`$. The default is four.
Degree zero gives raw and weight-unfolded views. All views use the same
requested Hamiltonian realizations, so a degree sweep directly compares
different analyses of the same spectra.

Spectral and resonance simulations also collect a histogram for each
coefficient. Its `average_coefficient` uses every observed coefficient,
including values outside the histogram's plotting range. The resulting
coefficient means provide the fitted PDF shown on the raw density plot.
This describes the production spectra; the variate maps use each
realization's own coefficients.

`DensityModel` supplies the weight PDF and CDF, polynomial evaluations,
and realization-specific PDFs and CDFs. CDFs are built by trapezoidal
integration on a linear grid, followed by PCHIP interpolation with
extrapolation. A finite polynomial expansion can have signed regions;
the code integrates the fitted density as supplied. Inspect the density
and output supports when choosing the truncation degree.

### Widths and delay times

A resonance width spans a finite energy interval around its center.
RMTPy transforms both endpoints with the same CDF:

```math
\widetilde\Gamma=D\left[F\left(E+\frac\Gamma2\right)
-F\left(E-\frac\Gamma2\right)\right].
```

For a narrow interval this is approximately $`Dp(E)\Gamma`$, expressing
the width in local spacing units. The full interval formula also applies
when the density varies appreciably across the resonance.

A proper delay has inverse-energy units. Time-delay simulations take its
reciprocal, unfold that width about the probe energy, and invert the result.
Only finite positive delays and finite positive transformed widths contribute
to the unfolded histogram.

Resonance form factors use the real pole centers. Raw width histograms
store $`\Gamma/E_0`$; unfolded ones store $`\widetilde\Gamma`$. In the
two-dimensional complex-energy histogram, the horizontal coordinate is
$`E/E_0`$ in every view, allowing widths at the same physical energy to
be compared.

### Gaussian form-factor window

A full-spectrum form factor combines levels throughout the spectrum.
A Gaussian window gives greater weight to levels near unfolded zero,
making it possible to examine correlations in a central spectral region.
Spectral and resonance simulations calculate an additional windowed result
for every unfolded view, alongside its ordinary form factors.

The control is `gaussian_window_width_fraction`, a finite positive number
with default `0.2`. For a chosen fraction $`f`$, the absolute width is
$`w=fD`$ in unfolded-coordinate units. For example, a fraction of `0.2` at
dimension `2048` gives `simulation.gaussian_window_width == 409.6`.
The window weights are

```math
a_w(x)=e^{-x^2/(2w^2)},
\qquad
B_r(t)=\sum_{j=1}^{D}a_w(x_{rj})e^{-ix_{rj}t/g},
\qquad
\overline Q=\frac1R\sum_{r=1}^{R}\sum_{j=1}^{D}a_w(x_{rj})^2.
```

Using the same degeneracy $`g`$ as the ordinary result, RMTPy forms

```math
K_w(t)=\frac{\overline{\lvert B(t)\rvert^2}}{Dg\overline Q},
\qquad
K_{\mathrm{c},w}(t)=
\frac{\sum_{r=1}^{R}\lvert B_r(t)-\overline B(t)\rvert^2}
{(R-1)Dg\overline Q},\qquad R>1.
```

Here $`\overline B(t)`$ is the ensemble-mean windowed amplitude.
The denominator averages the squared window weights over realizations.
This preserves fluctuations in how much spectral weight each draw contributes.
The width sets how quickly those weights decay away from unfolded zero.
A numerically empty window requires a larger width.

Windowed plots compare with Gaussian-convolved bulk RMT references for the
ensemble's symmetry class. The bulk curves describe limiting correlations
in the interior of an unfolded spectrum. A finite spectral sum also depends
on the chosen density map and window, which matter when interpreting
agreement with those curves.

```python
from rmtpy.ensembles import SYK
from rmtpy.simulations import SpectralStatisticsSimulation

simulation = SpectralStatisticsSimulation(
    ensemble=SYK(
        q=4, num_majoranas=10, max_spectral_polynomial_degree=2, seed=2026,
    ),
    realizs=100,
    gaussian_window_width_fraction=0.2,
)
simulation.execute()

ordinary = simulation.wgt_unfolded_buffers.form_factors
windowed = simulation.wgt_unfolded_buffers.gaussian_windowed_form_factors
print(simulation.gaussian_window_width)  # 3.2: D = 16
print(windowed.form_factor[:5])
print([buffers.polynomial_degree for buffers in simulation.var_unfolded_buffers])
# [1, 2]
```

The same fraction can be supplied through Slurm's `--simulation-args`.
At the lower level, `FormFactorsData` and the analytical form-factor functions
accept an absolute `gaussian_window_width`. Raw buffers contain ordinary
form factors; unfolded buffers also expose `gaussian_windowed_form_factors`.

## Analytical references

`rmtpy.universal` contains the formulas used by the plots and direct ensemble
methods:

- symmetry labels and eigenvalue degeneracies for $`\beta=0,1,2,4`$;
- Poisson and Wigner-surmise spacing densities;
- single-channel and multi-channel Porter–Thomas width densities;
- connected GOE, GUE, GSE, and Poisson spectral form factors, with optional
  Gaussian convolution for the unfolded bulk references;
- the compact-support proper-delay density used for the time-delay comparison.

These references connect the numerical observables to standard symmetry
classes. A spacing distribution tests correlations between nearby levels;
a form factor combines correlations over a range of separations. Their
agreement with RMT can therefore depend on the scale being examined.

`rmtpy.polynomials` implements the Chebyshev-$`U`$, Legendre, and
$`q`$-Hermite recurrences and weights used by `DensityModel`.
`rmtpy.fermions` supplies the sparse operators, parity projections,
$`q`$-body monomials, and few-fermion channel states used by SYK.

## Slurm jobs

The top-level `slurm` package validates a simulation locally and writes a
batch script for running independent Monte Carlo workers. Each worker draws
its own realizations; a coordinator combines their results and saves one
completed simulation.

Run the generator from the repository root. This example requests four tasks,
each drawing two SYK Hamiltonians:

```bash
python -m slurm \
  --simulation spectral-statistics \
  --ensemble "{'name': 'SYK', 'q': 4, 'N': 16, 'seed': 123}" \
  --realizs-per-task 2 \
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

The generic defaults are one node, one task, one CPU per task, a one-hour
limit, and cyclic distribution. Select the partition, memory, environment
setup, and CPU binding appropriate to your cluster. Use `--no-plot` when
the compute environment lacks the TeX components needed for plotting.

### Cluster profiles

A private TOML profile supplies site-specific queue limits, modules,
environments, and memory settings. Copy
[`slurm/profile.example.toml`](slurm/profile.example.toml) to
`.rmtpy-slurm.toml`, fill in your cluster's values, and select it with
`--profile-file` or an environment variable:

```bash
export RMTPY_SLURM_PROFILE_FILE=.rmtpy-slurm.toml
python -m slurm --help
```

Explicit command-line settings override profile values; profile values
override the generic defaults. `python -m slurm --help` lists the resource
and environment controls, including module loading, conda activation,
CPU binding, and NUMA placement. The generator creates the log directory
and requires `--force` to replace an existing script.

Set a notification address at submission time. Generated scripts leave
`--mail-user` to Slurm's submitting-user default or your `sbatch` command:

```bash
export RMTPY_SLURM_MAIL_USER=user@example.com
sbatch --mail-user="$RMTPY_SLURM_MAIL_USER" \
  --mail-type=BEGIN,END,FAIL syk_smoke.slurm
```

### Scientific inputs and distributed execution

Mapping options accept JSON or Python-literal syntax. Compact ensemble
aliases are `N` for `num_majoranas`, `J` for `interaction_strength`,
`max_degree` for `max_spectral_polynomial_degree`, and `parity` for
`is_even_parity`. Compound mappings accept `Nf` for
`num_free_complex_fermions` and `v` for `couplings`. The appropriate
SYK, Poisson, or generic compound class is inferred when its `name` is
omitted.

Supply family-specific inputs through `--simulation-args`:

| `--simulation` | Simulation arguments |
| --- | --- |
| `spectral-statistics` | `{}`; optional `gaussian_window_width_fraction` |
| `resonance-statistics` | `{}`; optional `gaussian_window_width_fraction` |
| `partial-widths-statistics` | Required `width_indices`, for example `{'width_indices': [[0, 0], [0]]}` |
| `time-delay-statistics` | Required `energies`; optional `spectral_statistics_directory` for the plot overlay |
| `transmission-coefficients` | Required `channel_indices`, for example `{'channel_indices': [0, 1]}` |

Generation constructs the ensemble, compound, and simulation objects, so
invalid scientific inputs fail locally. If no seed is supplied, the generator
creates a master seed and records it in the job specification. Worker rank
$`r`$ receives a reproducible NumPy `SeedSequence` with
`spawn_key=(r,)`.

`--realizs-per-task` is the number of draws made by each task:

```text
total realizations = nodes × tasks per node × realizations per task
```

The batch script prepares a workspace, launches production workers with
`srun`, and merges their saved results after every worker completes.
Counts, moments, coefficient sums, and covariance summaries are pooled
before the final curves and errors are calculated. The coordinator saves
the combined simulation, records the distributed configuration in its
manifest, and plots once when plotting is enabled.

Temporary worker data live under `<directory>/.rmtpy-slurm/$SLURM_JOB_ID`.
The workspace is removed when the combined run and requested plots finish
successfully, and retained if execution fails.

## Saved runs and plots

`Simulation.save(root)` writes beneath a path derived from the simulation
family and physical source. The degree-zero quick start produces the
following structure, with selected results shown:

```text
outputs/
└── spectral_statistics_simulation/
    └── SYK_4_even/Nm_8/J_1p0/max_polydeg_0/realizs_64/
        └── gaussian_width_fraction_0.2/
            └── <UTC timestamp>/
                ├── manifest.json
                ├── spectral_histogram/
                │   ├── spectral_histogram_data.npz
                │   └── spectral_histogram_plot.png
                ├── spectral_form_factors/
                │   ├── spectral_form_factors_data.npz
                │   └── spectral_form_factors_plot.png
                └── spectral_form_factors_gaussian_windowed_weight_unfolded/
                    ├── spectral_form_factors_gaussian_windowed_weight_unfolded_data.npz
                    └── spectral_form_factors_gaussian_windowed_weight_unfolded_plot.png
```

The PNG files are created by `plot()`. Weight-unfolded result names end in
`weight_unfolded`; variate results include the degree, such as
`spectral_form_factors_variate_unfolded_degree_2`. Gaussian-windowed names
place `gaussian_windowed` before the unfolding label. Each result occupies
its own folder with matching `<name>_data.npz` and `<name>_plot.png` files.

Compound paths also identify $`N_f`$ and the couplings. Equal couplings use
an `alpha_...` label based on
$`\alpha=\log_{10}(\langle v_a^2\rangle/E_0)`$; nonuniform couplings
use a stable `couplingsID_...` identifier. Each completed execution receives
a UTC timestamp.

The manifest records the simulation class and constructor configuration,
the seed policy and initial and final random-generator states, the real
and complex NumPy dtypes, and the execution state and completion time.

Each `Data` object is stored as a compressed NumPy file containing its
class identity, parameters, numerical accumulators, and computed statistics.
Histograms retain counts; form factors retain moments; curves with uncertainty
retain realization summaries. Loading restores the saved histograms, averaged
curves, and standard-error arrays directly, without recomputing them. NumPy
loading uses `allow_pickle=False`.

The public `plot_*_simulation(directory=...)` helpers load a completed run
and generate its figures. The same operation is available through a loaded
simulation's `plot()` method. Plot classes use the manifest for physical
labels and reference curves, and write PNGs beside their data files.
Saving to an existing run path or writing to an existing plot path raises
`FileExistsError`; choose a new output root when saving another copy.

### Pointwise Monte Carlo uncertainty

Each independent Hamiltonian realization contributes one sample to the
uncertainty estimate. Its eigenvalues, poles, channels, and probe energies
are correlated measurements. RMTPy groups these measurements by realization
when estimating the error of an averaged curve.

For an ordinary form factor, the standard error is the sample standard
deviation of $`\lvert Z_r(t)\rvert^2`$ divided by $`\sqrt R`$.
The connected form factor uses a realization jackknife. Gaussian-windowed
form factors use a delta method that includes fluctuations in their measured
normalization. The energy-resolved mean-width curve averages the widths
represented by the occupied histogram bins; its error groups contributions
by Hamiltonian realization.

Transmission errors propagate the covariance of the real and imaginary
parts of the averaged scattering amplitude. The Weisskopf error also
includes covariance between channels and uses the reference-weight spacing.
These errors are accessible through the result properties:

| Curve | Standard-error property |
| --- | --- |
| Ordinary form factor | `form_factor_standard_error` |
| Connected form factor | `connected_form_factor_standard_error` |
| Energy-resolved mean width | `conditional_average_vertical_values_standard_error` |
| Channel transmission | `transmission_coefficients_standard_error` |
| Weisskopf estimate | `weisskopf_estimate_standard_error` |

Each array matches its curve's grid. Finite values are nonnegative;
`NaN` marks an unavailable error. Ordinary form-factor errors require
at least two realizations and connected errors at least three.
A mean-width error requires observations from at least two realizations
in that energy bin. Transmission and Weisskopf errors can also be undefined
where the first-order approximation is unsuitable, including near a mean
amplitude dominated by sampling noise.

Plots show uncertainty bands by default. Their shading represents the curve
plus or minus one pointwise Monte Carlo standard error; values at different
grid coordinates can have correlated errors. A logarithmic plot draws the
band only where both endpoints are positive. The first-realization trace
and analytical reference curves are displayed separately.

Use `np.isfinite` to select available errors. This example executes a small
simulation, saves and reloads it, and plots with the bands hidden:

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
    saved_directory = simulation.save(output_root)
    restored = SpectralStatisticsSimulation.load(saved_directory)
    curve = restored.raw_buffers.form_factors
    errors = curve.form_factor_standard_error
    print(errors[np.isfinite(errors)][:5])
    restored.plot(saved_directory, show_uncertainty=False)
```

`show_uncertainty=False` is available on the spectral, resonance, time-delay,
and transmission simulation `plot()` methods and their public plotting
helpers. It also applies to the corresponding run helpers with `plot=True`,
and controls bands in time-delay spectral overlays. For custom plots, plot
classes accept `show_uncertainty` and `uncertainty_band_alpha`. These
settings affect the figures while the numerical results stay available.

The data API also supports direct accumulation. For example, supply one
energy-resolved scattering amplitude per realization:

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

### Aggregating independent runs

`Simulation.aggregate(superfolder)` combines completed runs. The superfolder
must contain immediate children named `job_<integer>_outputs`, each holding
exactly one saved run of the requested simulation class. Scientific settings
and dtypes must match; seeds and realization counts may differ.

For example, collect SYK spectral runs with matching $`q`$, $`N_m`$,
parity, interaction strength, polynomial degree, and Gaussian width fraction
under `syk_cluster_results`:

```python
from rmtpy.simulations import SpectralStatisticsSimulation

aggregate = SpectralStatisticsSimulation.aggregate("syk_cluster_results")
aggregate_directory = aggregate.save("syk_aggregated_outputs")
aggregate.plot(aggregate_directory)
```

The returned simulation is complete and ready to inspect, save, or plot.
Its realization count is the sum of the workers' counts. Histograms,
coefficient means, form factors, and standard errors are calculated from
the pooled accumulators. Error estimates include the differences between
worker means, giving the same target as pooling the underlying realizations.

The manifest records the source directories, job indices, realization
counts, completion times, and seeds. This makes the composition of the
combined calculation available alongside its scientific configuration.

## Numerical behavior and limits

- Matrix construction and polynomial recurrences use Numba. The first call to
  a compiled kernel includes JIT compilation time.
- Eigensystems use SciPy BLAS/LAPACK. Dense diagonalization costs
  $`O(D^3)`$, while $`D=2^{N_m/2-1}`$ grows exponentially.
- SYK stores decomposed data for $`\binom{N_m}{q}`$ Majorana monomials. Its
  constructor limits guard broad memory bounds; a large accepted case can
  still exceed the practical resources of a particular machine.
- Fermion operators and SYK channel matrices use SciPy sparse arrays. The
  realized Hamiltonians remain dense for diagonalization.
- Ensemble and compound streams process one realization at a time. Histogram
  counts, form-factor moments, and uncertainty summaries use buffers whose
  sizes are independent of the realization count. The Weisskopf covariance
  summary grows quadratically with the number of channels.
- Histograms use fixed half-open supports. Samples outside ordinary histogram
  supports are omitted; coefficient histograms additionally retain explicit
  underflow and overflow counts so parallel runs remain exactly additive.
- Seeded runs reproduce the NumPy random trajectory within the same numerical
  software stack. BLAS/LAPACK, NumPy, SciPy, and Numba versions can affect
  bitwise results.

Begin with small `num_majoranas`, a modest realization count, and polynomial
degree zero. Increase one cost driver at a time after checking memory use and
the output supports.

## Repository layout

```text
rmtpy/
├── ensembles/       # closed Gaussian, BdG, Poisson, and SYK sources
├── compounds/       # open-channel coupling and scattering quantities
├── simulations/     # Monte Carlo accumulation, persistence, and plotting
├── density.py       # reference and realization density models and interpolation
├── grids.py         # supports, linear/log grids, and histogram bin centers
├── fermions.py      # sparse Majorana and complex-fermion algebra
├── polynomials.py   # Chebyshev, Legendre, and q-Hermite systems
├── universal.py     # analytical universal reference laws
├── conversion.py    # structured source conversion and converter registration
├── serialization.py # tagged JSON and NumPy archive encoding and decoding
├── naming.py        # output paths, class-name tokens, and LaTeX labels
└── validators.py    # shared numerical validation

slurm/               # cluster-neutral Slurm generation and distributed execution
assets/readme/       # figures embedded in this README
pyproject.toml       # Python version and development-tool configuration
```

Simulation families retain their observable folders, pairing each result's
data with its plots. The spectral, resonance, and time-delay families collect
measurements in `spectral_statistics_buffers.py`, `resonance_statistics_buffers.py`,
and `time_delay_statistics_buffers.py`, respectively, while their simulation
modules coordinate execution, saving, and plotting. Shared numerical code
lives in `statistics.py`, `unfolding.py`, and `time_scales.py`; transmission
uncertainty calculations belong to
`transmission_coefficients/transmission_coefficients_statistics.py`.

Plot axes, legends, and spacing-reference styles have separate shared modules.
`base_plot.py` owns rendering, and `base_simulation.py` owns the simulation
lifecycle and manifests. Numerical helpers do not import plotting code or
concrete simulations. The time-delay family owns its spectral-form-factor
overlay, and the partial-width family owns mean-scaled width histograms.

The [tests](tests/) group numerical checks by subject and simulation family.
Cross-family lifecycle, persistence, and plotting checks remain grouped by
those workflows.

## License

RMTPy is available under the [MIT License](LICENSE). Copyright © 2025 Joshua
Leeman.
