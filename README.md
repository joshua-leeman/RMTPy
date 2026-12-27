# RMTPy

**To what extent can random matrix theory predict the statistical, dynamical, and scattering properties of quantum many-body systems such as the Sachdev–Ye–Kitaev (SYK) model?**

RMTPy is a general-purpose Python library for numerical work in random matrix theory and quantum chaos. It supports two related investigations.

- Which signatures of a chaotic Hamiltonian can an external observer see in transmission, resonance widths and time delays?
- How do the spectral correlations of a Hamiltonian relate to the evolution of a prepared state and to scattering through open channels?

The first calculation uses a Poisson spectrum with two doublets. You can compute its mean spectral power by hand and compare it with a saved Monte Carlo result. The second follows a single basis state at two times on each Hamiltonian. It shows why retaining the pairing matters when you estimate a change.

These small examples illustrate the workflow. A comparison with SYK requires its own model, observable and regime.

## Two doublets in three processes

Take six Majorana modes in one parity sector. The dimension is $D=4$. Choose independent uniform level positions (the Poisson model) and the symplectic eigenvector frame (GSE). Each position occurs twice. For seed 123, stream zero, draw numbers 1 through 8, use **every** level and no window. Set $\hbar=1$. The radius $R=6$ is in energy units, and time is in inverse energy units.

**Decide before drawing.** Keep an ensemble summary, uncertainty, support and provenance in a durable store. Choose separate scratch space for temporary data and recovery. We want three ordinary powers and their errors. If you also need the error on a change, [request that pair together](#a-change-on-the-same-hamiltonian). A saved marginal error at each time cannot recover the covariance.

### Measure

Use Bash in the folder containing this README and `guide/`. Start with an existing configured checkout. Export three absolute paths in the shell. The setup block uses editable example paths. Replace them with your own. `PROJECT` contains `rmtpy/` and may be this directory. `LAB` is an **existing empty private directory** outside the checkout on storage you intend to keep. Check free bytes, inodes and any quota before proceeding.

~~~bash
export PY=/absolute/path/to/environment/bin/python3.14
export PROJECT=/absolute/path/to/configured/checkout
export LAB=/absolute/path/to/empty/private/directory
~~~

[The local launcher](guide/python.bash) uses `PYTHONPATH="$PROJECT"` for every script, one numerical thread, Agg, and private home, cache and temporary directories under `LAB`. It needs the configured packages, including NumPy, SciPy, Numba and Matplotlib. No installation or site procedure is covered here.

~~~bash
set -euo pipefail
umask 077
test -x "$PY" && test -f "$PROJECT/rmtpy/api.py" && test -d "$LAB" || exit 2
df -ki "$LAB"
mkdir "$LAB/store" "$LAB/scratch"
bash guide/python.bash guide/examples/first_spectrum.py run "$LAB/store" "$LAB/scratch" | tee "$LAB/first.txt"
~~~

Keep the line beginning `Parent ensemble-` and the **entire store**. The two sibling directories must be fresh and empty on entry to `run`. The [complete program](guide/First.md) binds the model and raw energies with `api.plan`, passes `kind="power"` and the three times to `api.ensemble`, prints the parent ID and verifies the publication with `api.load`. The six columns give time, ordinary mean, descriptive standard error (SE), retained draws, point status and SE status.

### Reopen

In a new shell, return to the README directory and export the same three paths. This block reads the printed ID from the transcript. It performs no measurement.

~~~bash
set -euo pipefail
PARENT_ID=$(awk '$1=="Parent" {print $2}' "$LAB/first.txt")
bash guide/python.bash guide/examples/first_spectrum.py reopen "$LAB/store" "$PARENT_ID"
~~~

### Compare

With those same three paths, ask for `paired_uniform` on `ordinary`. This uses the law of the two independent positions. `api.predict` constructs a comparison, `api.attach` saves it under its own ID, and `api.load` checks that ID. Keep the `Comparison` line too. After a failed comparison write, reopen the verified parent, check for conflicts and retry this block. Do not repeat `run`.

~~~bash
set -euo pipefail
PARENT_ID=$(awk '$1=="Parent" {print $2}' "$LAB/first.txt")
bash guide/python.bash guide/examples/first_spectrum.py compare "$LAB/store" "$PARENT_ID"
~~~

### Read the difference

For one spectrum $(e_1,e_1,e_2,e_2)$ the complete trace gives

$$
K(t)=\frac{\left|2e^{-ie_1t}+2e^{-ie_2t}\right|^2}{16}
=\cos^2\!\left(\frac{(e_1-e_2)t}{2}\right).
$$

Before sorting, each position is uniform on $[-R,R)$. Sorting preserves this symmetric expression. Independence turns the mean cross term into the squared modulus of the single-level characteristic function. Thus for this model

$$
\mathbb E K(t)=\tfrac12\left[1+\left(\frac{\sin(Rt)}{Rt}\right)^2\right],
\qquad \mathbb E K(0)=1.
$$

| Time (1/E) | Eight-draw mean | Deletion SE | Retained | Point / SE | Population mean |
|---:|---:|---:|---:|---|---:|
| 0 | 1 | 0 | 8 | ok / ok | 1 |
| 0.3 | 0.753960861725468 | 0.091918172166597 | 8 | ok / ok | 0.646354816075166 |
| 1 | 0.638374840719974 | 0.100279322455050 | 8 | ok / ok | 0.501084347508802 |

The sample power falls by about 0.362. The population drop is about 0.499. Each comparison has its own check. For the sample, average the eight cosine squares and divide their sample SD by $\sqrt{8}$ for this mean's SE. For the prediction, evaluate the uniform integral. Finite samples fluctuate. These errors describe the sample estimator and carry no coverage guarantee. At $t=1$ the sample mean exceeds the prediction by about $0.13729$. See [how to assess agreement](guide/Evidence.md#assessing-agreement) before drawing a conclusion from that difference.

With just **one doublet**, $|2e^{-iet}/2|^2=1$ for every realization, so the ordinary error is exactly zero. Random phases can still give connected power. Try the [single-doublet normalization check](guide/Rows.md). Connected power centers the complex trace across draws. A [Gaussian window](guide/Closed.md#spectral-power) changes the argument to $t/g$ and the normalization to the pooled squared-weight convention. Neither convention changes the physical clock for state evolution.

## A change on the same Hamiltonian

Prepare basis state 1 of a four-dimensional GUE Hamiltonian. What happens to the probability of returning to it between $t_1=0.25$ and $t_2=0.75$? For each Hamiltonian compute both probabilities. The statistic averages $P_r(t_2)-P_r(t_1)$ on the same draws. Its variance for $n$ independent complete pairs is

$$
\operatorname{Var}(\overline{P_2-P_1})=
\frac{\operatorname{Var}(P_2)+\operatorname{Var}(P_1)-2\operatorname{Cov}(P_2,P_1)}{n}.
$$

The [state request](guide/examples/states.py) sets physical times `(0, 0.25, 0.75, 1)`. Zero-based `contrasts=[[2,1],[1,2]]` asks for both signs up front. The same `PY`, `PROJECT` and `LAB` suffice. Each family creates its own new directory on `run`.

~~~bash
set -euo pipefail
bash guide/python.bash guide/examples/states.py run "$LAB"
bash guide/python.bash guide/examples/states.py reopen "$LAB"
~~~

Read `delta_survival`. Pair 0 gives −0.484529 with descriptive SE 0.091876, and pair 1 gives +0.484529 with the same SE. Both retain all nine draws. The two survival means are 0.654448 and 0.169919. Their separate SEs, 0.042718 and 0.061968, give 0.075266 if combined as independent. Here the estimated covariance of the means is −0.00138816. Accounting for it raises the SE to 0.091876.

The plotted ordinate is **survival itself**. The measured spectral reference was requested with the statistic. On reopen, the example demonstrates rejection of a compact parent as an external calibration, then attaches an analytical survival prediction with `reference=None`. The rejection message is expected.

Keep `states/results` and `states/parent.txt`. Each reopen writes a new `states/view-…` with `states.csv`, `theory.csv` and `survival.png`. The [shared driver](guide/examples/workflow.py) verifies the readback and reconciles the completion receipt. A CSV or figure alone cannot reopen the calculation.

## Choose the next calculation

| Reader question | Where to go |
|---|---|
| How do I run and interpret each family? | [Seven further measurements and a missing error](guide/Walkthrough.md) |
| What can I keep, recover, plot or export? | [Working with results](guide/API.md) · [Temporary rows, continuation and pooling](guide/Rows.md) |
| Which selector, key or prediction applies? | [Spectra and states](guide/Closed.md) · [Widths and poles](guide/Widths.md) · [Scattering and delays](guide/Channels.md) |
| What does the frame or approximation assume? | [Physical framework and references](guide/Physics.md) · [Numerical limits](guide/Channels.md#numerical-limits) |
| How do I plan a count or justify an interval? | [Timing, calibration and supported claims](guide/Evidence.md) |
| What is the precise call signature? | [Public signatures](guide/Signatures.md) · [Curve keys in the examples](guide/Keys.md) |

RMTPy is available under the MIT License. Copyright © 2025 Joshua Leeman. The license text accompanies the configured checkout.
