# From levels to channels

[README](../README.md) · [API](API.md) · [Timing and statistical claims](Evidence.md)

The opening examples measure an unwindowed trace and a paired survival change. Here the question determines which fields to measure. Every link below opens a complete request with its own model. The [driver](examples/workflow.py) binds each request to a separate compact store. Use the [three exported paths](../README.md#measure) from the README directory. No earlier results are needed. Each `run` needs an unused family name under `LAB`. For a second trial choose a fresh lab.

~~~bash
set -euo pipefail
for family in spectra widths resonances transmission correlations enhancement delays
do
    bash guide/python.bash "guide/examples/$family.py" run "$LAB"
    bash guide/python.bash "guide/examples/$family.py" reopen "$LAB"
done
~~~

Each pair of processes saves nine independent indexed GUE draws as a summary, verifies it and reads it back. The saved ID is in `LAB/family/parent.txt`. You can repeat a single `reopen` with the same paths. The numbers below are checkpoints for these inputs, rounded for reading. Each selected point and error has status `ok`, retained 9.

| Question and request | Curve and location | Mean or estimate ± descriptive SE | What to check next |
|---|---|---|---|
| [Can a window make the trace fluctuate at zero?](examples/spectra.py) | `connected` at 0.25 | 0.004758 ± 0.002361 | Look also at zero. Gaussian total weight varies. This raw window has no bulk overlay. |
| [How much survives?](examples/states.py) | `delta_survival` pair 0 | −0.484529 ± 0.091876 | [Run from the README](../README.md#a-change-on-the-same-hamiltonian). The plot shows survival, the printed value a difference. |
| [How broad are closed projections?](examples/widths.py) | `density` at 0.375 | 0.888889 ± 0.702728 | The fitted mean changes on deletion. Check mass outside the bins. |
| [Where does decay enter?](examples/resonances.py) | `opening1_poles_ordinary` at 0.25 | 0.552010 ± 0.025629 | Compare centers and poles. At opening 0 the contact vanishes. |
| [How does stronger coupling affect channel 0?](examples/transmission.py) | `delta_T_0` at zero energy | 0.138191 ± 0.022805 | Compare openings 1 and 0 on common draws, retaining their covariance. |
| [Which amplitude is conjugated?](examples/correlations.py) | `m0_normal_0_real` at zero gap | 0.010580 ± 0.042579 | Inspect the imaginary part and both signed gaps for the 01,12 order. |
| [Does direction matter?](examples/enhancement.py) | `difference_0` at zero gap | −0.696703 ± 0.419590 | Check `difference_1`, the denominator and group sensitivity. A ratio can be unstable. |
| [What is the mean delay per channel?](examples/delays.py) | `m0_mean` at zero energy | 1.756379 ± 1.112887 | The trace is divided by two channels. Rare narrow resonances can dominate. |

## Read a missing error

Use the same paths with an unused `two-draw` directory name. [This example](examples/small_sample.py) imports the transmission request from its neighboring file and changes the count to two. Keep the example directory together.

~~~bash
set -euo pipefail
bash guide/python.bash guide/examples/small_sample.py "$LAB"
~~~

At energies −0.25, 0 and 0.25 the first opening gives `m0_T_0` ≈ 0.011720, 0.009964 and 0.011429. Each point uses both Hamiltonians and has `status="ok"`. Deleting either leaves only one Hamiltonian. A distinct-pair estimate then cannot be recomputed. Every `se` is `None`, every `se_status` is `insufficient_deletions` and the corresponding error cells in `two-draw/two.csv` are blank. Compare the measured **zero** SE at the origin of the [first example](../README.md#read-the-difference).

The independent unit is the Hamiltonian. Averaging over levels, channels or probes within a draw does not increase the independent count. The [selector reference](Closed.md) starts with levels, then follows the same system into [openings](Widths.md) and [ordered scattering](Channels.md).
