`scattering_reference.json` contains outputs captured from the pre-refactor
NumPy evaluator, before changing its numerical implementation. Both evaluators
were explicitly evaluated at order 64, with outer tolerances `atol=1e-7` and
`rtol=1e-6`, without automatic order doubling. Complex values are stored as
`[real, imaginary]` pairs. Densities exclude absorption damping; complete curves
include it. Capture timings exclude density/inner-quadrature setup.

The cases cover mixed, weak, ideal, unequal, many-channel, absorbing, and closed
inputs. The density samples straddle the GOE coordinate boundary and extend to
large outer coordinates. Do not regenerate these expectations with the compiled
implementation being tested.

SHA-256 of the original evaluator source:
`9d58e47586346fdb137f7ca83d2bb6090594c284f3caf6ac0e9f9a329836910d`.
