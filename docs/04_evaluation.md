# Evaluation: what would count as evidence for a mechanism?

A useful mechanism must change an observable response by more than discretization error, remain useful against equally calibrated alternatives, and survive measurements capable of distinguishing it. The comparisons therefore specify the model version, observations, fitted parameters, objective, grid, integration settings, and selection rule. [Results](../reports/README.md) report the outcomes; [experiments](../experiments/README.md) gives the execution instructions.

## 1. Data roles and comparison conditions

The historical development sequence consists of 25 approximately digitized gas-rate observations. The usual split contains 17 points through day 800 and eight later points, the last at day 1550; the simulation horizon is day 1600. All 25 points have influenced the broader development process. A run may select parameters from the first 17 points and evaluate the next 8, but the latter must not be described as a never-seen final confirmation set.

Reduced-model rolling experiments additionally use successive cutoffs at days 390, 770, and 1100, with subsequent windows extending to days 770, 1100, and 1600. These test temporal extrapolation within the development sequence. They do not provide cross-well generalization.

For spatial mechanisms, synthetic pressure and tracer responses serve a different role: known truth allows model-selection accuracy, false selections, and parameter-recovery error to be measured. A sensor held out from a synthetic fit is an independent observation channel within that synthetic experiment, not an independent field measurement.

Two fair comparison designs answer complementary questions:

| Design | Parameter permissions | Supported question |
|---|---|---|
| Conditional mechanism increment | Same grid, common parameters, well index, initial/boundary conditions, and numerical settings; vary only the selected mechanism | What does the added mechanism change on this fixed baseline? |
| Model-family comparison | Same data, priors/bounds, optimization permissions, and comparable search budget for every family | What fit and prediction can each family reach under the stated search? |

The first is conditional on the fixed baseline, including any uncertainty in parameters previously estimated from the same data. The second permits compensation and therefore cannot attribute all improvement uniquely to fractional order. A coarse-grid integer fit followed by fine-grid fractional and well-index refitting is not an isolated test of spatial fractional transport.

## 2. Metrics and parameter accounting

For observation residuals `e_r`, use:

```math
\mathrm{SSE}=\sum_{r=1}^{N}e_r^2,
\qquad
\mathrm{RMSE}=\sqrt{\mathrm{SSE}/N}.
```

Linear production RMSE is reported in units of `10^5 m^3/day`. Log-rate RMSE is dimensionless and emphasizes relative differences. A log residual requires positive rates or an explicitly documented numerical floor. Linear and log objectives must not be silently exchanged.

The project uses the following working information-criterion convention, with `K` equal to the stated counted model parameters:

```math
\begin{aligned}
\mathrm{AIC}&=N\log(\mathrm{SSE}/N)+2K,\\
\mathrm{AICc}&=\mathrm{AIC}+\frac{2K(K+1)}{N-K-1},\\
\mathrm{BIC}&=N\log(\mathrm{SSE}/N)+K\log N,
\qquad N\gt K+1.
\end{aligned}
```

These values are diagnostics under the chosen residual/likelihood convention, not a substitute for residual modeling. The stored code counts its selected model parameters; this should not be silently replaced by another convention that also counts an estimated noise variance. Serial dependence and digitization uncertainty limit an independent Gaussian-error interpretation. Absolute criteria based on linear SSE and log SSE are not comparable across those objectives.

For 17 observations, the AICc correction is approximately 1.85 at `K=3` and 8.40 at `K=6`. A parameter inherited from a previous fit to the same data is not automatically cost-free. Reports must distinguish the number of parameters actively searched in one stage from the number determined using the data. The dynamic-memory studies use conditional counts for common physical parameters and retain the inherited time scale in the memory-family count.

Useful additional diagnostics include curve differences, cumulative mass error, scaled nonlinear residuals, parameter profiles, singular values, selection frequency, false-positive frequency, and computational cost. A tiny but consistently signed difference may survive bootstrap resampling while remaining too small to matter physically or numerically.

## 3. Numerical verification before interpretation

| Property | Required check | What a pass establishes |
|---|---|---|
| Constant preservation | Apply each spatial operator to a constant field | No spurious transport of a uniform state |
| Closed-domain conservation | Check column sums or internal-face cancellation and paired continuum exchange | No net internal source from spatial transport/exchange |
| Integer spatial limit | Compare order 2 with the local flux construction | Nested local implementation at the same settings |
| Integer memory limit | Compare order 1 with backward-Euler sorption kinetics | Nested integer kinetics at the same time step |
| Integrated mass balance | Compare inventory loss with cumulative extraction, including any supplied boundary flux | A trajectory-level balance within reported tolerance |
| Time discretization | Compare fixed physical parameters on smaller steps/tighter tolerances | Sensitivity to numerical time resolution |
| Spatial discretization | Compare a defined physical model across grids before refitting | Evidence about forward resolution, conditional on geometry and boundary consistency |
| Inverse stability | Refit independently across grids and inspect parameter drift | Whether fitted physical parameters survive discretization changes |

The spatial screening grids are not a formal convergent nested sequence: cell shape, well placement, and the equivalent well radius can change. Fine-grid refitting can absorb these changes. Operator-level differences on prescribed Gaussian fields are therefore reported separately from full-PDE production differences.

Finite-range tests must hold lengths in physical units while the grid changes. The current discrete truncation/tempering construction has not established convergence to one fixed continuous finite-range operator. Grid-stable but incorrect parameters also fail a recovery test.

## 4. Complete map of the experimental questions

The investigations move from an apparent fitting gain to controlled comparisons, then to the observation and resolution requirements for detecting a mechanism. The [numerical verification record](../reports/numerical_verification.md) identifies which archived calculations have been repeated with the packaged solver.

| Group | Design and observations | Interpretation to retain |
|---|---|---|
| Historical spatial fit and figure reproduction | Three spatial configurations; forward reproduction from rounded manuscript parameters | Traceability between parameters, solver, and plotted fit; no isolated causal attribution to order |
| Well-index fairness control | Fine-grid integer model with well-index refitting, compared within that control run | Well coupling can account for much of an apparent fractional fit gain; do not splice its endpoints into another run's ranking |
| Corrected Knudsen strict comparison | Negative-exponent closure; common parameters fitted once, then fixed; three additional orders; 17/8 split | Conditional spatial increment with 3 versus 6 counted parameters; budget-limited common fit |
| Reduced memory and NF-only study | Single exponential, two exponentials, and Caputo; rolling windows, profiles, block bootstrap, synthetic controls; fixed-common NF profile and SVD | Reduced long-tail representation and full-PDE spatial sensitivity are separate findings |
| Operator and full-PDE grid screen | Localized Gaussian fields on increasingly fine grids; NF orders on five full-PDE grids | Resolving an operator difference does not imply a measurable well-output difference |
| Finite-range and local-refinement prototypes | NF-only full-PDE screen; linear pressure/tracer graph experiments; global aggregation and local retention | Spatial observation design and computational approximation, with a retained failure of global piecewise-constant closure |
| Independent-grid scale recovery | Separate truth grid, several inversion grids, unseen sensors and later times, finite/global positive and negative controls | Family selection can succeed while order and length recovery fail |
| Full-PDE sorption memory | Integer and Caputo adsorption populations; numerical checks, parameter probes, synthetic desorption and new-well/pressure experiments | Reduced-model gains do not establish full-model value; synthetic confirmation designs can themselves fail |
| Staged fixed-space memory | All-integer space and fixed NF order; same common parameters and well index; five noninteger orders plus strong integer baselines | Isolates one temporal order and tests whether an interior noninteger optimum survives |

The full-PDE memory experiment includes an unfavorable synthetic new-well/pressure discrimination result. It must not be summarized as though every additional pressure measurement already succeeded. Controlled desorption and spatial-pressure arrays answer different mechanism questions under different synthetic designs.

## 5. Identifiability and uncertainty

Existing common-parameter sensitivity uses central differences of training log production with respect to the base-10 logarithms of NF permeability, NF porosity, and well index. The archived singular values are approximately `4.4891`, `3.1847`, and `0.05773`, with condition number `77.76`. This is full algebraic rank, with a weak third direction relative to plausible noise scales. It is not a proof of structural rank deficiency or unique physical recovery.

Reduced-memory uncertainty includes fixed-order profiles and a circular time-block bootstrap. Staged full-PDE evaluation also includes paired resampling of the eight late residuals. These resampling schemes have different assumptions. Eight observations from one time sequence are not eight independent reservoir experiments, and a development-data interval is not a confirmatory interval.

The conditional-order sensitivity projection proposed in [methods](03_methods.md) has not been executed. A future analysis would ask whether the order-response columns add directions outside the common-parameter sensitivity space. It would need noise scaling, one-sided perturbations near order bounds, and profiles to address nonlinearity.

## 6. From a working solver to a physical explanation

For each mechanism, evidence should progress through four distinct levels:

1. **Numerical correctness:** the implementation respects its stated algebraic properties and numerical tolerance.
2. **Synthetic detection:** it distinguishes both matching positive truth and a strong negative control under specified noise and observations.
3. **Development value:** it improves an appropriate prediction task by more than numerical uncertainty and a predefined materiality threshold.
4. **Physical confirmation:** a frozen method succeeds on genuinely independent measurements that can distinguish the proposed mechanism.

A group can pass one level and fail the next. In particular, synthetic finite-range family selection does not establish accurate cross-grid order/length recovery. A local model that approximates a biased fine-grid model at lower cost passes a computational comparison but does not repair that physical bias. A reduced Caputo prediction advantage does not establish that dynamic sorption memory is needed in the complete four-continuum PDE.

Unresolved work includes a continuous boundary/operator definition for the finite-range construction, forward grid convergence for a fixed physical problem, conditional-order information analysis, stronger provenance for the field scenario and constitutive source, and independent measurements. Proposed observations include controlled pressure-step desorption for temporal kinetics and spatial pressure/interference or tracer responses for spatial transport. Their value must be tested for the actual measurement design, rather than inferred from the label of the data type.

The [results report](../reports/README.md) follows these questions through the experiments, including the comparisons that failed. Execution dates and reproduction details are recorded in [numerical verification](../reports/numerical_verification.md).
