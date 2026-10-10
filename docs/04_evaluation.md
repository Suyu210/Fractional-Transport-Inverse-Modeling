# Evaluation: the paper comparison and its extensions

The paper evaluates three spatial transport configurations through one Barnett production-history match. Its reported parameters, fit metrics, and Figure 2 form the primary result. Additional studies examine parameter compensation, temporal memory, spatial resolution, and the observations needed to distinguish mechanisms. Each comparison retains its own constitutive convention, parameter permissions, data role, and numerical settings.

## 1. Paper history matching

The paper uses the 17 approximately digitized production observations through day 800, a 10 × 6 grid, closed outer boundaries, and constant well pressure. Its Eq. (13) uses the positive one-third porosity power in the Knudsen coefficient. Bounded trust-region reflective least squares first estimates NF permeability, NF porosity, and well index in the integer model. Each fractional model retains the NF permeability and porosity, and estimates three spatial orders together with its own well index, using five order starting points.

| Paper model | SSE | RMSE ($10^5~\mathrm{m}^3/\mathrm{day}$) | $R^2$ | AIC |
|---|---:|---:|---:|---:|
| Integer-order | 0.60601 | 0.18881 | 0.89839 | −50.67933 |
| Diffusion-fractional | 0.30106 | 0.13308 | 0.94952 | −56.57206 |
| Diffusion-and-pressure-fractional | 0.30106 | 0.13308 | 0.94952 | −56.57205 |

These are the delivered manuscript's Table 3 values. The paper reports a **29.52% reduction in RMSE** and **50.32% reduction in SSE** for the fractional configurations. Their nearly coincident fits show that adding fractional matrix-pressure transport gives essentially the same history match as the diffusion-fractional configuration for this case. The improvement belongs to the stated calibration of orders and well index. The fit addresses the first 800 days; later-time prediction is a separate research question.

The [paper results](../reports/README.md) connect Table 2, Table 3, and the production curves. [Paper reproduction](../experiments/reproduce_paper.py) runs the three forward models at the rounded Table 2 parameters. Its default maximum BDF step is the manuscript's 2 days; `--max-step 5` replays the archived Figure 2 reconstruction. Both use `rtol=3e-5` and `atol=1e-7`. The resulting metrics are reported separately from the paper values, preserving the distinction between a rounded-parameter calculation and the reported precision of the manuscript table. These forward runs reproduce the parameter-to-curve calculation; the complete multistart optimization remains a separate computation.

## 2. Data roles in additional studies

The complete development sequence consists of 25 approximately digitized gas-rate observations. Supplemental studies use 17 points through day 800 and eight later points, the last at day 1550, with a simulation horizon of day 1600. All 25 points have influenced the broader development process. The later eight therefore provide a development holdout when excluded from one fit. This 17/8 design is distinct from the paper's history-match table.

Reduced-model rolling experiments use successive cutoffs at days 390, 770, and 1100, with subsequent windows extending to days 770, 1100, and 1600. These test temporal extrapolation within the same development sequence; cross-well generalization remains a further evaluation task.

For spatial mechanisms, synthetic pressure and tracer responses provide known truth for measuring model-selection accuracy, false selections, and parameter-recovery error. Held-out sensors assess prediction in additional observation channels within each synthetic experiment. Independent field measurements would provide a separate physical test.

Two supplemental comparison designs answer complementary questions:

| Design | Parameter permissions | Supported question |
|---|---|---|
| Conditional mechanism increment | Same grid, common parameters, well index, initial/boundary conditions, and numerical settings; vary only the selected mechanism | What does the added mechanism change on this fixed baseline? |
| Model-family comparison | Same data, priors/bounds, optimization permissions, and comparable search budget for every family | What fit and prediction can each family reach under the stated search? |

The first measures a mechanism's increment conditional on the fixed baseline and its calibration uncertainty. The second measures the combined performance of each calibrated family, including parameter compensation. Changing from a coarse integer grid to a fine fractional grid while refitting the well index combines spatial-order, resolution, and well-coupling effects.

## 3. Metrics and parameter accounting

For observation residuals $e_r$, use:

```math
\mathrm{SSE}=\sum_{r=1}^{N}e_r^2,
\qquad
\mathrm{RMSE}=\sqrt{\mathrm{SSE}/N}.
```

Linear production RMSE is reported in units of $10^5~\mathrm{m}^3/\mathrm{day}$. Log-rate RMSE is dimensionless and emphasizes relative differences. Log residuals use positive rates or a stated numerical floor. Each result retains the residual scale used in its fitting objective.

The paper reports SSE, RMSE, $R^2$, and AIC. $R^2$ uses the observed mean as its reference. Table 3 follows the manuscript's AIC counting convention, $K=3$ for the integer model and $K=6$ for each fractional model:

```math
R^2=1-\frac{\mathrm{SSE}}{\sum_{r=1}^N(q_r^{obs}-\bar q^{obs})^2},
\qquad
\mathrm{AIC}=N\log(\mathrm{SSE}/N)+2K.
```

Additional studies also report AICc and BIC using their own stated parameter counts:

```math
\begin{aligned}
\mathrm{AIC}&=N\log(\mathrm{SSE}/N)+2K,\\
\mathrm{AICc}&=\mathrm{AIC}+\frac{2K(K+1)}{N-K-1},\\
\mathrm{BIC}&=N\log(\mathrm{SSE}/N)+K\log N,
\qquad N\gt K+1.
\end{aligned}
```

These criteria use the stated residual/likelihood convention and count the selected model parameters; the stored convention excludes a separate estimated noise-variance parameter. Serial dependence and digitization uncertainty qualify the independent Gaussian-error assumption. Comparisons use a common residual scale, since linear SSE and log SSE define different likelihood calculations.

For 17 observations, the AICc correction is approximately 1.85 at $K=3$ and 8.40 at $K=6$. These corrections apply to the supplemental comparisons; the paper's Table 3 reports AIC. Parameters inherited from an earlier fit still carry information estimated from the data, so the records distinguish active search dimensions from data-determined parameters. The dynamic-memory studies condition on common physical parameters and retain the inherited time scale in the memory-family count.

Additional diagnostics include curve differences, cumulative mass error, scaled nonlinear residuals, parameter profiles, singular values, selection frequency, false-positive frequency, and computational cost. Bootstrap sign consistency is assessed alongside effect size and numerical error, since a consistent difference can still be very small.

## 4. Numerical verification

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

The spatial screen changes cell shape, well placement, and equivalent well radius across grids. It measures the combined resolution response under those settings, with refitting able to absorb part of the change. Operator responses on prescribed Gaussian fields are reported separately from full-PDE production responses. Formal grid convergence requires a fixed physical problem and a consistent refinement sequence.

Finite-range tests express interaction lengths in physical units across grids. Relating the discrete truncation/tempering construction to a fixed continuous operator remains open. Recovery is assessed by both stability across grids and agreement with the known generating parameters.

## 5. Additional experimental questions

The additional investigations develop the model along three directions: isolating parameter effects, testing alternative storage dynamics, and designing spatial observations. Their outcomes are collected in [additional studies](../reports/additional_studies.md). The [numerical verification record](../reports/numerical_verification.md) identifies which archived calculations have been repeated with the packaged solver.

| Group | Design and observations | Result and scope |
|---|---|---|
| Paper Figure 2 parameter reproduction | Three spatial configurations; forward reproduction from rounded manuscript parameters | Direct traceability between the paper's Table 2, solver, and plotted history match; reported separately from the following supplemental experiments |
| Well-index fairness control | Fine-grid integer model with well-index refitting, compared within that control run | Well coupling accounts for much of the fitting gain under this control's own model and calibration settings |
| Corrected Knudsen strict comparison | Negative-exponent closure; common parameters fitted once, then fixed; three additional orders; 17/8 split | Conditional spatial increment with 3 versus 6 counted parameters; budget-limited common fit |
| Reduced memory and NF-only study | Single exponential, two exponentials, and Caputo; rolling windows, profiles, block bootstrap, synthetic controls; fixed-common NF profile and SVD | Reduced long-tail representation and full-PDE spatial sensitivity are separate findings |
| Operator and full-PDE grid screen | Localized Gaussian fields on increasingly fine grids; NF orders on five full-PDE grids | Resolved operator contrasts coexist with very small changes in well production |
| Finite-range and local-refinement prototypes | NF-only full-PDE screen; linear pressure/tracer graph experiments; global aggregation and local retention | Local retention improves channel responses; global piecewise-constant closure represents their gradients poorly |
| Independent-grid scale recovery | Separate truth grid, several inversion grids, unseen sensors and later times, finite/global positive and negative controls | Successful family selection accompanies biased order and length estimates across inversion grids |
| Full-PDE sorption memory | Integer and Caputo adsorption populations; numerical checks, parameter probes, synthetic desorption and new-well/pressure experiments | Integer kinetic controls perform slightly better in the full PDE; desorption and joint new-well/pressure designs have different discrimination outcomes |
| Staged fixed-space memory | All-integer space and fixed NF order; same common parameters and well index; five noninteger orders plus strong integer baselines | Isolates one temporal order and tests whether an interior noninteger optimum survives |

The synthetic joint new-well/pressure design did not reliably distinguish Caputo from integer sorption kinetics. Controlled pressure-step desorption performed better for that temporal question. Spatial-pressure and tracer arrays address a different question: selecting spatial transport families under their own generating models and sensor designs.

## 6. Additional sensitivity and uncertainty studies

Existing common-parameter sensitivity uses central differences of training log production with respect to the base-10 logarithms of NF permeability, NF porosity, and well index. The archived singular values are approximately 4.4891, 3.1847, and 0.05773, with condition number 77.76. The matrix has full algebraic rank and a comparatively weak third direction. It describes local parameter sensitivity at the fitted point; noise-scaled recovery and global identifiability remain further questions.

Reduced-memory uncertainty includes fixed-order profiles and a circular time-block bootstrap. Staged full-PDE evaluation also includes paired resampling of the eight late residuals. These schemes describe uncertainty within one development sequence under their respective resampling assumptions. Reservoir-to-reservoir variation and confirmation on independent measurements require additional data.

The conditional-order sensitivity projection proposed in [methods](03_methods.md) is an open experiment. It would measure the directions added by order-response columns beyond the common-parameter sensitivity space, using noise scaling, one-sided perturbations near order bounds, and profiles to address nonlinearity.

## 7. Further measurement and numerical development

Four complementary evaluations organize the next steps:

1. **Numerical correctness:** the implementation respects its stated algebraic properties and numerical tolerance.
2. **Synthetic detection:** it distinguishes both matching positive truth and a strong negative control under specified noise and observations.
3. **Development value:** it improves an appropriate prediction task by more than numerical uncertainty and a predefined materiality threshold.
4. **Physical confirmation:** a frozen method succeeds on independent measurements that can distinguish the proposed mechanism.

The completed studies separate these outcomes. Synthetic finite-range family selection succeeds while cross-grid order and length estimates remain biased. Local refinement approximates the fine-grid response at lower cost and retains that response's parameter bias. Reduced Caputo dynamics improve pooled rolling prediction, while the fuller four-continuum comparisons favor integer sorption controls under the tested settings.

Further work includes a continuous boundary/operator definition for the finite-range construction, forward grid convergence for a fixed physical problem, conditional-order information analysis, stronger provenance for the field scenario and constitutive source, and independent measurements. Controlled pressure-step desorption targets temporal kinetics; spatial pressure/interference or tracer responses target spatial transport. Sensor locations, sampling schedules, and noise levels determine how well each design separates the candidate mechanisms.

The [paper results](../reports/README.md) present the manuscript comparison, while [additional studies](../reports/additional_studies.md) retain the full set of subsequent experiments and outcomes. Execution dates and reproduction details are recorded in [numerical verification](../reports/numerical_verification.md).
