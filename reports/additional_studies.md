# Additional studies of transport parameters and model extensions

These studies explore parameter sensitivity, temporal relaxation, spatial resolution, and informative observations around the four-continuum research program. The [manuscript case](README.md) reports spatial Riesz history matching with the positive-exponent Knudsen convention and recalibrated well-index factors. The experiments below use their own assumptions and comparison protocols; their numerical values belong to those studies.

The [complete experiment index](coverage.md) links all saved results and configurations. Their provenance is recorded in the [archive manifest](archive/manifest.json). Parameter controls, memory models, and synthetic spatial experiments each provide a different way to develop the model and its inverse problem.

## 1. Sensitivity to the well connection

An earlier comparison lowered training RMSE from **0.188415** to approximately **0.133984** after moving to a finer grid and refitting the fractional model. The integer model had not received the same calibration freedom. In the [well-index control](archive/well_index_control/fair_integer_control_results.json), refitting its well connection on that fine grid reached **0.133983**.

This control quantifies the response to recalibrating the well connection. Physically, the well index changes extraction and the subsequent reservoir state, rather than merely scaling a plotted curve. Grid resolution and well calibration therefore belong in the comparison design.

This control uses the earlier positive-exponent Knudsen closure. Its absolute errors remain separate from the corrected model below.

## 2. Spatial-order response under a fixed-parameter protocol

This additional experiment uses a common 10 × 6 grid and a negative porosity exponent in the Knudsen closure, distinct from the manuscript Eq. (13). It fits three shared parameters in the integer model, freezes them, and searches three spatial orders in each fractional candidate. Seventeen observations through day 800 determine the fit; eight later observations are excluded from that run's fitting and order selection. Production RMSE is in units of $10^5~\mathrm{m}^3/\mathrm{day}$.

| Model | Counted parameters | Training RMSE | Training AICc | Later-period RMSE |
|---|---:|---:|---:|---:|
| Integer | 3 | 0.13523158 | −60.1799 | 0.22139960 |
| Fractional diffusion + NF transport | 6 | 0.13521999 | −47.6290 | 0.22139841 |
| Full spatial fractional candidate | 6 | 0.13522492 | −47.6277 | 0.22139985 |

The diffusion + NF candidate improves later-period RMSE by about **0.000535%**. All tested order combinations lie within 1% of their family's minimum training SSE. The preferred orders change between calibration passes while the predictions barely move; common-parameter optimization also reaches its evaluation budget. The resulting shallow objective surface characterizes the conditional order sensitivity; AICc selects the integer model under this protocol.

![Corrected spatial comparison and prediction differences](figures/strict_comparison.png)

*These are the saved corrected-model predictions. [RMSE, MAE, and SSE](tables/strict_metrics_recomputed.csv) were reconstructed from the observation-level data; the figure does not add a new optimization.*

The [final metrics and order search](archive/barnett_knudsen_fixed_strict_20260815/rerun_metrics.json), [first pass](archive/barnett_knudsen_fixed_strict_20260815/rerun_metrics_pass1.json), and [25 predictions](archive/barnett_knudsen_fixed_strict_20260815/predictions_at_observations.csv) show how this conclusion follows from the calculation. The earlier [21/4 comparison](archive/barnett_1600day_strict_control/barnett_1600_strict_control_metrics.json), split at day 1240, uses a different protocol. [Figure 2 reproduction](archive/historical_figure2/figure2_reproduction_metrics.json) checks the historical forward curves at rounded parameters.

## 3. Temporal relaxation and coupled adsorption

A small relaxation model asks whether one memory order can summarize a wide range of decay times. Single exponential, biexponential, and Caputo models were fitted with the same log-rate objective. Across three rolling forecast windows:

| Reduced model | Parameters | Pooled log-RMSE |
|---|---:|---:|
| Single exponential | 2 | 0.903451 |
| Biexponential | 4 | 0.293767 |
| Caputo relaxation | 3 | **0.266534** |

Caputo improves on the biexponential by about **9.27%**, using one fewer parameter. It wins two windows and loses the final one. An order profile, 120 block-bootstrap replicates, 720 synthetic positive/negative controls, and a time-step study support this development comparison.

![Rolling reduced-memory comparisons](figures/memory_comparison.png)

The [reduced-model record](archive/fractional_value_validation_20260816/validation_results.json) and [rolling predictions](archive/fractional_value_validation_20260816/rolling_predictions.csv) retain the individual windows and controls.

The complete model already contains several coupled storage and exchange processes. Adding Caputo kinetics to kerogen adsorption consequently asks a harder question: does memory help after those processes are explicitly represented? Ordinary total mass conservation is retained while the adsorption populations carry the memory.

The [full-PDE comparison](archive/ke_time_memory_pde_20260816/ke_time_memory_pde_results.json) identifies integer kinetic controls with slightly smaller prediction errors than the tested Caputo case. A later [staged experiment](archive/time_fractional_staged_20260818/time_fractional_staged_results.json) fixes the spatial operators, shared parameters, and well index, then profiles one temporal order under two spatial conditions. **Both same-timescale profiles minimize training log SSE at $\alpha=1$** once the integer endpoint is included; AICc favors instantaneous equilibrium. A useful compressed description of decline is thus compatible with integer dynamics in a more explicit model.

The measurement question remains useful. In synthetic pressure-step desorption, the main Caputo-truth selection rate is **95%**, with **4.17%** false selection under integer truth. The synthetic new-well/pressure design fails its discrimination criterion. Those outcomes suggest a specific measurement design to investigate, while showing that adding pressure observations alone does not guarantee useful separation.

## 4. Spatial observations, resolution, and local models

The [operator and production grid study](archive/spatial_grid_direction_20260816/grid_direction_results.json) starts with a plausible explanation for the weak spatial signal: a coarse grid may suppress nonlocal effects. Isolated operator tests confirm that suppression. In the complete model, however, the fractional production signal remains much smaller than ordinary grid changes. Uniform refinement does not recover a useful prediction gain in this setup.

The computational cost helps explain the next step. Measured integer solves rose from **2.52 s** on 5 × 3 cells to **97.64 s** on 15 × 9 cells; the archived empirical runtime exponent against state count is about **1.52**. A power-law fit to those runs gives rough per-solve projections of **2.4 min** at 20 × 12, **19.5 min** at 40 × 24, and **160 min** at 80 × 48. These are extrapolations from the original environment, not measured larger-grid benchmarks or asymptotic complexity bounds.

Resolving a 15 m length with at least three cells in each direction requires about 110 × 29 cells over the 550 m × 145 m domain: **12,760 density states**. One dense double-precision Jacobian alone would occupy about **1.30 GB**, before factorization and working arrays. The current BDF path supplies no sparse Jacobian. The [recorded grid runs](archive/spatial_grid_direction_20260816/production_grid_runs.csv) therefore support studying more informative observations and selective resolution before committing to uniform full-PDE refinement.

The [finite-range and local-refinement experiments](archive/spatial_mechanism_direction_20260816/spatial_mechanism_results.json) turn to that question. Fixed-grid synthetic pressure data distinguish a finite-interaction candidate family. Local graph refinement preserves fracture-channel responses better than coarse baselines; a minimal global piecewise-constant projection performs poorly.

![Synthetic spatial selection and parameter recovery](figures/spatial_inference.png)

The [independent-grid follow-up](archive/spatial_scale_stability_20260817/spatial_scale_stability_results.json) then places the truth and inverse models on different grids. Family selection remains reliable on medium, fine, and local grids, but the fitted parameters are biased:

| Quantity | Synthetic truth | Fine-grid recovery | Local-grid recovery |
|---|---:|---:|---:|
| Spatial order | 1.35 | 1.70 | 1.70 |
| Interaction range | 40 m | 20 m | 20 m |

Local refinement uses **42.62%** of the fine-grid degrees of freedom and reproduces its behavior at lower cost. It also reproduces its bias. Selecting the right family and approximating a fine-grid solution efficiently are useful results; recovering the physical order and range is an additional requirement that this construction fails.

These spatial experiments use a linear graph-transport prototype. They motivate a grid-consistent continuous finite-range operator and better spatial observations; they do not constitute adaptive meshing of the complete nonlinear four-continuum PDE.

## Data, objectives, and reproduction

The field-development sequence contains 25 approximately digitized Barnett observations. Although later points are excluded from individual fits, the complete sequence has informed subsequent project development. No real independent desorption, pressure, or new-well observations accompany it. [Data provenance](../data/README.md) gives the immediate source and missing measurement information.

The strict spatial table uses linear-rate SSE for its information criteria. Reduced-memory and NF-profile studies use log-rate SSE, so their AICc values cannot be ranked against the strict table. Locked common parameters make the strict comparisons conditional on their calibration, and temporal dependence limits an independent Gaussian-error interpretation. [Evaluation](../docs/04_evaluation.md) gives the parameter counts and assumptions.

The archive preserves the original optimization and Monte Carlo runs. [Numerical verification](numerical_verification.md) records the repeated checks: package tests, a small coupled solve, exact saved-parameter forward reproduction in the tested environment, metric reconstruction, and a complete rerun of the spatial-scale study. The remaining full suites were not repeated. Constant preservation, mass balance, and integer endpoints test the implementation; continuum convergence and physical confirmation remain separate questions.

These studies define three concrete directions for further model development: separate order sensitivity from common-parameter compensation, define a finite-range operator consistently across grids, and collect observations that resolve the proposed mechanism. Each direction follows from a measured response, parameter-sensitivity result, or numerical-resolution requirement.
