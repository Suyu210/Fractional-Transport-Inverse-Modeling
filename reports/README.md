# Results and interpretation

The project asks whether a fractional transport or memory term adds identifiable information beyond a four-continuum integer model. The answer depends on the model, the observation channel and the comparison protocol. The archived results support a useful reduced temporal model and several numerical prototypes; they do not establish a fractional transport law or improved field forecasting for the complete reservoir model.

The [coverage ledger](coverage.md) lists every substantive experiment family, its baselines, failed alternatives and unfinished questions. The [archive manifest](archive/manifest.json) records file provenance and public-file hashes.

## Spatial transport: compare on equal terms

The main corrected-formula experiment uses a common 10 × 6 grid, fits three shared parameters in the integer model, freezes them, and adds only three spatial orders in each fractional candidate. Seventeen observations at or before day 800 determine the fit; eight later observations are excluded from that run's fitting and order selection. Production RMSE is in units of 10⁵ m³/day.

| Model | Counted parameters | Training RMSE | Training AICc | Later-period RMSE |
|---|---:|---:|---:|---:|
| Integer | 3 | 0.13523158 | −60.1799 | 0.22139960 |
| Fractional diffusion + NF transport | 6 | 0.13521999 | −47.6290 | 0.22139841 |
| Full spatial fractional candidate | 6 | 0.13522492 | −47.6277 | 0.22139985 |

The diffusion + NF candidate improves later-period RMSE by about **0.000535%**. All tested order combinations lie within 1% of their family's minimum training SSE. Shared-parameter optimization reaches its evaluation budget, and the preferred orders change between passes while the predictions barely change. These are conditional fits to a weakly informative inverse problem. See the [full metrics and order search](archive/barnett_knudsen_fixed_strict_20260815/rerun_metrics.json), [first pass](archive/barnett_knudsen_fixed_strict_20260815/rerun_metrics_pass1.json) and [observation-level predictions](archive/barnett_knudsen_fixed_strict_20260815/predictions_at_observations.csv).

The public-version checks [recomputed RMSE, MAE and SSE](tables/strict_metrics_recomputed.csv) from those archived predictions and produced a [comparison figure](figures/strict_comparison.png). This verifies the reported arithmetic and displays the saved predictions; it is not a new parameter optimization.

An earlier comparison appeared to improve training RMSE from 0.188415 to approximately 0.133984 after moving to a finer grid. A [well-index control](archive/well_index_control/fair_integer_control_results.json) lets the integer model refit the same well connection on that grid and reaches **0.133983**. Unequal calibration permissions can therefore account for the apparent advantage in this control. This control deliberately inherits the older positive-exponent Knudsen closure; its absolute errors must not be pooled with the corrected-formula table above.

## Temporal memory: distinguish compression from physical identification

The reduced relaxation experiment compares single exponential, biexponential and Caputo models using the same log-rate objective. Across three rolling forecast windows, the pooled log-RMSE is 0.903451, 0.293767 and **0.266534**, respectively. Caputo improves on the biexponential by about 9.27% with one fewer parameter, but loses the final window. A profile, 120 block-bootstrap replicates, 720 synthetic positive/negative controls and a time-step study support this development result. See the [reduced-model evidence](archive/fractional_value_validation_20260816/validation_results.json) and [rolling predictions](archive/fractional_value_validation_20260816/rolling_predictions.csv).

That gain does not carry over to the complete four-continuum model. When Caputo memory acts only in dynamic kerogen adsorption while ordinary total mass conservation is retained, the [complete-PDE comparison](archive/ke_time_memory_pde_20260816/ke_time_memory_pde_results.json) fails against the strongest integer alternatives. A later [staged experiment](archive/time_fractional_staged_20260818/time_fractional_staged_results.json) fixes the spatial operators, shared parameters and well index, then selects one temporal order under two spatial conditions. Both order profiles favor **α = 1** once the integer endpoint is included.

Synthetic pressure-step desorption can distinguish the chosen Caputo truth at the specified noise levels: the main positive selection rate is 95%, and integer false selection is 4.17%. The synthetic new-well/pressure design fails its discrimination gate. These experiments assess possible measurements; there are no real independent desorption, pressure or new-well observations in this evidence set.

## Spatial resolution and finite interaction lengths

An [operator and production grid study](archive/spatial_grid_direction_20260816/grid_direction_results.json) finds that coarse grids attenuate isolated nonlocal operator differences. In the complete model, however, the fractional production signal remains much smaller than ordinary grid changes. Refining the full domain does not produce a useful predictive gain in this setup.

The [finite-range and local-refinement experiments](archive/spatial_mechanism_direction_20260816/spatial_mechanism_results.json) test a different question: whether spatial observations can distinguish a finite interaction range and whether local degrees of freedom preserve fracture-channel responses. Fixed-grid synthetic pressure data identify the candidate family, and local graph refinement improves on coarse baselines. A minimal global piecewise-constant projection performs poorly and is retained as a failed alternative.

The stronger [independent-grid follow-up](archive/spatial_scale_stability_20260817/spatial_scale_stability_results.json) qualifies that success. Model-family selection remains reliable on medium, fine and local grids, but the recovered order and range are biased: a truth of `s = 1.35, ℓ = 40 m` leads to `s = 1.70, ℓ = 20 m` on the fine and local grids. Local refinement uses 42.62% of the fine-grid degrees of freedom and reproduces its behavior economically; it also reproduces its bias. This is a linear graph-transport prototype, not adaptive meshing of the complete nonlinear four-continuum PDE.

## How to read the evidence

- **Development data:** the 25 Barnett observations are approximately digitized from a published figure; [the data record](../data/README.md) identifies the immediate source and remaining provenance limitations. Later observations were excluded from particular fits, but the complete series influenced subsequent project development. They are not an independent project-level confirmation set.
- **Observation model:** the corrected strict table uses information criteria computed from linear-rate SSE. Reduced-memory and NF-profile experiments use log-rate SSE. Their AICc values answer different likelihood questions and must not be directly ranked against one another. Shared parameters are locked rather than jointly refitted for every strict candidate, so those information criteria are conditional comparisons; temporal residual dependence is another limitation.
- **Numerical checks:** conservation, constant-state preservation and exact integer endpoints are useful implementation checks. They do not by themselves prove continuum convergence, variable-coefficient stability or field validity.
- **Historical results:** the earlier [21/4 comparison](archive/barnett_1600day_strict_control/barnett_1600_strict_control_metrics.json) uses day 1240 as its split. The [Figure 2 reproduction](archive/historical_figure2/figure2_reproduction_metrics.json) checks forward curves at rounded historical parameters. Neither replaces the corrected 17/8 protocol.
- **Reproduction status:** these archives preserve earlier project validation runs. The full experiment suite has not been rerun for this public-version preparation. Original embedded source hashes identify the source files used then, not the reorganized package. The manifest distinguishes source bytes from public bytes where private path fields were sanitized. Current package tests and small forward checks are separate from reproducing every archived optimization and Monte Carlo run.

The evidence supports continuing work on identifiable observables, conservative algorithms and controlled comparisons. It does not support treating a fitted order as a measured rock property or attributing a historical fitting improvement to nonlocal physics without the corresponding controls.

See [validation of this edition](local_validation.md) for freshly executed checks and their limits. Historical figure legends retain the terminology used in their original run: "blind holdout" means exclusion from that fit, and "independent" in synthetic figures means a synthetic control or observation channel. Neither denotes independent real field confirmation.
