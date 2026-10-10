# Reproducing the paper and running additional studies

Install from the repository root into your preferred Python environment:

```sh
python -m pip install -e ".[test]"
python -m unittest discover -s tests -v
```

The package is intended for an editable checkout: code, data, configurations, and archived evidence stay together. The numerical verification environment uses Python 3.14.3, NumPy 2.4.4, SciPy 1.18.0, and Matplotlib 3.10.9. The dependency ranges in `pyproject.toml` describe compatibility requirements; the [numerical verification record](../reports/numerical_verification.md) identifies the combinations and calculations actually tested.

## Paper: three forward models from Table 2

```sh
python experiments/reproduce_paper.py
```

This evaluates the integer, diffusion-fractional, and diffusion-and-pressure-fractional models at the rounded Table 2 estimates in [paper_parameters.json](../data/paper_parameters.json). It uses the paper's positive one-third Knudsen porosity exponent, a 10 × 6 grid, 17 observations through day 800, and BDF tolerances `rtol=3e-5`, `atol=1e-7`, with the manuscript's maximum step of **2 days**. All physical and numerical scenario inputs are explicit in the configuration.

The output directory is `outputs/paper_reproduction/max_step_2d/`. It contains the 401-point production curves, predictions at the 17 observation times, and `reproduction_results.json`, with calculated metrics, finite-state and nonnegative-rate checks, source/input hashes, environment, and run times. The paper-reported Table 3 metrics remain separate from these rounded-parameter calculations. No parameter estimation runs in this command.

To replay the archived Figure 2 reconstruction with its recorded **5-day** maximum step:

```sh
python experiments/reproduce_paper.py --max-step 5
```

This writes to `outputs/paper_reproduction/max_step_5d/` and checks the full curves against [the archived Figure 2 curves](../reports/archive/historical_figure2/figure2_reproduced_curves.csv), with absolute tolerance $10^{-8}$ and relative tolerance $10^{-7}$. These tolerances measure numerical replay agreement. The default 2-day calculation records its difference from that archive as a time-integration comparison. The `archive_replay_passed` result applies to the 5-day run.

The [paper results](../reports/README.md) give the Table 3 history-match metrics and describe the manuscript's bounded TRF multistart calibration. The commands above reproduce the parameter-to-curve calculation; they do not rerun that full optimization.

To regenerate the paper overview figure from the archived Figure 2 curves and the paper-reported metric table:

```sh
python experiments/render_paper_results.py
```

The command writes `reports/figures/paper_history_match.png`. It redraws the saved numerical results without recalibration. The archived 401-row curves are identical to the curves used for Figure 2 in the delivered manuscript.

## Additional studies: short verification and summary figures

```sh
python -m ftim.smoke
python experiments/verify_saved_parameters.py
```

These commands verify supplemental numerical branches. To regenerate their three overview figures from archived experiment results:

```sh
python experiments/render_summary.py
python experiments/render_research_figures.py
```

These commands reconstruct strict-comparison metrics and plot the reduced-memory and spatial-inference results. They do not simulate new observations or repeat fitting. The memory chart recomputes pooled and window-specific log RMSE directly from saved predictions; the spatial chart reads saved selection rates, grid summaries, and the archived generating protocol.

The smoke run checks a reflected spatial operator, the integer Caputo limit, and one five-day step of the coupled four-continuum model. It uses previously calibrated integer parameters and performs no fitting. Its JSON is written to `outputs/smoke/smoke_results.json`.

`verify_saved_parameters.py` checks the negative-exponent solver against the archived supplemental strict comparison. It runs the saved integer, diffusion/NF-fractional, and full-spatial-fractional parameter sets once each, using the original 25 observation times plus time zero, BDF tolerances `rtol=3e-5`, `atol=1e-7`, and a maximum step of **20 days**. The new predictions, maximum errors, RMSE differences, per-model time, environment, and parameter/source hashes are written to `outputs/saved_parameter_check/`. This verifies the forward calculation without repeating calibration or order selection. Its agreement tolerances (`atol=1e-8`, `rtol=1e-7`) apply to fresh versus archived predictions. This command is separate from the paper's Table 2/Figure 2 reproduction.

The 2026-10-04 verification completed these three forward solves in 64.16 seconds. Every prediction and the corresponding training, post-800, and all-data RMSE values matched the archived strict result exactly in the tested environment.

## Evidence and output locations

- `data/barnett_digitized.csv`: the 25-point approximate Barnett production series; see [data provenance](../data/README.md).
- `data/paper_parameters.json`: paper scenario, rounded Table 2 estimates, reported metrics, and Figure 2 reconstruction settings.
- `data/model_parameters.json`: supplied model parameters and historical context used to initialize the strict calibration.
- `configs/`: the seven original protocol and parameter-registry files, retained byte for byte.
- `reports/archive/`: historical experimental results. Tests of these records establish internal consistency and provenance, not fresh numerical reproduction.
- `outputs/`: new local runs. Experiment drivers never write into the archive. When a driver needs an earlier result, it uses that file in `outputs/` if present and otherwise falls back to the corresponding archived file. New provenance hashes identify the inputs actually used.

A fresh supplemental downstream run can use an archived upstream calibration, whose provenance is recorded separately. To refresh that chain, run the supplemental strict calibration first, then the dependent studies in the table below. Existing local checkpoints within `outputs/` can be reused by the scripts. For a completely uncached rerun, move that run's own output directory aside before execution.

## Additional experimental families

Each command is run from the installed checkout. `--help` displays the purpose without starting the calculation. The full study commands execute the original frozen protocols.

| Study | Command | Inputs beyond the package and data | Output family and interpretation |
|---|---|---|---|
| Corrected common-parameter calibration and locked-order comparison | `python -m ftim.rerun_knudsen_fixed` | supplied parameter JSON and pre-correction 1600-day strict result | `barnett_knudsen_fixed_strict_20260815`; three common parameters trained through day 800, then frozen for spatial-order searches. This is an expensive optimization. |
| Reduced time memory and NF-only spatial profile | `python -m ftim.validate_fractional_value` | corrected strict result; fit protocol and parameter registry | `fractional_value_validation_20260816`; rolling development splits, order profiles, bootstrap and synthetic positive/negative controls, plus full-PDE NF sensitivity. |
| Grid-direction study | `python -m ftim.validate_spatial_grid_direction` | corrected strict result and spatial-grid protocol | `spatial_grid_direction_20260816`; closed-domain operators and 12 resource-bounded production solves. The finest completed grid is not a convergence proof. |
| Finite-horizon mechanisms and local refinement | `python -m ftim.validate_spatial_mechanism_directions` | corrected strict result and mechanism protocol | `spatial_mechanism_direction_20260816`; full-PDE mechanism comparisons, synthetic spatial selection, and a conservative linear multiscale surrogate. |
| Physical interaction length and multigrid stability | `python -m ftim.validate_spatial_scale_stability` | spatial-grid `production_grid_runs.csv` and scale-stability protocol | `spatial_scale_stability_20260817`; newly simulated synthetic pressure experiments plus a read-only audit of the earlier Barnett grid table. |
| Coupled kerogen memory and independent-channel design | `python -m ftim.validate_ke_time_memory_pde` | corrected strict result and memory protocol | `ke_time_memory_pde_20260816`; full coupled PDE, desorption controls, new-well/pressure design, and time-step convergence. Independent field data remain absent. |
| Time-order selection conditional on fixed spatial profiles | `python -m ftim.validate_time_fractional_staged` | corrected strict result, prior memory result, and staged protocol | `time_fractional_staged_20260818`; 18 PDE cases under two frozen NF-space profiles, with strong integer-time controls. |

Several full-PDE and optimization studies can take minutes or longer. Some archive files record the elapsed time of an execution that reused cached PDE solutions; that timing covers orchestration rather than the original solves. The 2026-10-04 spatial-scale stability run took 33.15 seconds; its decision and all synthetic gate values matched the archived result. The expensive calibration and other full historical studies were not rerun in that check. [Additional studies](../reports/additional_studies.md) presents the scientific results, and [numerical verification](../reports/numerical_verification.md) records the fresh executions.

## Model versions and archived comparisons

`ftim.paper_model` specifies the positive-exponent constitutive convention used by the delivered manuscript and its Figure 2 calculation. It shares the four-continuum equations, spatial construction, integer flow, storage solve, and BDF integration with the adapted supplied solver in `ftim.baseline`. The latter retains the negative-exponent Knudsen convention for the supplemental controlled studies. The earlier optimization remains available as `legacy_main` for traceability; each study above uses its own stated fitting permissions and parameter counting.

The archived Figure 2 reconstruction is paper evidence, and its curves are the target of the 5-day replay command. The separate well-index audit uses its own fitting protocol. The older 1600-day strict-control artifact is preserved as a numerical record; its generating script has not been identified in the reviewed materials. These source distinctions are described in [provenance](../docs/provenance.md) and the [experiment index](../reports/coverage.md).

## What the tests verify

The 74 original checks comprise 38 mathematical/implementation/protocol checks and 36 archive checks. Two added path tests protect the archive from output writes and check file-wise fallback to historical inputs. The mathematical checks include Knudsen scaling, integer nesting, Caputo L1 convergence, mass conservation, nonnegativity, symmetric positive semidefinite graph operators, aggregation, and the short coupled PDE solve.

Five checkpoint regressions verify that changed common parameters, observations, or relevant source files invalidate cached results, while unchanged inputs can be resumed. Together these formed the 81-test supplemental verification recorded on 2026-10-04. Paper-specific checks and the current full-suite result are listed in [numerical verification](../reports/numerical_verification.md).

Historical source hashes are checked against `tests/fixtures/historical_source_hashes.json`, which records the code versions used in the original experiments. Fresh runs record the current package hashes. The archive manifest records the removal of private path fields from historical metadata.
