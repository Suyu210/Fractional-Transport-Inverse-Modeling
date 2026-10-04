# Running the experiments

Install from the repository root into your preferred Python environment:

```sh
python -m pip install -e ".[test]"
python -m unittest discover -s tests -v
python -m ftim.smoke
python experiments/verify_saved_parameters.py
```

To regenerate the three overview figures from archived experiment results:

```sh
python experiments/render_summary.py
python experiments/render_research_figures.py
```

These commands reconstruct strict-comparison metrics and plot the reduced-memory and spatial-inference results. They do not simulate new observations or repeat fitting. The memory chart recomputes pooled and window-specific log RMSE directly from saved predictions; the spatial chart reads saved selection rates, grid summaries, and the archived generating protocol.

The package is intended for an editable checkout: the code, data, configurations, and historical evidence stay together. The verification run on 2026-10-04 used Python 3.14.3, NumPy 2.4.4, SciPy 1.18.0, and Matplotlib 3.10.9. The dependency ranges in `pyproject.toml` are compatibility requirements, not evidence that every allowed combination was tested.

The smoke run checks a reflected spatial operator, the integer Caputo limit, and one five-day step of the coupled four-continuum model. It uses previously calibrated integer parameters and performs no fitting. Its JSON is written to `outputs/smoke/smoke_results.json`.

`verify_saved_parameters.py` checks the packaged solver against the archived corrected strict comparison. It runs the saved integer, diffusion/NF-fractional, and full-spatial-fractional parameter sets once each, using the original 25 observation times plus time zero, BDF tolerances `rtol=3e-5`, `atol=1e-7`, and a maximum step of 20 days. The new predictions, maximum errors, RMSE differences, per-model time, environment, and parameter/source hashes are written to `outputs/saved_parameter_check/`. This verifies the forward calculation; it does not repeat calibration or order selection. Its agreement tolerances (`atol=1e-8`, `rtol=1e-7`) apply to fresh versus archived predictions, not the observation noise.

The 2026-10-04 verification completed these three forward solves in 64.16 seconds. Every prediction and the corresponding training, post-800, and all-data RMSE values matched the archived strict result exactly in the tested environment.

## Evidence and output locations

- `data/barnett_digitized.csv`: the 25-point approximate Barnett production series; see [data provenance](../data/README.md).
- `data/model_parameters.json`: supplied model parameters and historical context used to initialize the strict calibration.
- `configs/`: the seven original protocol and parameter-registry files, retained byte for byte.
- `reports/archive/`: historical experimental results. Tests of these records establish internal consistency and provenance, not fresh numerical reproduction.
- `outputs/`: new local runs. Experiment drivers never write into the archive. When a driver needs an earlier result, it uses that file in `outputs/` if present and otherwise falls back to the corresponding archived file. New provenance hashes identify the inputs actually used.

A fresh downstream run can therefore use a historical upstream calibration. It must not be described as repeating that calibration. To refresh the whole chain, run the strict correction first, then the dependent studies in the table below. Existing local checkpoints within `outputs/` can be reused by the scripts; delete or relocate only that run's own output directory if a completely uncached rerun is required.

## Experimental families

Each command is run from the installed checkout. `--help` displays the purpose without starting the calculation. The full study commands use the original frozen protocols, not a shortened demonstration protocol.

| Study | Command | Inputs beyond the package and data | Output family and interpretation |
|---|---|---|---|
| Corrected common-parameter calibration and locked-order comparison | `python -m ftim.rerun_knudsen_fixed` | supplied parameter JSON and pre-correction 1600-day strict result | `barnett_knudsen_fixed_strict_20260815`; three common parameters trained through day 800, then frozen for spatial-order searches. This is an expensive optimization. |
| Reduced time memory and NF-only spatial profile | `python -m ftim.validate_fractional_value` | corrected strict result; fit protocol and parameter registry | `fractional_value_validation_20260816`; rolling development splits, order profiles, bootstrap and synthetic positive/negative controls, plus full-PDE NF sensitivity. |
| Grid-direction study | `python -m ftim.validate_spatial_grid_direction` | corrected strict result and spatial-grid protocol | `spatial_grid_direction_20260816`; closed-domain operators and 12 resource-bounded production solves. The finest completed grid is not a convergence proof. |
| Finite-horizon mechanisms and local refinement | `python -m ftim.validate_spatial_mechanism_directions` | corrected strict result and mechanism protocol | `spatial_mechanism_direction_20260816`; full-PDE mechanism comparisons, synthetic spatial selection, and a conservative linear multiscale surrogate. |
| Physical interaction length and multigrid stability | `python -m ftim.validate_spatial_scale_stability` | spatial-grid `production_grid_runs.csv` and scale-stability protocol | `spatial_scale_stability_20260817`; newly simulated synthetic pressure experiments plus a read-only audit of the earlier Barnett grid table. |
| Coupled kerogen memory and independent-channel design | `python -m ftim.validate_ke_time_memory_pde` | corrected strict result and memory protocol | `ke_time_memory_pde_20260816`; full coupled PDE, desorption controls, new-well/pressure design, and time-step convergence. Independent field data remain absent. |
| Time-order selection conditional on fixed spatial profiles | `python -m ftim.validate_time_fractional_staged` | corrected strict result, prior memory result, and staged protocol | `time_fractional_staged_20260818`; 18 PDE cases under two frozen NF-space profiles, with strong integer-time controls. |

Several full-PDE and optimization studies can take minutes or longer. Historical result files sometimes report a sub-second **cache-aware orchestration** time, which is not the cost of computing all PDE solutions. The 2026-10-04 spatial-scale stability run took 33.15 seconds; its decision and all synthetic gate values matched the archived result. The expensive calibration and the other full historical studies were not rerun. Consult the [results](../reports/README.md) for the explicit distinction between archived evidence and fresh verification.

## Baseline and historical comparisons

`ftim.baseline` is an adapted supplied solver. It provides the four-continuum equations, reflected spatial operator, integer flow, and BDF integration used by the later checks. The project correction changes the Knudsen porosity exponent from `+1/3` to `-1/3`. The older optimization is retained as `legacy_main` for traceability and is not a default command. Its asymmetric calibration and parameter counting are not the protocol of the corrected studies above.

The original 1600-day strict-control artifact has no identified generating script in the reviewed materials. The professor-code well-index audit and Figure 2 reproduction are represented as historical evidence, with their scope and limitations in the reports; the supplied optimized script and corrected baseline use different formula versions and calibration protocols.

## What the tests verify

The 74 original checks comprise 38 mathematical/implementation/protocol checks and 36 archive checks. Two added path tests protect the archive from output writes and check file-wise fallback to historical inputs. The mathematical checks include Knudsen scaling, integer nesting, Caputo L1 convergence, mass conservation, nonnegativity, symmetric positive semidefinite graph operators, aggregation, and the short coupled PDE solve.

Five additional checkpoint regressions verify that changed common parameters, observations, or relevant source files invalidate cached results, while unchanged inputs can be resumed. The current total is 81 tests.

Historical source hashes are checked against `tests/fixtures/historical_source_hashes.json`, which records the code versions used in the original experiments. Fresh runs record the current package hashes. The archive manifest records the removal of private path fields from historical metadata.
