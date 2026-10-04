# Numerical verification

Date: 2026-10-04. Environment: Python 3.14.3, NumPy 2.4.4, SciPy 1.18.0, Matplotlib 3.10.9, pytest 9.0.3 on Windows. Other allowed dependency versions were not independently tested.

The [run record](tables/numerical_verification.json) contains measurements, input hashes, and Python source hashes for the calculations below. Saved-parameter reproduction checks the forward solver against the original curves; the spatial-scale rerun also repeats the synthetic inversions and controls.

| Check | Result | Scope |
|---|---|---|
| Editable installation and command entry points | Passed | Self-contained repository-relative input/configuration paths; eight module help commands do not start experiments. |
| Test suite | **81 tests and 36 subtests passed** | 74 original mathematics/protocol/archive tests, two path tests, and five cache-dependency regressions. Archive checks are not fresh optimization runs. |
| Numerical implementation comparison | 41 core functions/classes unchanged | Syntax-tree comparison of the four numerical modules against the original source; imports, paths, orchestration, and cache validation were adapted separately. |
| Small coupled-PDE smoke run | **7/7 passed** | Constant preservation, symmetry, integer Caputo limit, nonlinear residual, inventory balance, finite states, and nonnegative rates. One five-day step on a 2 x 2 grid; no fitting. |
| Saved-parameter strict BDF reproduction | **All three models agree exactly at the 25 observation times** | Integer, fractional diffusion + NF, and full spatial fractional; maximum prediction difference and RMSE difference are zero in this environment. Approximately 64.16 seconds total; archived parameters were not re-estimated. |
| Spatial-scale stability study | **Completed; decisions reproduced** | New synthetic inversions and controls, about 33.15 seconds. All synthetic gate values and final decisions match the archive. Its Barnett section still reads the historical grid table. |
| Metric reconstruction | Passed | RMSE, MAE, and SSE recomputed from saved strict predictions; [table](tables/strict_metrics_recomputed.csv). |
| Figure review | 26 archived/summary images and three scale-study rerun images inspected | No clipping or missing labels found. Overview figures show [strict spatial differences](figures/strict_comparison.png), [all memory forecast windows](figures/memory_comparison.png), and [selection versus parameter recovery](figures/spatial_inference.png). |
| Documentation | 13 Markdown files; 58 formulas passed static syntax checks; relative links checked | This is not validation of the live GitHub math renderer. |

The coupled smoke solve has maximum scaled residual `5.35e-7` and relative mass-balance residual `4.15e-14`. Passing these checks verifies the small trajectory under its settings; it does not establish a general convergence theorem or prove a physical mechanism.

The scale-study rerun retains the unfavorable scientific results: physical order/range recovery across grids fails, and the field confirmation criterion fails. The local-refinement resource comparison passes within the linear spatial prototype. Reproducing those decisions is not a claim that all scientific criteria passed.

## Reproduction commands

```sh
python -m pip install -e ".[test]"
python -m pytest -q
python -m ftim.smoke
python experiments/verify_saved_parameters.py
python -m ftim.validate_spatial_scale_stability
python experiments/render_summary.py
python experiments/render_research_figures.py
```

Fresh numerical outputs live in `outputs/`, outside the committed archive. The run record above identifies the inputs and measurements. The [experiment guide](../experiments/README.md) lists the full, more expensive study commands and their dependencies.

## Package layout and checkpoint validity

The solver and validation modules form an editable Python package. Data, frozen protocols, and historical results use repository-relative paths. All new result destinations are separated from the archive.

Cache validation now covers the common calibration, field observations, execution script, and relevant numerical modules. The old grid and mechanism checkpoints did not include all of these inputs. Reusing such a checkpoint after a calibration change could label an old curve with new input provenance. The added regressions verify unchanged-input reuse and invalidation after relevant data or code changes. Old checkpoints lacking the new dependency record are rejected.

The full strict optimization and remaining historical Monte Carlo/PDE suites were not repeated in this run. The documentation check covered local links and mathematical syntax; live GitHub rendering was not tested.
