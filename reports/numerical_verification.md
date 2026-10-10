# Numerical verification

Paper verification: **2026-10-05**. Supporting-study verification: **2026-10-04**. Environment: Python 3.14.3, NumPy 2.4.4, SciPy 1.18.0, Matplotlib 3.10.9, and pytest 9.0.3 on Windows.

The [run record](tables/numerical_verification.json) contains the measurements, input hashes, source versions, and scope of each calculation. The manuscript model and supplementary models have separate configurations and reproduction commands.

## Manuscript model and Figure 2

| Check | Result | Scope |
|---|---|---|
| Manuscript tables | 29 Table 1 parameters, 18 Table 2 estimates, and 12 Table 3 metrics checked | Direct comparison with the delivered manuscript. The full-precision HF porosity used in the Figure 2 scenario is recorded alongside its rounded Table 1 value. |
| Figure 2 data | All 401 saved times and three curves match the delivered figure's source arrays | The overview redraw uses the same numerical curves as the manuscript figure. |
| Paper forward implementation | Shared conservative solver with the paper Knudsen convention | The paper model's 22 forward methods match the supplied Figure 2 solver, including the positive one-third porosity power. The alternate negative-power model remains separate. |
| Figure-archive replay, maximum step 5 d | **Three models reproduce all 401 curve points exactly** | About 63.96 seconds for the three BDF solves. The 17 observation-level metrics also match the archived forward calculation. |
| Paper-stated setting, maximum step 2 d | **All three forward solves completed** | About 64.77 seconds. States are finite and rates nonnegative; the measured differences from the 5 d archive are retained in the record. |
| Complete test suite | **85 tests and 36 subtests passed** | Includes four paper-specific checks for the constitutive convention, its use in transport, shared methods, and case configuration. |
| Paper overview figure | Inspected | Curve labels, units, time range, reported metrics, and the overlapping fractional responses are readable. |

The forward reproduction uses saved, rounded parameters. It does not repeat the manuscript's multistart calibration. The reported Table 3 values and the recomputed results are therefore retained separately:

| Model | Manuscript Table 3 RMSE | Recomputed, 5 d maximum step | Recomputed, 2 d maximum step |
|---|---:|---:|---:|
| Integer-order | 0.18881 | 0.188833010880 | 0.188829900866 |
| Diffusion-fractional | 0.13308 | 0.133079290352 | 0.133075715177 |
| Diffusion-and-pressure-fractional | 0.13308 | 0.133078024478 | 0.133073838501 |

All rates and RMSE values use $10^5~\mathrm{m}^3/\mathrm{day}$. The difference between the two fresh runs measures the change in the maximum BDF step. The paper's 29.52% history-match improvement continues to refer to its reported comparison, as shown in [manuscript results](README.md).

```sh
python -m pytest -q
python experiments/render_paper_results.py
python experiments/reproduce_paper.py
python experiments/reproduce_paper.py --max-step 5
```

## Supporting models and earlier verification

These checks refer to the separate configurations in [additional studies](additional_studies.md).

| Check | Result | Scope |
|---|---|---|
| Editable installation and command entry points | Passed | Repository-relative inputs and configurations; study help commands do not start experiments. |
| Numerical implementation comparison | 41 original core functions/classes unchanged | Syntax-tree comparison of the four supporting numerical modules; imports, paths, orchestration, and cache handling were adapted separately. |
| Small coupled-PDE smoke run | **7/7 passed** | Constant preservation, symmetry, integer Caputo limit, nonlinear residual, inventory balance, finite states, and nonnegative rates. One five-day step on a 2 × 2 grid; no fitting. |
| Negative-exponent strict BDF reproduction | **Three models agree exactly at all 25 observation times** | About 64.16 seconds, using the saved strict parameters and the strict study's 20 d maximum step. This is distinct from the manuscript case. |
| Spatial-scale stability study | **Decisions reproduced** | New synthetic inversions and controls, about 33.15 seconds. Its Barnett section reads the earlier grid table. |
| Strict metric reconstruction | Passed | RMSE, MAE, and SSE reconstructed from saved predictions; [table](tables/strict_metrics_recomputed.csv). |
| Figures | 27 repository images and three scale-study rerun images inspected across the checks | Includes the paper overview, spatial differences, rolling memory windows, and synthetic parameter recovery. |
| Documentation | Relative file links, chapter links, and static mathematical syntax checked | Checks performed on the local Markdown files at the recorded verification date. |

The coupled smoke solve has maximum scaled residual $5.35\times10^{-7}$ and relative mass-balance residual $4.15\times10^{-14}$. The scale study reproduces the measured parameter-recovery limits alongside the local-refinement resource result. These checks test the stated trajectories and algorithms.

```sh
python -m ftim.smoke
python experiments/verify_saved_parameters.py
python -m ftim.validate_spatial_scale_stability
python experiments/render_summary.py
python experiments/render_research_figures.py
```

## Reproducible inputs and checkpoints

Fresh calculations write to ignored **outputs/**. Saved evidence remains under **reports/archive/**. The package uses an editable checkout so code, data, protocols, and historical inputs stay together.

Checkpoint validity covers common calibration, observations, execution scripts, and relevant numerical modules. Five regressions check reuse when inputs match and invalidation when they change. The original 74 mathematical/protocol/archive tests and two path tests remain alongside these regressions and the four paper checks.

The remaining full optimization and Monte Carlo suites were not repeated. Continuous-operator convergence, parameter identification, and independent physical confirmation are separate scientific questions; [evaluation](../docs/04_evaluation.md) defines the scope of each result.
