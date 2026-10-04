# Questions tested, alternatives retained, and unfinished work

The study developed from a broad question about fractional transport into a narrower inverse problem: what additional mechanism can the available observations distinguish? The following map retains the early mathematical alternatives, the experiments that followed, and the work for which no completed result exists. The [results](../reports/README.md) give the numerical outcomes; this page explains the choices behind them.

## Why add a mechanism one at a time?

The integer four-continuum system already includes several storage and exchange timescales. A long production tail can arise without an explicit fractional time derivative. The model comparisons therefore ask separate questions:

| Question | Comparison actually carried out | What it changed in the research direction |
|---|---|---|
| Does a nonlocal spatial term improve the historical fit? | Three spatial configurations, with saved-parameter forward reproduction | The curves are reproducible, but the original fit ranking mixes order changes with calibration permissions. |
| Could the well connection explain that improvement? | Fine-grid integer well-index refitting | The large apparent improvement also occurs in the integer control; calibration rights have to be matched. |
| Does spatial order add value with shared parameters frozen? | Corrected three-model comparison, followed by an NF-only profile | The response is almost unchanged. Freeing all three orders is no longer the primary inference strategy. |
| Is the coarse grid hiding a small spatial mechanism? | Prescribed-field operator screens and full-PDE production screens | Coarse grids do attenuate operator differences, but those differences remain weak at the well. Global refinement alone has poor return. |
| Would finite interaction range and spatial observations help? | Truncated/tempered discrete kernels, pressure/tracer controls, local fracture-graph models | Synthetic model-family selection and local computational approximation improve; physical parameter recovery needs a separate check. |
| Are the fitted order and interaction length independent of the grid? | Independent truth/inversion grids and unseen sensors | Family selection survives while order and length drift. A grid-consistent physical kernel remains unresolved. |
| Can one temporal order summarize the observed decay? | Single exponential, biexponential, and Caputo relaxation with rolling forecasts | The reduced Caputo model is useful on the development sequence; this does not identify a unique microscopic mechanism. |
| Does that temporal advantage survive the physical reservoir model? | Equilibrium, integer-kinetic, biexponential-kinetic, and Caputo adsorption in the full PDE | The strongest integer comparisons remove the reduced model's apparent mechanism advantage. |
| Did simultaneous spatial and temporal fitting hide the effect? | All-integer versus fixed-NF space, then one temporal order with shared parameters frozen | Including the same-timescale integer endpoint returns the optimum to `alpha = 1`. |
| Which new measurement can distinguish temporal memory? | Synthetic pressure-step desorption and a separate new-well/pressure design | Desorption controls succeed; the tested new-well/pressure design fails at its assumed noise. Measurement type alone does not ensure useful information. |

The integer, NF-only, all-space, time-only, and combined space/time candidates are therefore all represented. Their results use different protocols, grids, and residuals; placing them in one numerical league table would discard those distinctions.

## Earlier alternatives and their present status

The preliminary study considered a wider set of mathematical directions. These are useful context for what was selected, but they are not additional completed benchmarks.

| Earlier direction | Mathematical content | Present status |
|---|---|---|
| Four-store 0D teaching model | Four inventories coupled by linear exchange, one well sink, and a closed-system total-mass check | A formulation and pseudocode were written. No separate validated 0D numerical result set is present. The hidden-state memory explanation is retained in [the formulation](02_formulation.md#4-separate-temporal-and-spatial-scale-extensions). |
| Memory in intercontinuum exchange | Replace `T_ke,ma` by a convolution of a kernel with the past density difference; subtract/add the same flux in the two balances | Proposed teaching and model-design route. The implemented full-PDE extension instead puts Caputo kinetics in dynamic adsorbed populations while preserving ordinary total-inventory balance. No completed exchange-memory ablation is claimed. |
| One-dimensional Caputo diffusion benchmark | Manufactured smooth and initially singular solutions, time-refinement errors, uniform versus graded meshes, L1 versus Alikhanov schemes | Proposed numerical-analysis project. The present scalar L1 checks and reservoir time-step tests do not constitute this full benchmark; graded meshes and Alikhanov are not implemented here. |
| Analytic diffusion and special functions | Laplace/Mellin representations and Mittag-Leffler solution behavior | Background study. A half-order relaxation reference is tested in the reduced solver; no new general analytic solution or special-function package is claimed. |
| Stochastic and variational interpretations | Continuous-time random walks, waiting/jump distributions, weak formulations, fractional Sobolev spaces, and energy estimates | Background mathematical mapping. No microscopic derivation or general existence, uniqueness, or stability theorem for this nonlinear four-continuum system was established. |
| Regularized linear inverse problems | SVD, classical/fractional Tikhonov filters, discrepancy-based regularization, noisy signal recovery | An alternative preliminary topic. The current SVD is a local sensitivity diagnostic, not a completed Tikhonov reconstruction comparison. |
| Other fractional-ODE applications | Gompertz or SIR parameter-fitting exercises | Preliminary training alternatives; no corresponding application experiment forms part of the shale-gas study. |
| Fast spatial and temporal algorithms | Toeplitz/FFT products, Krylov/preconditioned solves, and sum-of-exponentials history compression | Proposed acceleration work. Current computation uses dense directional fractional matrices, BDF, direct L1 histories, and sparse solves for separate linear graph prototypes. |
| Gradient-based large inverse problems | Analytic or adjoint derivatives, validated gradients, and parallel multistart | Proposed. The baseline calibration relies on numerical derivatives or derivative-free search, depending on the protocol. |
| Distributed/variable order, learned or physics-informed solvers | More flexible memory families or alternative approximations to a fractional forward map | Conceptual possibilities. No implemented comparison, speedup, or accuracy result is attached to them. |
| Coupled poroelastic, multiphase, and thermal transport | Additional displacement, phase, or energy equations | Background problem-domain scope. The actual scenario is the single-phase isothermal model described in [model components](model_components.md). |

The early one-dimensional benchmark used the proposed test function `u(x,t) = t^sigma sin(pi x)` with a matching forcing term. Its purpose was to separate discretization error from physical model error. No error table from that proposed project has been found. Keeping the question visible is preferable to treating the reservoir's conservation checks as its substitute.

## Verification questions that are still open

The source study explicitly called for checks beyond fitting a curve. Several have been carried out for particular modules: local integer limits, constant-field and conservation identities, full-PDE adsorption mass balance, scalar L1 refinement, spatial screens, and positive/negative synthetic controls. Their exact scope is recorded in [evaluation](04_evaluation.md) and [experiment coverage](../reports/coverage.md).

The remaining questions include:

- **A fixed physical problem under grid refinement.** Keep the continuum operator, geometry, interaction lengths, well coupling, and boundary meaning consistent. The resource-bounded production grids and separate graph models do not yet establish nonlinear-PDE convergence.
- **Variable-coefficient fractional transport.** Establish the relevant energy or positivity conditions, continuity near the integer limit, and manufactured-solution convergence for the actual finite-domain discretization.
- **Storage and constitutive conditioning.** Independently check the storage Jacobian against inventory derivatives, examine near-singular blocks and extreme states, and assess the fixed-`Z` assumption. Algebraic back-substitution alone answers a narrower question.
- **Joint parameter uncertainty.** Complete common-parameter profiles, order/common-parameter compensation surfaces, and propagation of near-optimal parameters to new predictions. The existing common-parameter SVD and reduced-order bootstrap are useful but narrower analyses.
- **A numerical error budget for inference.** Compare internal time-integration and spatial errors with the residual changes pursued by the outer optimizer. A small optimizer tolerance does not make the forward model equally accurate.
- **Independent physical confirmation.** Acquire measured pressure-step desorption, operations, or informative spatial data under a frozen protocol. Current templates and synthetic controls do not provide those measurements.

No completed CPU/GPU comparison, FFT speedup, adjoint acceleration, or field-scale deployment is claimed. Historical CPU timings and local-refinement costs remain measurements of their stated small prototypes. Larger-grid timing extrapolations are planning estimates, not executed runs.

## A proposed confirmation experiment

The research also produced a concrete data-collection design after the full-PDE memory comparison. It has **not been executed**. Its proposed sequence is pressure-step desorption first, followed by a redesigned field-pressure experiment only if synthetic discrimination becomes adequate.

| Design element | Proposed scope |
|---|---|
| Development desorption stage | Three pressure steps, three particle-size classes, and three technical repeats at one temperature: 27 methane runs. Pressure levels and size ranges remain to be specified for the actual apparatus. |
| Confirmation stage | Two pressure steps and two size classes, each with three repeats at a second temperature and with independent material: 12 runs. Freeze model choices before examining these data. |
| Apparatus controls | Helium blanks, dead-volume and sensor calibration, leak checks, temperature records, and valve-response characterization. Keep sample identities and technical repeats distinct. |
| Sampling | A pilot estimates the half-release time; predefine early, transition, and late observations spanning several timescales. The original suggestion uses `0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30` times the pilot half-release time, with extra tail observations. These are proposed times, not collected data. |
| Analysis | Single-rate integer, double-rate integer, and Caputo kinetics share initial/boundary conditions, instrument response, error assumptions, and censoring rules. Estimate heteroscedasticity from repeats; do not replace readings below detection by arbitrary small positive values. |
| Parameter sharing | Predefine whether temporal order is shared across conditions; allow characteristic times to reflect the experimental strata. Independent-sample results must not be used to invent a new structure after the comparison. |

The proposal requires at least a 10% confirmation log-RMSE improvement over the strongest integer candidate, a 95% order interval with upper endpoint below 0.95, consistency on an independent sample, and a blank/control false-positive rate below 10%. The decision must survive time-step and detection-limit sensitivity checks. These are proposed materiality and identification thresholds, not tests already passed on real data.

For a new-well/pressure design, the proposed variables are well location, pressure excitation, sensor location and precision, and sampling times. Candidate separation should be evaluated under common-parameter uncertainty. The proposed entry criteria include standardized joint separation at least 3, worst-case per-observation RMS separation at least 0.5 noise standard deviations, and at least 80% correct selection for each positive and negative truth over 120 synthetic repeats. The existing design does not meet these criteria.

The [desorption template](../reports/archive/ke_time_memory_pde_20260816/independent_desorption_data_template.csv) and [new-well/pressure template](../reports/archive/ke_time_memory_pde_20260816/new_well_pressure_data_template.csv) retain the basic data contracts. Real acquisition would additionally require apparatus identifiers, sample composition and moisture, gas type, detection limits, raw-file provenance, complete well-control history, sensor calibration, and time synchronization. Preserve raw observations and predefined exclusions; dense samples from one run do not count as independent specimens.

## What was set aside, and why

The results argue against continuing unconstrained three-order fitting or brute-force global refinement on this production curve as the immediate next step. They also reject the tested global piecewise-constant graph reduction and the particular new-well/pressure confirmation design. These are judgments about specific implementations and observations, not impossibility results for all nonlocal transport, all coarse models, or all pressure measurements.

The physical questions remain open in a more precise form: a continuous finite-range model needs scale-consistent discretization; a temporal-memory law needs measurements that resolve sorption kinetics; an inverse problem needs observation directions that cannot be reproduced by the common parameters. That is the purpose of retaining the negative results alongside the successful reduced-model and local-refinement experiments.
