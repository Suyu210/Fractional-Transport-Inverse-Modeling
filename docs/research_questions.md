# Research questions: the paper and its extensions

The delivered manuscript develops a spatially nonlocal four-continuum model for shale-gas production. Its central question is how Riesz transport in the matrix–fracture system changes an 800-day production history match while retaining coupled storage, exchange, and well extraction. The three configurations in the paper are integer-order, diffusion-fractional, and diffusion-and-pressure-fractional. All use ordinary time evolution with BDF integration.

The paper reports RMSE of 0.18881, 0.13308, and 0.13308, respectively, in units of $10^5~\mathrm{m}^3/\mathrm{day}$. The latter two fits show that the diffusion-fractional configuration captures essentially the same history-matching improvement as the larger spatial extension. These results follow the manuscript's positive-exponent Knudsen closure and its calibration of spatial orders together with the well-index multiplier. The [paper results](../reports/README.md) contain the exact Table 3 values and Figure 2 reproduction.

Further studies use this computational framework to examine calibration sensitivity, alternative temporal descriptions, spatial observation design, and numerical scale. Each asks a new question under an explicitly stated protocol. Their scope and outcomes are retained in the [additional studies](../reports/additional_studies.md) and [experiment index](../reports/coverage.md).

## From spatial history matching to further inverse questions

The integer four-continuum system already represents several storage and exchange timescales. Spatial nonlocality and temporal memory therefore enter as distinct model choices. The research sequence makes their roles explicit:

| Question | Comparison carried out | Result and research direction |
|---|---|---|
| How does spatial nonlocality change the paper's history match? | Three spatial configurations, manuscript parameter calibration, and rounded-parameter forward reproduction | The two fractional fits reach reported RMSE 0.13308 versus 0.18881 for integer. Matrix-pressure fractionalization gives essentially the same fit as the diffusion-fractional configuration. |
| How does well calibration affect an integer reference? | Supplementary fine-grid integer well-index refitting under the positive-exponent closure | The integer control reaches RMSE ≈0.133983. This quantifies the influence of the well connection in a separate calibration experiment. |
| What spatial response remains when common parameters are held fixed? | Negative-exponent constitutive branch, three-model controlled comparison, then an NF-only profile | The nearly coincident responses and broad near-optimal order sets quantify weak spatial-order sensitivity under this protocol. |
| How much operator contrast reaches the production curve? | Prescribed-field operator screens and full-PDE production screens | Grid refinement resolves more operator contrast while the well response remains weak, directing attention toward spatially resolved observations. |
| How can finite interaction range and spatial observations support model selection? | Truncated/tempered kernels, pressure/tracer controls, and local fracture-graph models | Synthetic pressure observations improve model-family selection; local refinement improves computational approximation. |
| How stable are fitted order and interaction length across grids? | Independent truth/inversion grids and unseen sensors | Family selection is retained across the finer grids, while fitted order and length show systematic shifts. This gives concrete targets for grid-consistent parameter recovery. |
| Can a temporal order summarize the production decline? | Single exponential, biexponential, and Caputo relaxation with rolling forecasts | Reduced Caputo relaxation lowers pooled forecast error on the development sequence and motivates a direct test within the reservoir model. |
| Which adsorption kinetics describe the complete model? | Equilibrium, integer-kinetic, biexponential-kinetic, and Caputo adsorption in the full PDE | The strongest integer candidate gives the lowest later log-RMSE in this comparison, selecting a parsimonious temporal description. |
| How do spatial choice and temporal endpoint affect selection? | All-integer versus fixed-NF space, then temporal-order search with shared parameters frozen | Including the same-timescale integer endpoint selects $\alpha=1$ in both spaces. |
| Which measurements resolve temporal memory? | Synthetic pressure-step desorption and a separate new-well/pressure design | Desorption controls provide strong synthetic discrimination. The tested field-pressure design identifies a need for stronger excitation or better sensor placement. |

The manuscript supplies the spatial modeling and history-matching results. Time-only, NF-only, combined space/time, finite-range, and observation-design comparisons extend that work under their own grids, residuals, and calibration rules.

## Earlier alternatives and their present status

The preliminary study considered a wider set of mathematical directions. The table distinguishes completed calculations, background analysis, and proposed extensions.

| Earlier direction | Mathematical content | Present status |
|---|---|---|
| Four-store 0D teaching model | Four inventories coupled by linear exchange, one well sink, and a closed-system total-mass check | A formulation and pseudocode were written. A separate 0D validation suite remains proposed. The hidden-state memory explanation is retained in [the formulation](02_formulation.md#5-additional-studies-temporal-memory-and-spatial-interaction-length). |
| Memory in intercontinuum exchange | Replace $T_{ke,ma}$ by a convolution of a kernel with the past density difference; subtract/add the same flux in the two balances | Proposed teaching and model-design route. The implemented full-PDE extension instead puts Caputo kinetics in dynamic adsorbed populations while preserving ordinary total-inventory balance. A dedicated exchange-memory comparison remains a possible extension. |
| One-dimensional Caputo diffusion benchmark | Manufactured smooth and initially singular solutions, time-refinement errors, uniform versus graded meshes, L1 versus Alikhanov schemes | Proposed numerical-analysis project. Scalar L1 checks and reservoir time-step tests provide initial verification. Graded meshes, Alikhanov schemes, and the full manufactured-solution benchmark remain proposed. |
| Analytic diffusion and special functions | Laplace/Mellin representations and Mittag-Leffler solution behavior | Background study. The reduced solver tests a known half-order relaxation reference; general analytic and special-function work remains background study. |
| Stochastic and variational interpretations | Continuous-time random walks, waiting/jump distributions, weak formulations, fractional Sobolev spaces, and energy estimates | Background mathematical mapping. Microscopic derivations and general existence, uniqueness, and stability theory for the nonlinear four-continuum system remain open mathematical directions. |
| Regularized linear inverse problems | SVD, classical/fractional Tikhonov filters, discrepancy-based regularization, noisy signal recovery | An alternative preliminary topic. The implemented SVD analyzes local parameter sensitivity; Tikhonov reconstruction remains an alternative preliminary topic. |
| Other fractional-ODE applications | Gompertz or SIR parameter-fitting exercises | Preliminary training alternatives retained as background scope for fractional-ODE parameter estimation. |
| Fast spatial and temporal algorithms | Toeplitz/FFT products, Krylov/preconditioned solves, and sum-of-exponentials history compression | Proposed acceleration work. Current computation uses dense directional fractional matrices, BDF, direct L1 histories, and sparse solves for separate linear graph prototypes. |
| Gradient-based large inverse problems | Analytic or adjoint derivatives, validated gradients, and parallel multistart | Proposed. The baseline calibration relies on numerical derivatives or derivative-free search, depending on the protocol. |
| Distributed/variable order, learned or physics-informed solvers | More flexible memory families or alternative approximations to a fractional forward map | Conceptual extensions available for future implementation and controlled comparison. |
| Coupled poroelastic, multiphase, and thermal transport | Additional displacement, phase, or energy equations | Background problem-domain scope. The actual scenario is the single-phase isothermal model described in [model components](model_components.md). |

The proposed one-dimensional benchmark uses $u(x,t)=t^\sigma\sin(\pi x)$ with a matching forcing term to measure discretization error independently of physical-model fitting. The formulation is retained for a future convergence study; the present numerical records cover scalar relaxation and the reservoir checks listed below.

## Further numerical and mathematical analysis

The project pairs model comparison with numerical verification. Several have been carried out for particular modules: local integer limits, constant-field and conservation identities, full-PDE adsorption mass balance, scalar L1 refinement, spatial screens, and positive/negative synthetic controls. Their exact scope is recorded in [evaluation](04_evaluation.md) and [experiment coverage](../reports/coverage.md).

Further analysis can build on these results:

- **A fixed physical problem under grid refinement.** Keep the continuum operator, geometry, interaction lengths, well coupling, and boundary meaning consistent. The completed production screens and graph studies provide starting points for a nonlinear-PDE convergence analysis.
- **Variable-coefficient fractional transport.** Establish the relevant energy or positivity conditions, continuity near the integer limit, and manufactured-solution convergence for the actual finite-domain discretization.
- **Storage and constitutive conditioning.** Independently check the storage Jacobian against inventory derivatives, examine near-singular blocks and extreme states, and assess the assumption that $Z$ is fixed. The existing algebraic back-substitution check provides the initial reference.
- **Joint parameter uncertainty.** Complete common-parameter profiles, order/common-parameter compensation surfaces, and propagation of near-optimal parameters to new predictions. The existing common-parameter SVD and reduced-order bootstrap provide complementary local and conditional information.
- **A numerical error budget for inference.** Compare internal time-integration and spatial errors with the residual changes pursued by the outer optimizer. This establishes an error budget shared by the forward solver and parameter estimation.
- **Independent physical confirmation.** Acquire measured pressure-step desorption, operations, or informative spatial data under a frozen protocol. The existing templates and synthetic controls specify candidate data contracts and discrimination targets.

Completed computational measurements cover CPU timings and local-refinement costs for the stated prototypes. Larger-grid timings are planning extrapolations. CPU/GPU comparison, FFT acceleration, adjoint derivatives, and field-scale deployment remain future engineering directions.

## A proposed confirmation experiment

The full-PDE memory study led to a proposed data-collection design. The planned sequence begins with pressure-step desorption and advances to a field-pressure experiment once its synthetic discrimination meets predefined targets. The tables below describe the acquisition plan; physical data collection remains future work.

| Design element | Proposed scope |
|---|---|
| Development desorption stage | Three pressure steps, three particle-size classes, and three technical repeats at one temperature: 27 methane runs. Pressure levels and size ranges remain to be specified for the actual apparatus. |
| Confirmation stage | Two pressure steps and two size classes, each with three repeats at a second temperature and with independent material: 12 runs. Freeze model choices before examining these data. |
| Apparatus controls | Helium blanks, dead-volume and sensor calibration, leak checks, temperature records, and valve-response characterization. Keep sample identities and technical repeats distinct. |
| Sampling | A pilot estimates the half-release time; predefine early, transition, and late observations spanning several timescales. The original suggestion uses 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30 times the pilot half-release time, with extra tail observations. These times specify the proposed sampling schedule. |
| Analysis | Single-rate integer, double-rate integer, and Caputo kinetics share initial/boundary conditions, instrument response, error assumptions, and censoring rules. Estimate heteroscedasticity from repeats and handle readings below detection through the predefined censoring model. |
| Parameter sharing | Predefine whether temporal order is shared across conditions; allow characteristic times to reflect the experimental strata. Freeze the shared structure before evaluating independent-sample results. |

The proposal requires at least a 10% confirmation log-RMSE improvement over the strongest integer candidate, a 95% order interval with upper endpoint below 0.95, consistency on an independent sample, and a blank/control false-positive rate below 10%. The decision must survive time-step and detection-limit sensitivity checks. These thresholds define the proposed materiality and identification criteria for future measured data.

For a new-well/pressure design, the proposed variables are well location, pressure excitation, sensor location and precision, and sampling times. Candidate separation should be evaluated under common-parameter uncertainty. The proposed entry criteria include standardized joint separation at least 3, worst-case per-observation RMS separation at least 0.5 noise standard deviations, and at least 80% correct selection for each positive and negative truth over 120 synthetic repeats. The existing design assessment provides the starting point for improving excitation, placement, and noise performance until these criteria are met.

The [desorption template](../reports/archive/ke_time_memory_pde_20260816/independent_desorption_data_template.csv) and [new-well/pressure template](../reports/archive/ke_time_memory_pde_20260816/new_well_pressure_data_template.csv) retain the basic data contracts. Real acquisition would additionally require apparatus identifiers, sample composition and moisture, gas type, detection limits, raw-file provenance, complete well-control history, sensor calibration, and time synchronization. Preserve raw observations and predefined exclusions, and distinguish repeated readings from independent specimens.

## Directions supported by the additional studies

The additional studies favor targeted progress: compare common-parameter and order sensitivities, refine near informative fracture structures, and choose pressure excitations and sensor positions through synthetic discrimination. Their measurements also record the weaker performance of the tested global piecewise-constant graph reduction and field-pressure design, giving concrete comparators for the next implementation.

The resulting research questions are specific: construct a scale-consistent finite-range operator, measure sorption kinetics over informative timescales, and identify observation responses distinguishable from common-parameter changes. Together with the paper's four-continuum model and three-model history match, these experiments supply both a computational foundation and measurable targets for further work.
