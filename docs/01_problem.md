# Modeling transport across a shale pore–fracture system

Gas stored in low-permeability pores must cross several physical environments before reaching a well. Adsorption, surface and Knudsen diffusion, pressure-driven flow, fracture conductivity, and exchange between these environments act on different time scales. The modeling problem is to connect those mechanisms while conserving the total gas inventory.

The paper *Nonlocal Transport in Shale Gas Reservoirs: A Riesz Fractional Quadruple-Continuum Approach* adds spatially nonlocal transport to this structure. Continuum-specific Riesz orders describe how transport samples spatial information beyond a local gradient; order 2 recovers the integer model. The resulting equations can be compared within one conservative numerical framework. [Sources and attribution](provenance.md) identifies the collaborative manuscript and the supplied model and solver.

## Four coupled inventories

The four continua represent kerogen ($\mathrm{ke}$), inorganic matrix ($\mathrm{ma}$), natural fractures ($\mathrm{nf}$), and hydraulic fractures ($\mathrm{hf}$). They are coupled state fields that may coexist at one computational location. The dominant supply path is $\mathrm{ke}\to\mathrm{ma}\to\mathrm{nf}\to\mathrm{hf}\to\mathrm{well}$.

Kerogen stores both free and adsorbed gas. Kerogen and inorganic matrix support density diffusion and pressure-driven flow; natural and hydraulic fractures provide faster pressure communication and the well connection. Exchange terms appear with opposite signs in the two connected inventory equations. This makes total conservation an organizing principle for the model and its discretization.

Three spatial configurations isolate the modeling choices:

| Configuration | Nonlocal terms | Role |
|---|---|---|
| Integer-order reference | All spatial orders equal 2 | Common local transport limit |
| Diffusion-fractional model | Kerogen/matrix Knudsen diffusion and NF pressure transport | Adds spatial coupling to the principal diffusive and fracture responses |
| Diffusion-and-pressure-fractional model | The same terms plus kerogen/matrix pressure transport | Tests whether extending the nonlocal correction to matrix pressure improves the case fit |

HF transport, surface diffusion, and the time derivative remain integer-order in the paper. The [physical closures](model_components.md) specify storage, stress, slip, exchange, and well terms shared by the three configurations.

## From equations to a production history

The Barnett case uses a 550 m × 145 m domain with 90 m thickness, a closed outer boundary, and a central HF well at constant pressure. A 10 × 6 grid carries 240 density states. The model integrates this state and maps well extraction to a production rate.

The paper compares the three configurations with **17 approximately digitized production observations through day 800**. Its Table 3 reports RMSE values of **0.18881**, **0.13308**, and **0.13308** in units of $10^5~\mathrm{m}^3/\mathrm{day}$. The diffusion-fractional fit reduces RMSE by **29.52%** relative to the paper's integer fit. Extending fractional transport to matrix pressure gives almost the same curve and metrics in this case.

These are historical-fit results under the paper's calibration: NF permeability and porosity are shared, while each fractional model re-estimates its spatial orders and well index. A fitted order summarizes the response within that model; identifying it as a physical material property requires additional observations. The [paper results](../reports/README.md) and [evaluation design](04_evaluation.md) give the parameter permissions and metric definitions.

The repository also contains eight later digitized observations. They are used in additional development studies, not a 17/8 holdout experiment reported in the delivered paper. [Data provenance](../data/README.md) describes the complete series and the information available with it.

## Further questions explored alongside the paper

The broader project retains the following investigations as [additional studies](../reports/additional_studies.md). They extend the research record without changing the paper's equations, parameters, or reported results.

| Investigation | Question | Finding and scope |
|---|---|---|
| Well-index and shared-parameter controls | How much of a fitting change can ordinary parameters explain? | Fine-grid well-index refitting accounts for the apparent gain within that separate control; a negative-exponent, fixed-common comparison gives nearly coincident curves. |
| Reduced Caputo relaxation | Can one memory order summarize a range of decay times? | Caputo improves pooled rolling prediction, while the biexponential wins the last window. |
| Dynamic sorption in the full PDE | Does memory help after physical storage and exchange are represented? | The fixed-space order profiles favor the integer-time endpoint. |
| Grid, finite-range, and local-refinement studies | Which spatial responses survive discretization and observation? | Synthetic pressure helps select the model family; cross-grid order and range recovery remain biased. |
| Sensitivity and observation design | Which parameter combinations or measurements contain information? | Common-parameter SVD and synthetic controls are available; conditional-order analysis remains open. |

The well observes a compressed response of many coupled states. The equations link the 240 state variables, so parameter information depends on distinguishable output responses rather than a direct count of states and observations. Spatial pressure, interference, or tracer observations and controlled desorption provide concrete ways to study that information in future measurements.

Continue with the [formulation](02_formulation.md), [numerical methods](03_methods.md), and [evaluation](04_evaluation.md). The [research questions](research_questions.md) and [experiment index](../reports/coverage.md) retain the wider project scope, including completed and open directions.
