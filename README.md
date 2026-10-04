# Fractional Transport and Inverse Modeling

**What can a production curve tell us about nonlocal transport?**

Gas leaves a shale reservoir through connected pores and fractures, but a well records only their combined response. A long production tail might reflect nonlocal transport, delayed adsorption, or several ordinary exchange processes acting on different time scales. Fitting that tail is easier than deciding which mechanism produced it.

FTIM follows this ambiguity from a four-continuum conservation model to a sequence of inverse problems. The work connects constitutive equations, conservative fractional operators, stiff solvers, controlled parameter estimation, and synthetic observation design. Its central result is a change in interpretation: an apparent fit advantage becomes negligible after stronger controls, while richer spatial observations help select a mechanism but still leave its parameters sensitive to the grid.

The four-continuum model and original solver were supplied through a supervising research project. The work here develops the formula audit, calibration controls, temporal and spatial extensions, and numerical studies built around that baseline. [Sources and attribution](docs/provenance.md) distinguish these parts.

## 1. Four inventories, one observed signal

The state consists of molar densities in **kerogen, inorganic matrix, natural fractures, and hydraulic fractures**. Each continuum transports gas internally; paired exchange terms connect the continua; the well removes gas from a hydraulic-fracture cell.

```mermaid
flowchart LR
    K["Kerogen: free + adsorbed gas"] <-->|exchange| M["Inorganic matrix"]
    M <-->|exchange| N["Natural fractures"]
    N <-->|exchange| H["Hydraulic fractures"]
    H --> W["Well production q(t)"]
```

Writing the four inventories as a nonlinear function of the state exposes the numerical problem:

```math
\begin{aligned}
\mathbf m&=(m_{ke},m_{ma},m_{nf},m_{hf})^T,\\
J_M(\mathbf m)\dot{\mathbf m}
&=\mathcal T_{\mathbf s}(\mathbf m)+E\mathbf T(\mathbf m)-\mathbf q_w(\mathbf m),\\
q(t)&=\mathcal H(\mathbf m(t);\boldsymbol\eta).
\end{aligned}
```

Here $J_M=\partial\mathbf M/\partial\mathbf m$ includes stress-dependent storage and adsorption, $\mathbf s$ contains spatial orders, and $\boldsymbol\eta$ contains ordinary physical and well parameters. The exchange incidence matrix satisfies $\mathbf1^TE=0$. With closed outer boundaries, internal transfer cancels and total inventory declines only through production. A change to transport or memory must preserve that balance.

The model includes pressure-driven flow with slip, Knudsen diffusion, surface diffusion, stress-dependent porosity and permeability, and three inter-continuum exchange laws. [The formulation](docs/02_formulation.md) develops the conservation structure; [physical closures](docs/model_components.md) gives the equations, coefficients, and unit conversions behind the implementation.

### What does a spatial order add?

For a simplified constant-coefficient mode, the decay rate can be written as

```math
\rho_s(\xi)=D_s|\xi|^s
=\frac{D_2}{L_{ref}^2}\kappa^s,
\qquad D_s=D_2L_{ref}^{s-2},
\qquad \kappa=L_{ref}|\xi|.
```

Changing $D_2$ rescales all decay rates. Changing $s$ reweights spatial scales. If the well observes only a narrow mixture of those scales, the two effects can be difficult to separate. This is the motivation for the inverse experiments, rather than a proof of identifiability for the nonlinear model.

The implementation uses coordinate-separable, reflected spatial operators in the first three continua, with order 2 recovering local transport. Hydraulic-fracture transport and the principal model's time derivative remain integer-order. A conservative flux construction preserves constants and paired exchange; BDF integration handles the stiff state evolution. The inherited bounded least-squares routine and the later locked-parameter searches have different roles, described in [numerical methods](docs/03_methods.md).

## 2. A better fit is not yet evidence for a fractional mechanism

The field example contains **25 approximate digitizations of a Barnett production figure**: 17 points through day 800 and eight later points. Reproducing the historical figure gives about a 29.5% reduction in fitting RMSE for the fractional models. A separate well-index control shows that allowing the integer model to recalibrate its well connection can close the corresponding fit gap. The well index changes both extraction and the evolving reservoir state.

A stricter comparison uses the same $10\times6$ grid and corrected Knudsen closure: calibrate three common parameters with the integer model, freeze them, then search only the fractional orders. Under this protocol, the curves almost coincide.

![Corrected spatial comparison: overlapping production curves and the small difference from the integer model](reports/figures/strict_comparison.png)

| Corrected, controlled model | Fit RMSE, 17 points | Later RMSE, 8 points | Conditional AICc |
|---|---:|---:|---:|
| Integer transport | 0.135232 | 0.22139960 | **−60.18** |
| Fractional diffusion + natural-fracture flow | 0.135220 | **0.22139841** | −47.63 |
| Fractional diffusion + pressure transport | 0.135225 | 0.22139985 | −47.63 |

RMSE is in $10^5\,\mathrm{m}^3/\mathrm{day}$. The largest relative improvement in later RMSE is **0.000535%**; the parameter penalty favors the integer model. Every tested order candidate lies within 1% of its family's minimum fitting SSE. At the 17 early observation times, the local Jacobian of log predicted rate with respect to log10 of NF permeability, NF porosity, and well-index multiplier has singular values approximately **4.49, 3.18, and 0.058**: a weak third direction under this parameter scaling.

These results describe a flat, conditional comparison. The common calibration reached its evaluation budget, and the later observations have been reused during development. They do not establish a global optimum or an independent field test. The earlier positive-exponent closure, well-index control, and corrected negative-exponent closure are kept as separate protocols in the [results and experiment index](reports/README.md).

## 3. Time memory helps a reduced model—but the full model changes the answer

A scalar Caputo relaxation provides a compact alternative to adding exponential populations:

```math
{}^CD_t^\alpha u=-\tau^{-\alpha}u,
\qquad u(0)=1,
\qquad q(t)=q_0u(t),
\qquad 0\lt\alpha\leq1.
```

At $\alpha=1$ this is ordinary exponential decline. On three rolling development splits, the three-parameter Caputo model has pooled log RMSE **0.2665**, compared with **0.2938** for a four-parameter biexponential model: a 9.27% reduction with one fewer parameter. It wins two forecast windows and loses the last.

![Reduced memory comparison: pooled error and all three forecast windows, including the final window where the biexponential model wins](reports/figures/memory_comparison.png)

The next experiment puts memory inside the kerogen adsorption inventory while retaining ordinary conservation of total gas. This is a stronger test: the coupled integer model already contains several exchange and relaxation scales. In the staged study of **18 PDE cases**, both fixed-space, same-timescale order profiles minimize training log SSE at the **integer time endpoint** once it is included; AICc favors instantaneous equilibrium. The preceding coupled-memory study likewise gives log RMSE 0.8708 for its Caputo case versus 0.8703 for its best integer-memory control.

The distinction matters. A fractional law can summarize unresolved dynamics without identifying a uniquely fractional physical mechanism. Eliminating hidden variables from even a linear integer system produces a history kernel; the [formulation](docs/02_formulation.md#4-separate-temporal-and-spatial-scale-extensions) shows that calculation. Bootstrap, synthetic positive/negative controls, desorption tests, and the unsuccessful new-well/pressure design remain in the [full results](reports/README.md).

## 4. More observations help; parameter recovery is a separate hurdle

The spatial studies ask what happens when observations retain information that a single well averages away. Two synthetic experiments provide different answers to different questions.

![Spatial inference: pressure observations improve fixed-grid selection, while cross-grid estimates of order and range remain biased](reports/figures/spatial_inference.png)

**Fixed-grid mechanism selection.** With 2% synthetic noise and 120 replicates per condition, well-rate-only data select the generating finite-range candidate in 58.3% of cases and the global candidate in 65.8%. Adding pressure observations raises both rates to 100% among six fixed candidates. This test holds the generating and inference grid aligned; it does not estimate arbitrary rock properties.

**Cross-grid recovery.** A separate experiment generates data on a $64\times32$ grid with order $s=1.35$ and interaction length $\ell=40$ m. Across 100 noise replicates, the finite family is selected on every tested inference grid. Yet the $48\times24$ and locally refined models select modal values $s=1.70$ and $\ell=20$ m. The same-grid self-check recovers the generating values. Selecting the right family has not removed discretization bias.

The local model uses **491 rather than 1,152 spatial degrees of freedom** and has held-out error about **1.12 times** that of the fine model. It reproduces the fine model efficiently, including its inference bias. This is a conservative linear spatial prototype, not adaptive refinement of the full nonlinear reservoir solver. The earlier 12-network multiscale study, finite-horizon PDE screen, five-grid resource study, and unresolved grid-stability tests are all retained in the [coverage guide](reports/coverage.md).

## Follow the equations, experiments, or code

| Starting point | What it contains |
|---|---|
| [Problem and observations](docs/01_problem.md) | The domain-to-inverse-problem abstraction and what the production record can constrain |
| [Mathematical formulation](docs/02_formulation.md) · [physical closures](docs/model_components.md) | Inventories, exchange, nonlocal operators, memory, stress coupling, and the well map |
| [Numerical methods](docs/03_methods.md) | Reflected Grünwald/flux construction, integer limits, BDF, L1 memory, fitting, and computational cost |
| [Evaluation design](docs/04_evaluation.md) | Controls, parameter permissions, error definitions, synthetic tests, and claim boundaries |
| [Results](reports/README.md) · [complete coverage](reports/coverage.md) | Historical reproductions, corrected comparisons, successful and unsuccessful studies, tables, and figures |
| [Research questions](docs/research_questions.md) | Earlier mathematical proposals, implemented alternatives, and open work |
| [Experiment commands](experiments/README.md) · [numerical verification](reports/numerical_verification.md) | Reproduction routes, dependencies, tests, and which calculations were rerun |
| [Data](data/README.md) · [provenance](docs/provenance.md) | Digitization, inherited model components, source versions, and attribution |

The package follows the same structure: `baseline.py` holds the four-continuum model, `fractional_reduced_model.py` the scalar memory experiments, `ke_time_memory_pde.py` the coupled adsorption extension, and `spatial_multiscale_models.py` the conservative graph prototypes. Seven study drivers connect these components to fixed experiment protocols. Saved tables and curves are included alongside the code, so each result can be inspected without repeating an expensive fit.

## Reproduce a first result

From the repository root, with Python 3.10 or newer:

```sh
python -m pip install -e ".[test]"
python -m pytest -q
python -m ftim.smoke
python experiments/render_summary.py
python experiments/render_research_figures.py
```

The tests check numerical properties and archived evidence. The smoke run advances the coupled model on a small grid. The last two commands regenerate the figures above from saved experiments, without fitting parameters. To check all three controlled spatial models against their archived predictions, run:

```sh
python experiments/verify_saved_parameters.py
```

In the tested Python 3.14.3 environment, these three BDF solves took about 64 seconds and reproduced every saved observation-level prediction exactly. **81 tests passed**; the independent-grid synthetic study was also rerun. [Numerical verification](reports/numerical_verification.md) records the scope. Full experiment commands and their larger costs are in the [run guide](experiments/README.md). New numerical runs write to ignored `outputs/`; the historical archive remains unchanged.

The Barnett series lacks pressure histories, well-control histories, measurement uncertainties, and independent spatial observations. The next decisive work is therefore to test whether a fractional parameter changes an observable response beyond what common physical parameters and discretization can explain. That conditional sensitivity analysis and independent field confirmation remain open.
