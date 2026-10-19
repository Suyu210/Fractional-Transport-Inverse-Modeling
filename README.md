# Fractional Transport and Inverse Modeling

**A Riesz space-fractional model of gas supply from nanopores to a producing well.**

Shale production connects two very different scales: gas stored in nanoporous organic and inorganic material, and rapid flow through natural and hydraulic fractures. FTIM represents that connection with four coupled continua, combines the relevant storage and transport mechanisms, and estimates spatial fractional orders from the production response.

This repository accompanies *Nonlocal Transport in Shale Gas Reservoirs: A Riesz Fractional Quadruple-Continuum Approach*. The main model, parameter tables, and results below follow the manuscript's spatial-fractional Barnett case. The study brings together **multiphysics modeling, conservative nonlocal discretization, stiff integration, and inverse parameter estimation**.

## Independent research increments

Two separately versioned studies extend the research toward finite-memory perception:

| Increment | New question and evidence |
|---|---|
| [Sound event detection](increments/audio-event-detection/README.md) | Causal acoustic history on real recordings; a foundation for fixed-capacity fractional memory |
| [Efficient memory for visual world models](increments/visual-world-memory/README.md) | Motion-aware memory, short-training-to-long-occlusion prediction, and temporal-kernel diagnostics |

Each increment has its own mathematical story, experiments, version and reproduction instructions. [Increment index](increments/README.md). The reservoir model and manuscript results below retain their original scope.

## From stored gas to a production curve

Kerogen stores free and adsorbed gas. The inorganic matrix and natural fractures carry that gas toward the hydraulic-fracture system and the well. These are overlapping continua with separate states and paired mass exchange:

```mermaid
flowchart LR
    K["Kerogen: storage, desorption, diffusion"] <-->|exchange| M["Inorganic matrix"]
    M <-->|exchange| N["Natural fractures"]
    N <-->|exchange| H["Hydraulic fractures"]
    H --> W["Well production"]
```

For molar densities $\mathbf m=(m_{ke},m_{ma},m_{nf},m_{hf})^T$, pressure is $p_i=ZRTm_i$. The four balances share the structure

```math
\frac{\partial\mathbf M(\mathbf m)}{\partial t}
=\mathcal T_{\mathbf s}(\mathbf m)+E\mathbf T(\mathbf m)-\mathbf q_w(\mathbf m),
\qquad \mathbf1^TE=0.
```

The nonlinear inventory $\mathbf M$ includes pressure-dependent pore volume and Langmuir adsorption. Within-continuum transport combines Knudsen diffusion, pressure-driven flow, surface diffusion, slip, and stress sensitivity. The incidence matrix $E$ pairs each exchange loss with the corresponding gain. Under the closed outer boundary, summing the balances leaves only well extraction.

This organization connects the physical terms to a single observation map, $q(t)=\mathcal H(\mathbf m(t))$: simulated gas production at the well. [Physical model components](docs/model_components.md) gives the complete closures and units.

## Spatial order connects local and nonlocal transport

Riesz operators add symmetric spatial coupling to selected transport terms. Their order $s$ lies between 1 and 2; at $s=2$, the model recovers classical second-order transport. The manuscript compares three configurations:

| Model | Matrix Knudsen diffusion | Natural-fracture pressure | Matrix pressure |
|---|---|---|---|
| Integer-order | Local | Local | Local |
| Diffusion-fractional | Riesz | Riesz | Local |
| Diffusion-and-pressure-fractional | Riesz | Riesz | Riesz |

Hydraulic-fracture transport, surface diffusion, and time derivatives retain their integer-order forms. A common reference length $L_r=\sqrt{L_xL_y}$ gives dimensionally consistent fractional coefficients:

```math
D_{K,i}^{(s_i)}=D_{K,i}L_r^{s_i-2},
\qquad
D_{K,i}=\frac{16}{3}\phi_i^{1/3}
\left(\frac{k_{i,0}RT}{\pi M_g}\right)^{1/2}.
```

This is the Knudsen convention in manuscript Eqs. (13)–(14). The [formulation](docs/02_formulation.md) connects it to the four inventory equations and the three model variants.

## A conservative route from equations to inference

The spatial discretization uses reflected Grünwald operators with zero row sums. For a variable transport coefficient, the fractional gradient is reconstructed on cell faces and assembled through a discrete divergence:

```math
R_s\mathbf1=0,\qquad
G_s=B^+R_s,\qquad
\mathcal L_s^h(u;A)=B\,\mathrm{diag}(A_f)\,G_su.
```

Here $B$ is the face-to-cell divergence, $B^+$ its Moore–Penrose pseudoinverse, and $A_f$ the face-averaged coefficient. Keeping the coefficient inside the flux preserves the conservative structure as pressure and material properties change.

The resulting stiff system is advanced by variable-order implicit **BDF**, using logarithmic density coordinates. A bounded **trust-region reflective least-squares** procedure fits the production residuals:

```math
\min_{\boldsymbol\theta_{\min}\leq\boldsymbol\theta\leq\boldsymbol\theta_{\max}}
\frac12\sum_{r=1}^{N}
\left[q(t_r;\boldsymbol\theta)-q_r^{obs}\right]^2.
```

The manuscript first calibrates natural-fracture permeability, porosity, and the well-index factor under integer-order conditions. Both fractional models share the calibrated permeability and porosity, then estimate their three spatial orders and well-index factor using multiple starts. [Numerical methods](docs/03_methods.md) explains the discretization and solver; [evaluation](docs/04_evaluation.md) defines the calibration and metrics.

## Barnett case: improved history matching

The case uses a **550 m × 145 m × 90 m** reservoir, initial pressure **20.34 MPa**, bottomhole pressure **3.69 MPa**, and temperature **352 K**. Figure 2 covers the first **800 days**, with 17 digitized production observations.

![Barnett production history match for the three manuscript models](reports/figures/paper_history_match.png)

*Curves are redrawn from the saved Figure 2 reproduction using the rounded manuscript parameters. The table below retains the values reported in manuscript Table 3.*

| Model | SSE | RMSE, $10^5~\mathrm{m}^3/\mathrm{day}$ | $R^2$ | AIC |
|---|---:|---:|---:|---:|
| Integer-order | 0.60601 | 0.18881 | 0.89839 | −50.67933 |
| Diffusion-fractional | **0.30106** | **0.13308** | **0.94952** | **−56.57206** |
| Diffusion-and-pressure-fractional | **0.30106** | **0.13308** | **0.94952** | −56.57205 |

For the manuscript's calibrated comparison, the diffusion-fractional model reduces SSE by **50.32%** and RMSE by **29.52%**, while increasing $R^2$ from **0.89839 to 0.94952**. The paper reports an AIC reduction of about **5.89**.

The fitted spatial orders show how the two formulations distribute nonlocal transport across the continua:

| Model | Kerogen order | Matrix order | Natural-fracture order |
|---|---:|---:|---:|
| Diffusion-fractional | 1.5215 | 1.9645 | 1.9413 |
| Diffusion-and-pressure-fractional | 1.7749 | 1.9954 | 1.1667 |

Both fractional configurations describe the production decline with essentially the same aggregate fit. The diffusion-fractional configuration therefore provides the more focused placement of nonlocal terms for this case: matrix diffusion and natural-fracture pressure transmission. The reported comparison includes the jointly calibrated orders and well-index factors.

[Manuscript results](reports/README.md) presents the complete parameter table, interpretation, and reproduction details. Reported table values and fresh calculations from rounded parameters are identified separately, so the manuscript's numerical record remains consistent.

## Reproduce the paper case

From the repository root, using Python 3.10 or newer:

```sh
python -m pip install -e ".[test]"
python -m pytest -q
python experiments/render_paper_results.py
python experiments/reproduce_paper.py
```

The plotting command regenerates the overview from saved curves. The reproduction command solves all three models from the manuscript parameter configuration, using its stated two-day maximum BDF step, and saves predictions and comparisons in ignored **outputs/**. It repeats the forward calculation from saved parameters. [The run guide](experiments/README.md) also describes the five-day setting used by the archived Figure 2 reconstruction.

## Explore the model and supporting studies

| Read | Contents |
|---|---|
| [Problem](docs/01_problem.md) | Multiscale storage, transport, and the production inverse problem |
| [Formulation](docs/02_formulation.md) · [physical closures](docs/model_components.md) | Four inventories, Riesz operators, exchange, stress effects, adsorption, and the well |
| [Methods](docs/03_methods.md) · [evaluation](docs/04_evaluation.md) | Conservative assembly, BDF, bounded fitting, and paper metrics |
| [Paper results](reports/README.md) | Manuscript Tables 2–3 and Figure 2 reproduction |
| [Additional studies](reports/additional_studies.md) · [complete index](reports/coverage.md) | Parameter controls, temporal memory, grid sensitivity, spatial observations, and local models |
| [Research questions](docs/research_questions.md) | Mathematical extensions and proposed measurement designs |
| [Data](data/README.md) · [sources](docs/provenance.md) | Input provenance and model attribution |
| [Numerical verification](reports/numerical_verification.md) | Tests, rerun calculations, and reproducibility records |

The additional studies retain the wider project's results under their own configurations. Temporal Caputo models, alternate constitutive conventions, and independent-grid synthetic experiments belong to that supporting research; the accompanying manuscript develops the spatial Riesz history-matching study presented above.
