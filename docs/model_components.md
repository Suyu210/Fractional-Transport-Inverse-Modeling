# Physical components of the four-continuum model

The paper connects gas storage in nanopores to fracture-fed well production through adsorption, diffusion, pressure-driven transport, and exchange. This page records those shared physical components. The [paper model](../src/ftim/paper_model.py) uses Eq. (13)'s positive one-third porosity power in the Knudsen coefficient; the storage, exchange, well coupling, and numerical routines are shared with [the four-continuum solver](../src/ftim/baseline.py). The three paper configurations differ in their spatial operators and calibrated orders and well index.

The [conservation formulation](02_formulation.md) defines the four molar densities $m_{ke}$, $m_{ma}$, $m_{nf}$, and $m_{hf}$, their inventories, and the selected spatial operators. Below, $c=ZRT$, pressure is $p_i=c m_i$, viscosity is $\mu$, and the initial density is $m_0=p_0/c$. The scenario combines inherited constitutive assumptions with effective parameters calibrated from production. These roles define how each parameter enters the model and how its value is interpreted.

## Storage and conductivity respond differently to depletion

The same pressure depletion drives two exponential closures:

```math
\Delta p_i=\frac{p_0-p_i}{10^6},\qquad
\phi_i=\phi_{i,0}e^{-c_\phi\Delta p_i},\qquad
f_i=e^{-c_k\Delta p_i}.
```

Pressures in the numerator are in pascals, so $\Delta p_i$ is in MPa and $c_\phi$, $c_k$ have units MPa inverse. The implementation clips the exponents at finite floating-point limits. Kerogen, inorganic-matrix, and NF porosities vary with their own pressures. HF storage uses a fixed $\phi_{hf}$, while HF conductivity still receives the stress factor $f_{hf}$.

Kerogen and matrix pressure-driven flow use $k_{i,\mathrm{flow}}=k_{i,0}f_i$. Their intercontinuum exchange uses a different effective permeability:

```math
\begin{aligned}
\chi_{ke}&=\epsilon_{ke}(\phi_{ke}+\phi_{ma}),\qquad
\chi_{ma}=\phi_{ma},\\
k_{i,transfer}
&=k_{i,0}f_i\left(1+\frac{\chi_iD_{K,i}\mu}{p_i k_{i,0}}\right),
\qquad i\in\{ke,ma\}.
\end{aligned}
```

The extra Knudsen contribution therefore enters the transfer closure as well as the separately represented density-diffusion term. Keeping $k_{i,\mathrm{transfer}}$ distinct from $k_{i,\mathrm{flow}}$ preserves the paper's separation of pressure and diffusion contributions. The paper's positive-exponent closure and the supplemental negative-exponent branch are distinguished in [the formulation](02_formulation.md#3-constitutive-conventions-and-the-well-observation).

NF and HF instead use a pressure-dependent slip permeability:

```math
\begin{aligned}
k_{i,app}&=\lambda_i k_{i,0}
\left(1+\frac{b_i}{p_i}\right)f_i,\\
b_i&=\frac{\mu d_i}{k_{i,0}},\qquad
d_i=\frac{4k_{i,0}}{2.8284\sqrt{k_{i,0}/\phi_i}}
\sqrt{\frac{\pi RT}{2M_g}},\qquad i\in\{nf,hf\}.
\end{aligned}
```

Here $M_g$ is gas molar mass and $\lambda_i$ is a permeability multiplier. The formula reproduces the numerical constant and convention in `constitutive_state`; for HF it uses fixed porosity. This fracture-slip closure is distinct from the kerogen/matrix Knudsen coefficient. The [paper configuration](../data/paper_parameters.json) sets both fracture permeability multipliers to 1, as does the supplemental strict comparison.

## Adsorption contributes to storage and to a local surface flux

Equilibrium adsorbed density follows the Langmuir relation:

```math
a_{eq}(p_{ke})=a_{max}\frac{p_{ke}}{p_L+p_{ke}},\qquad
\frac{da_{eq}}{dm_{ke}}
=a_{max}\frac{p_Lc}{(p_L+p_{ke})^2}.
```

The solid fraction is $\phi_s=1-\phi_{ke}-\phi_{ma}-\phi_{nf}$. The kerogen equation contains ordinary surface diffusion of this adsorbed density, with coefficient $\epsilon_{sd}\phi_s D_{\mathrm{surface}}$. This term remains local in all three paper configurations. Equilibrium adsorption changes instantaneous storage and surface transport. The separate [dynamic-sorption extension](02_formulation.md#5-additional-studies-temporal-memory-and-spatial-interaction-length) adds explicit temporal history in a supplemental study.

For reference, the within-continuum terms are:

| Continuum | Density diffusion | Pressure-driven transport | Surface diffusion |
|---|---|---|---|
| Kerogen | Coefficient $\epsilon_{ke}(\phi_{ke}+\phi_{ma})D_{ke,s}$; local or fractional | Mobility $m_{ke}k_{ke,\mathrm{flow}}/\mu$; local or fractional | Ordinary diffusion of $a_{eq}$ |
| Inorganic matrix | Coefficient $(1-\epsilon_{ke})(\phi_{ke}+\phi_{ma})D_{ma,s}$; local or fractional | Mobility $m_{ma}k_{ma,\mathrm{flow}}/\mu$; local or fractional | None |
| Natural fractures | No separate matrix-style density-diffusion term | Mobility $m_{nf}k_{nf,\mathrm{app}}/\mu$; local or fractional | None |
| Hydraulic fractures | No separate matrix-style density-diffusion term | Ordinary transport with slip and stress corrections | None |

$D_{i,s}$ includes the relevant diffusivity multiplier and reference-length scaling. The NF pressure term receives the same dimensional scaling when fractional. Exactly which entries become fractional is a comparison setting, given in [the three-model table](02_formulation.md#2-spatial-nonlocality).

## Exchange connects inventories without creating gas

Each transfer has the form

```math
T_{ij}=\lambda_{ij}\frac{c}{\mu}\,m_i k_{ij}\sigma_{ij}(m_i-m_j).
```

The permeability $k_{ij}$ is $k_{ke,\mathrm{transfer}}$, $k_{ma,\mathrm{transfer}}$, or $k_{nf,\mathrm{app}}$ for the three successive links. The $\lambda_{ij}$ are exchange multipliers. The geometric factors use a kerogen spacing $l_{ke}$ and an NF spacing $l_{nf}$:

```math
\begin{aligned}
\sigma_{ke,ma}&=\frac{8}{l_{ke}^2},\\
\sigma_{ma,nf}&=\frac{8}{l_{nf}^2}V(m_{ma},m_{nf}),\qquad
\sigma_{nf,hf}=\frac{8}{l_{nf}^2}V(m_{nf},m_{hf}),\\
V(u,v)&=\max\left(0,\frac{2m_0-u-v}{2(m_0-u)}\right).
\end{aligned}
```

The last two links use the inherited Vermeulen-type transient factor. Near $2(m_0-u)=0$, specifically within $10^{-10}m_0$, the implementation substitutes 1 for the ratio before clipping negative values. This substitution specifies the numerical convention at the initial state; the general limiting ratio depends on the path of approach. Each computed transfer is subtracted from one inventory equation and added to the other. Exchange is bidirectional: its sign reverses when the density ordering reverses.

The paper configuration and the supplemental strict comparison fix all exchange multipliers at 1. Earlier broad exploratory fits allowed them to vary. Those permissions matter because changing an exchange timescale also changes the production tail.

## The well is part of the dynamics

At the selected HF cell, with spacings $\Delta x$, $\Delta y$ and well radius $r_w$, the sink is

```math
\begin{aligned}
r_e&=0.14\sqrt{\Delta x^2+\Delta y^2},\qquad
m_w=\frac{p_w}{c},\\
q_{w,cell}&=
\lambda_w\frac{k_{hf,app}m_{hf}c}{\mu}
\frac{\theta_w}{\log(r_e/r_w)}
\frac{m_{hf}-m_w}{\Delta x\Delta y}.
\end{aligned}
```

The sink is zero in the other cells. $\theta_w$ is the well-angle factor and $\lambda_w$ the fitted well-index multiplier. The manuscript defines this multiplier after Eq. (25) and estimates it in Section 3.4 and Table 2; the equation above makes its role in the implemented well sink explicit. This connection requires a meaningful positive logarithmic radius ratio. The model starts all four continua at the same initial pressure, imposes a constant well pressure, and integrates depletion.

The plotted production rate, in units of $10^5~\mathrm{m}^3/\mathrm{day}$, is

```math
q_{plot}=c_q\frac{86400\,V_{std}}{10^5}
\sum_{cells}q_{w,cell}\,\Delta x\Delta y H.
```

$V_{std}$ is the standard molar volume, $H$ the thickness, and $c_q$ the scenario rate multiplier. The paper reproduction and supplemental strict study use $c_q=1$; earlier exploratory searches tested rate scales. The well-index multiplier changes the extraction in the state equations as well as the observed rate. Refining the grid also changes $r_e$. The supplemental [well-index control](../reports/archive/well_index_control/fair_integer_control_results.json) studies this coupling under its own calibration protocol.

An optional external-matrix boundary supply is implemented as $h(m_0-m_{ma})/\Delta x$ on vertical boundary faces and the analogous expression with $\Delta y$ on horizontal faces. Corner cells receive both face contributions. The paper scenario and the controlled closed-domain comparisons use $h=0$. When enabled for other scenarios, it is an external source included in the mass balance.

## The storage Jacobian has physical cross terms

Pressure-dependent shared pore and solid fractions couple the storage derivatives even though there is a separate density in each continuum. With row and column order $(\mathrm{ke},\mathrm{ma},\mathrm{nf},\mathrm{hf})$, the local Jacobian is

```math
J_M=
\begin{pmatrix}
J_{00}&J_{01}&J_{02}&0\\
J_{10}&J_{11}&0&0\\
0&0&J_{22}&0\\
0&0&0&\phi_{hf}
\end{pmatrix}.
```

For example, with $\phi_i'=d\phi_i/dm_i$,

```math
\phi_i'=\phi_i c_\phi\frac{c}{10^6},\qquad
J_{01}=\epsilon_{ke}m_{ke}\phi_{ma}'
-\epsilon_{sd}a_{eq}\phi_{ma}',\qquad
J_{02}=-\epsilon_{sd}a_{eq}\phi_{nf}'.
```

The first cross term includes changing free pore volume and changing adsorbing solid volume; the second comes from the latter. The code first solves the NF and HF scalar blocks, then the kerogen/matrix $2\times2$ block. Its determinant must stay nonzero. Existing algebraic reconstruction checks verify the implemented block solve. Uniform conditioning over the full admissible parameter set remains an analytical question.

## Assumptions that set the scope

The implemented scenario is two-dimensional with prescribed thickness, single gas phase, isothermal, constant $Z$ and viscosity, a single HF well cell, and no mechanical displacement equation. Stress sensitivity enters through a constitutive pressure correction. Water displacement, thermal transport, evolving fracture geometry, composition changes, and measured operations are outside the present simulator. These simplifications belong in any interpretation of the fitted effective parameters.

The corresponding code locations are `porosity_stress`, `adsorbed_density`, `constitutive_state`, `transfer_terms`, `organic_equation_rhs`, `usrd_boundary_source`, `well_sink`, `storage_jacobian`, and `solve` in [baseline.py](../src/ftim/baseline.py). [Evaluation](04_evaluation.md) distinguishes the checks completed for these equations from the remaining numerical and physical questions.
