# From four-continuum conservation to inverse modeling

The paper combines four coupled inventories with Riesz spatial transport, paired exchange, and a well-production map. Sections 1–3 describe that model, including the Knudsen convention used in the delivered manuscript. Section 4 records a separate constitutive audit; Section 5 contains the temporal-memory and finite-range extensions investigated outside the paper. The four-continuum framework and original solver come from the supervising research project.

```mermaid
flowchart TD
    A["Gas stored in pores; transport through fractures"] --> B["Four coupled inventories and paired exchange"]
    B --> C["Local or nonlocal spatial transport"]
    C --> D["Conservative spatial discretization"]
    D --> E["Time evolution of density and pressure"]
    E --> F["Well connection and observed production"]
    F --> G["Parameter estimation and identifiability"]
    G --> H["Three-model Barnett history matching"]
```

## 1. State, inventory, and conservation

Let the reservoir region be a rectangle with a prescribed thickness. At each position and time, the four molar densities form the vector below. Pressure follows an isothermal gas relation with fixed compressibility factor. Temperature, viscosity, geometry, initial pressure, and well pressure are scenario inputs; stress-dependent porosity and permeability are constitutive closures.

```math
\mathbf m=(m_{ke},m_{ma},m_{nf},m_{hf})^T,
\qquad p_i=ZRTm_i.
```

Here $Z$ is the gas compressibility factor, $R$ the gas constant, and $T$ temperature. Let the inventory per bulk volume in continuum $i$ be denoted by $M_i$. It need not depend only on that continuum's density. The implementation uses the following structure, with pressure-dependent porosities, kerogen fractions $\epsilon_{ke}$ and $\epsilon_{sd}$, and equilibrium adsorbed molar density $a_{eq}$:

```math
\begin{aligned}
\phi_s&=1-\phi_{ke}-\phi_{ma}-\phi_{nf},\\
a_{eq}(p)&=a_{max}\frac{p}{p_L+p},\\
M_{ke}&=\epsilon_{ke}(\phi_{ke}+\phi_{ma})m_{ke}
       +\epsilon_{sd}\phi_s a_{eq}(p_{ke}),\\
M_{ma}&=(1-\epsilon_{ke})(\phi_{ke}+\phi_{ma})m_{ma},\\
M_{nf}&=\phi_{nf}m_{nf},\qquad M_{hf}=\phi_{hf}m_{hf}.
\end{aligned}
```

$p_L$ and $a_{max}$ are the Langmuir pressure and maximum adsorbed density. The cross-dependence of the porosities produces off-diagonal entries in the storage Jacobian.

Write within-continuum transport as $\mathcal T_i$, exchange from one continuum to another as $T_{i,j}$, a possible matrix-boundary supply as $b_{ma}$, and the distributed well sink as $q_w$:

```math
\begin{aligned}
\partial_tM_{ke}&=\mathcal T_{ke}-T_{ke,ma},\\
\partial_tM_{ma}&=\mathcal T_{ma}+T_{ke,ma}-T_{ma,nf}+b_{ma},\\
\partial_tM_{nf}&=\mathcal T_{nf}+T_{ma,nf}-T_{nf,hf},\\
\partial_tM_{hf}&=\mathcal T_{hf}+T_{nf,hf}-q_w.
\end{aligned}
```

Every internal exchange occurs once with each sign. Equivalently, exchange has the form $E T$, where $E$ is the incidence matrix of the continuum connection graph and its columns sum to zero. With closed outer boundaries and boundary supply disabled:

```math
\frac{d}{dt}\int_\Omega\sum_i M_i\,dV
=-\int_\Omega q_w\,dV.
```

This balance constrains every extension. Keeping a constant field unchanged, conserving integrated inventory, preserving positive states, and dissipating energy are distinct mathematical properties.

## 2. Spatial nonlocality

A one-dimensional whole-space, constant-coefficient model explains the meaning of a spatial order:

```math
\partial_tu=-D_s(-\partial_{xx})^{s/2}u,
\qquad 1\lt s\leq2.
```

For a noninteger order, the whole-space operator can be expressed using a principal-value integral. This whole-space representation describes the nonlocal kernel; the finite-domain boundary treatment is specified by the discrete construction in the numerical methods.

```math
(-\partial_{xx})^{s/2}u(x)
=C_s\,\mathrm{PV}\int_{\mathbb R}
\frac{u(x)-u(y)}{|x-y|^{1+s}}\,dy,
\qquad 1\lt s\lt2.
```

$C_s$ is the normalization corresponding to Fourier symbol $\lvert\xi\rvert^s$. In Fourier space, the decay rate is:

```math
\partial_t\widehat u(\xi,t)=-\rho_s(\xi)\widehat u(\xi,t),
\qquad \rho_s(\xi)=D_s|\xi|^s.
```

The code sets a reference length and scales coefficients so their units remain consistent:

```math
L_{ref}=\sqrt{L_xL_y},\qquad D_s=D_2L_{ref}^{s-2},
\qquad [D_s]=\mathrm{length}^{s}/\mathrm{time}.
```

For a nonzero, fixed Fourier mode, define the dimensionless wave number $\kappa$. Then a local perturbation gives:

```math
\kappa=L_{ref}|\xi|,
\qquad \rho_s=\frac{D_2}{L_{ref}^2}\kappa^s,
\qquad
\frac{\delta\rho_s}{\rho_s}
\approx\frac{\delta D_2}{D_2}+\log(\kappa)\,\delta s.
```

Changing $D_2$ rescales the decay spectrum; changing $s$ changes relative decay across scales. A narrow range of observable scales can make those effects difficult to separate. This simplified linear calculation isolates the spectral effect of spatial order. Identifiability in the nonlinear reservoir system remains a separate research question.

The implemented two-dimensional operator sums one-dimensional operators along the coordinate axes. On the whole space its constant-coefficient transport generator has symbol

```math
-\bigl(\lvert\xi_x\rvert^s+\lvert\xi_y\rvert^s\bigr).
```

This generally differs from the rotationally invariant generator symbol

```math
-\bigl(\xi_x^2+\xi_y^2\bigr)^{s/2}.
```

Finite-domain fractional operators also require explicit boundary definitions; [Lischke et al., *What Is the Fractional Laplacian?*](https://arxiv.org/abs/1801.09767) discuss why different definitions have different boundary behavior.

The paper compares the following three spatial configurations; the supplemental constitutive audit uses the same operator choices with its own closure and calibration:

| Configuration | Kerogen/matrix Knudsen terms | Kerogen/matrix pressure terms | Natural-fracture pressure term | Other terms |
|---|---|---|---|---|
| Integer | Order 2 | Order 2 | Order 2 | Integer |
| Diffusion-fractional | Respective spatial orders | Order 2 | NF spatial order | Integer |
| Diffusion-and-pressure-fractional | Respective spatial orders | Same order as the corresponding continuum | NF spatial order | Integer |

Hydraulic-fracture transport and surface diffusion remain local; the base model has an ordinary first time derivative. All spatial orders set to 2 recover the local structure.

## 3. Constitutive conventions and the well observation

The delivered paper uses the following Knudsen closure in Eq. (13):

```math
D_K^{paper}=\frac{16}{3}\phi^{1/3}
\sqrt{\frac{k_0RT}{\pi M_g}},
```

where $M_g$ is gas molar mass, $\phi$ is the continuum porosity, and $k_0$ is its initial permeability. The [paper solver](../src/ftim/paper_model.py) retains this positive exponent for reproduction of Table 2 and Figure 2. Its dimensional reference-length scaling is the one described above. A separate negative-exponent audit is documented in Section 4; it defines a different experimental branch.

The output is a nonlinear observation of the state:

```math
q(t;\theta)=\mathcal H(\mathbf m(t;\theta),\theta).
```

The well sink acts at one hydraulic-fracture cell. Its implementation includes the well-index multiplier, cell-dependent equivalent radius, permeability, density, and the density difference from the prescribed well state. Cell volume, standard molar volume, time units, and a scenario rate scale convert the sink to production units. Changing the well index changes extraction and therefore the subsequent state trajectory; it is not only a rescaling of the plotted output.

## 4. Additional study: a different Knudsen convention

The supplementary constitutive audit considers

```math
D_K^{audit}=\frac{16}{3}\phi^{-1/3}
\sqrt{\frac{k_0RT}{\pi M_g}}.
```

Its internal derivation assumes a pore Knudsen coefficient, capillary permeability, and tortuosity convention:

```math
D_{K,pore}=\frac{2r}{3}\sqrt{\frac{8RT}{\pi M_g}},
\qquad k_0=\frac{\phi r^2}{8\tau},
\qquad D_K=D_{K,pore}/\tau,
\qquad \tau=\phi^{-1/3}.
```

Under these assumptions the negative exponent follows algebraically, with audited/paper diffusivity ratio $\phi^{-2/3}$. The corresponding [supplementary solver](../src/ftim/baseline.py) and fixed-common-parameter studies retain that convention. The exact correspondence between these tortuosity and effective-diffusivity definitions and the original constitutive sources remains unresolved. The two formula versions therefore have separate parameter sets, curves, and result tables.

## 5. Additional studies: temporal memory and spatial interaction length

The paper retains an ordinary first time derivative. The separate reduced time-memory model is scalar Caputo relaxation. The full-PDE extension instead introduces dynamic adsorbed populations in the kerogen inventory:

```math
\tau_j^{\alpha_j}\,{}^CD_t^{\alpha_j}a_j
=a_{eq}(p_{ke})-a_j,
\qquad 0\lt\alpha_j\leq1,
\qquad a=\sum_jw_ja_j,
\qquad w_j\gt0,\quad\sum_jw_j=1.
```

Total inventory still obeys ordinary mass conservation. An order of 1 gives integer sorption kinetics; multiple integer populations provide a stronger baseline than a single relaxation time. The temporal order controls adsorption relaxation, while the spatial orders control within-continuum transport.

Hidden integer dynamics can also create memory. For a linearized system with retained state $x$ and hidden state $z$, eliminating $z$ yields:

```math
\begin{aligned}
\dot x&=Ax+Bz,\qquad \dot z=Cx+Dz,\\
\dot x(t)&=Ax(t)+Be^{Dt}z(0)
+\int_0^t Be^{D(t-\tau)}Cx(\tau)\,d\tau.
\end{aligned}
```

This exact linear calculation explains one way an integer four-continuum system can generate long tails. Deriving a Caputo approximation for the nonlinear model remains an analytical question.

The spatial prototype modifies discrete off-diagonal weights using physical distance:

```math
w_{ij}^{finite}=w_{ij}^{Riesz}
\mathbf1_{d_{ij}\leq\ell}\exp(-d_{ij}/\ell_t).
```

Here $\ell$ is a cutoff length and $\ell_t$ a tempering length, both distinct from grid spacing and $L_{ref}$. The construction modifies the project's coordinate-separable discrete operator. Its relation to a rotationally invariant continuous kernel remains an open discretization question. Exponential tempering has a separate mathematical literature, including [Zhang, Deng, and Karniadakis (2018)](https://doi.org/10.1137/17M1151791); connecting that continuous theory to this discrete scheme requires further analysis.

The [model-component reference](model_components.md) expands the constitutive closures, exchange terms, and well coupling. See [methods](03_methods.md) for the discrete construction and [evaluation](04_evaluation.md) for what is actually tested.
