# Numerical methods: conserving the model, solving the inverse problem

The paper follows a nested sequence: construct the spatial operator, evaluate nonlinear storage and fluxes, integrate the state, map it to well production, and fit parameters. **Riesz defines spatial coupling; Grünwald weights discretize it; BDF integrates the stiff state equations; trust-region reflective least squares fits the paper models.** The integer endpoint links all three spatial configurations to the same local transport structure.

The [paper model](../src/ftim/paper_model.py) uses the manuscript's Knudsen convention with the shared spatial, storage, and BDF routines in [baseline.py](../src/ftim/baseline.py). Section 3 describes paper calibration. Sections 4–7 cover the additional controlled fits, [reduced memory](../src/ftim/fractional_reduced_model.py), [coupled memory](../src/ftim/ke_time_memory_pde.py), and [spatial prototypes](../src/ftim/spatial_multiscale_models.py). The [experiment guide](../experiments/README.md) provides the corresponding commands.

## 1. Conservative Grünwald spatial construction

For a one-dimensional grid of $n$ cells with spacing $h$, the Grünwald coefficients satisfy:

```math
g_0=1,\qquad
g_k=\left(1-\frac{s+1}{k}\right)g_{k-1}.
```

The code assembles a shifted left stencil, combines it with its transpose using the Riesz normalization, and then replaces each diagonal entry by minus the sum of its off-diagonal row. The resulting matrix is symmetric and satisfies:

```math
R_s\mathbf1=0,\qquad \mathbf1^TR_s=0.
```

The first identity preserves a constant field. The second conserves the unweighted sum on an equal-volume grid. At order 2 the weights reduce to $(1,-2,1)$, and the construction recovers the local no-flux stencil.

For symmetric nonnegative off-diagonal weights, its quadratic form also satisfies:

```math
u^TR_su=-\frac12\sum_{i\ne j}(R_s)_{ij}(u_i-u_j)^2\leq0.
```

This gives energy dissipation for the constant-coefficient matrix. Positivity, stability, and convergence for the nonlinear variable-coefficient system remain open analytical questions. The function named `reflecting` implements a discrete closed boundary by diagonal correction; relating it to a continuous reflected process is a further modeling step.

### Variable coefficients inside a flux

Let $B$ map internal face fluxes to cell divergence, using opposite signs for the two cells sharing a face. Its columns sum to zero. The code constructs a fractional face gradient using the Moore–Penrose pseudoinverse:

```math
G_s=B^+R_s,
\qquad
\mathcal L_s^h(u;A)=B\,\mathrm{diag}(A_f)G_su.
```

$A_f$ is the arithmetic average of the neighboring cell coefficients. Closed-boundary conservation follows from the outer divergence. Constant preservation follows from $G_s\mathbf 1=0$. On the connected one-dimensional grid, the columns of $R_s$ belong to the range of $B$; consequently the constant-coefficient factorization reproduces $R_s$. At order 2 it gives the ordinary two-point flux.

The two-dimensional implementation applies this construction along each row and column. It caches factors for each encountered order. Spatial nonlocality makes the one-dimensional matrices dense even though the divergence uses neighboring faces. A direct operator application costs approximately:

```math
O(n_x^2n_y+n_xn_y^2),
```

per transported field, with factor storage of order $n_x^2+n_y^2$. The current implementation uses dense directional products. The pseudoinverse factorization preserves constants and conserves the closed-domain sum; energy dissipation for spatially varying coefficients remains to be analyzed.

## 2. Nonlinear storage and BDF integration

The semi-discrete state equation is:

```math
J_M(\mathbf m)\dot{\mathbf m}=F(\mathbf m;\theta),
\qquad J_M=\frac{\partial\mathbf M}{\partial\mathbf m}.
```

The implementation evaluates the small storage blocks at each cell and solves for density derivatives before passing them to an ODE time integrator. This reduction depends on invertible, sufficiently well-conditioned local storage blocks.

Log densities make the working state positive:

```math
y=\log\mathbf m,\qquad
\dot y=\mathrm{diag}(\mathbf m)^{-1}J_M(\mathbf m)^{-1}F(\mathbf m;\theta).
```

The code clips trial log states to a finite numerical range, reconstructs positive densities by exponentiation, and converts seconds to days in the right-hand side. Continuous-system positivity over the full parameter domain remains a separate analytical question.

Fast fracture transport and slow storage/exchange create stiffness. The paper specifies SciPy's implicit BDF integrator with relative tolerance $3\times10^{-5}$, absolute tolerance $10^{-7}$, and maximum step **2 days**. The saved Figure 2 reconstruction used a **5-day** maximum; the reproduction command exposes both settings, with 2 days as its default. The supplementary strict archived predictions used a **20-day** maximum. These execution settings are recorded separately. BDF adapts its numerical order between 1 and 5. Those are integration orders, not time-fractional derivatives. [SciPy BDF documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.BDF.html).

The current BDF call uses a dense Jacobian approximation, with quadratic storage and cubic worst-case direct-factorization cost in the number of states. Actual run time also depends on time steps, nonlinear iterations, and repeated evaluations. Sparse derivatives, matrix-free methods, and fast nonlocal products are directions for reducing these costs.

## 3. Paper calibration: common fracture properties and fitted orders

For a selected parameter vector, the production residual is minimized subject to bounds:

```math
\min_{\theta\in[\theta_{min},\theta_{max}]}
\frac12\sum_{r=1}^{N}
\bigl(q(t_r;\theta)-q_r^{obs}\bigr)^2.
```

The paper fits the 17 production observations through day 800 with a linear-rate residual. NF permeability, NF porosity, and the well-index multiplier use base-10 logarithmic coordinates to enforce positivity over their bounds. Preliminary parameter screening uses a 4 × 3 grid; the reported history curves use 10 × 6.

The integer model first calibrates NF permeability, NF porosity, and well index. Its permeability and porosity are shared by both fractional models. Each fractional model then estimates three spatial orders and its own well-index multiplier, initialized from the integer value. The manuscript specifies five order starting points and SciPy's bounded trust-region reflective (`trf`) least-squares method. The two fractional models therefore retain the same base fracture properties while allowing different orders and well connections.

Table 2 records the resulting parameter sets. [Paper reproduction](../experiments/reproduce_paper.py) evaluates the path from those parameters to Figure 2. The reported calibration is a bounded multistart search over local least-squares solutions. Its parameter estimates are archived; reproduction in this checkout covers their forward solutions. [SciPy least_squares documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html).

## 4. Additional studies: controlled parameter searches

The following protocols answer questions beyond the paper history match. Positive physical parameters continue to use log coordinates where stated. Reduced relaxation fits instead use log-rate residuals, changing the objective and associated information criteria.

| Computation | Implemented strategy | Interpretation |
|---|---|---|
| Well-index control using the supplied spatial solver | Bounded least squares with integer well-index refitting on the fine grid | Measures the contribution of well calibration within that control |
| Corrected-formula strict comparison | Adaptive Nelder–Mead with a bounds penalty for common parameters, followed by a discrete/refined search over spatial orders | Best evaluated candidate within the recorded budget and conditional search space |
| Reduced time-memory models | Bounded multistart least squares on log-rate residuals | Comparison of low-dimensional relaxation families |
| NF profiles and staged time study | Frozen common parameters and enumerated order candidates | Mechanism increments conditional on the fixed baseline |

The supplemental least-squares branches use SciPy's trust-region reflective (`trf`) method. Multiple starting points explore distinct local solutions within the specified bounds.

The strict common-parameter runs reached their evaluation budgets; the records retain the best candidate and termination status. Parameter identifiability depends on the sensitivity of the observed response to distinct parameter changes. Nearly aligned response directions allow multiple parameter combinations to fit similarly, even with successful optimization.

## 5. Additional studies: Caputo memory and L1 time stepping

The scalar memory branch solves:

```math
{}^CD_t^\alpha y=-\tau^{-\alpha}y,
\qquad y(0)=1,
\qquad 0\lt\alpha\leq1.
```

It uses uniform-step L1 history weights. For a noninteger order:

```math
b_j=(j+1)^{1-\alpha}-j^{1-\alpha},
\qquad
{}^CD_t^\alpha a(t_n)\approx
\frac{1}{\Gamma(2-\alpha)\Delta t^\alpha}
\sum_{j=0}^{n-1}b_j(a_{n-j}-a_{n-j-1}).
```

At order 1, the implementation takes the backward-Euler integer limit explicitly. Initial weak singularities can affect observed convergence, so numerical step comparisons accompany the nested-limit tests. The L1 construction follows established fractional time discretization; [Lin and Xu (2007)](https://doi.org/10.1016/j.jcp.2007.02.001) analyze it for a specified diffusion problem. The nonlinear reservoir extension is assessed here through numerical step comparisons and conservation checks.

For full-PDE dynamic sorption, each trial pressure determines the new adsorbed state algebraically from the L1 history. This eliminates adsorption populations from the nonlinear unknown vector at the current step, leaving four density fields. The total-inventory balance uses ordinary time increments. A nonlinear implicit solve is performed at every fixed step, with mass and scaled-residual checks. This memory solver is a separate time-stepping path from the base BDF solver.

Direct history summation costs $O(N_t^2)$ operations and $O(N_t)$ storage per scalar history. For memory in every spatial cell, these costs also scale with the number of cells and populations. Sum-of-exponentials or other fast-history methods are future implementation options.

## 6. Additional studies: finite interaction lengths and local refinement

The finite-range prototype truncates and exponentially tempers the existing off-diagonal directional weights, then rebuilds the diagonal. Symmetry, constant preservation, and closed-domain conservation are retained for that discrete construction. The NF-only wrapper can insert it into the four-continuum forward solver.

A separate **linear graph-transport prototype** studies spatial observations and local refinement. It uses positive harmonic-mean conductances and a graph Laplacian. Given fine-grid stiffness and mass matrices, piecewise-constant prolongation $P$ defines:

```math
A_c=P^TA_fP,\qquad M_c=P^TM_fP.
```

Cells near fracture channels, sensors, and source/sink locations retain their fine resolution, while others are aggregated. The projected linear system uses implicit Euler and sparse factorization. The global piecewise-constant projection conserves mass but represents channel gradients poorly in the experiments; local retention improves those responses. Extending this linear prototype to adaptive unstructured grids for the full nonlinear four-continuum PDE remains future work.

## 7. Additional studies: identifiability diagnostics

Existing code computes central-difference sensitivities of training log production to the three log common parameters and examines their singular values. Profiles, reduced-model block bootstrap, and synthetic positive/negative controls provide additional conditional diagnostics.

A proposed extension would separate order sensitivity from common-parameter compensation. For a whitened local observation vector:

```math
\delta\widetilde{\mathbf q}\approx J_\eta\delta\eta+J_s\delta\mathbf s,
\qquad P_\eta=J_\eta J_\eta^+,
\qquad J_{s\mid\eta}=(I-P_\eta)J_s.
```

Under a local linear model with whitened errors, unconstrained nuisance perturbations, and no additional nuisance prior, the corresponding conditional information matrix is:

```math
\mathcal I_{s\mid\eta}=J_s^T(I-P_\eta)J_s.
```

Computing this conditional-order projection is an open experiment. It would measure the order-response component orthogonal to common-parameter sensitivities. Both the proposed projection and the existing SVD describe local information. Global identifiability, active bounds, nonlinear effects, and prior information require further analysis.
