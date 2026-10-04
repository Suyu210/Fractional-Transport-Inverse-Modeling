# Numerical methods and their roles

The base computation follows a nested sequence: construct a spatial transport operator, evaluate nonlinear storage and fluxes, integrate the state, map the state to production, and fit a selected parameter subset. **Riesz specifies a spatial model; Grünwald weights discretize it; BDF integrates the resulting stiff ordinary system; TRF is one of the parameter-estimation methods used in the project.** The corrected strict comparison uses a different outer search, described below.

The [baseline solver](../src/ftim/baseline.py) contains the spatial and BDF methods; [strict calibration](../src/ftim/rerun_knudsen_fixed.py), [reduced memory](../src/ftim/fractional_reduced_model.py), [coupled memory](../src/ftim/ke_time_memory_pde.py), and [spatial prototypes](../src/ftim/spatial_multiscale_models.py) retain their separate roles. Runnable protocols belong in [experiments](../experiments/README.md). This document explains the algorithms without treating every historical implementation branch as one identical procedure.

## 1. Conservative Grünwald spatial construction

For a one-dimensional grid of `n` cells with spacing `h`, the Grünwald coefficients satisfy:

```math
g_0=1,\qquad
g_k=\left(1-\frac{s+1}{k}\right)g_{k-1}.
```

The code assembles a shifted left stencil, combines it with its transpose using the Riesz normalization, and then replaces each diagonal entry by minus the sum of its off-diagonal row. The resulting matrix is symmetric and satisfies:

```math
R_s\mathbf1=0,\qquad \mathbf1^TR_s=0.
```

The first identity preserves a constant field. The second conserves the unweighted sum on an equal-volume grid. At order 2 the weights reduce to `1, -2, 1`, and the construction recovers the local no-flux stencil.

For symmetric nonnegative off-diagonal weights, its quadratic form also satisfies:

```math
u^TR_su=-\frac12\sum_{i\ne j}(R_s)_{ij}(u_i-u_j)^2\leq0.
```

This is a property of that constant-coefficient matrix. It does not by itself prove positivity, stability, or convergence of every nonlinear variable-coefficient extension. The historical function name contains `reflecting`; the implemented diagonal correction defines the discrete closed boundary. A correspondence to a particular continuous reflected process requires further analysis.

### Variable coefficients inside a flux

Let `B` map internal face fluxes to cell divergence, using opposite signs for the two cells sharing a face. Its columns sum to zero. The code constructs a fractional face gradient using the Moore–Penrose pseudoinverse:

```math
G_s=B^+R_s,
\qquad
\mathcal L_s^h(u;A)=B\,\mathrm{diag}(A_f)G_su.
```

`A_f` is the arithmetic average of the neighboring cell coefficients. Closed-boundary conservation follows from the outer divergence. Constant preservation follows from `G_s 1 = 0`. On the connected one-dimensional grid, the columns of `R_s` belong to the range of `B`; consequently the constant-coefficient factorization reproduces `R_s`. At order 2 it gives the ordinary two-point flux.

The two-dimensional implementation applies this construction along each row and column. It caches factors for each encountered order. Spatial nonlocality makes the one-dimensional matrices dense even though the divergence uses neighboring faces. A direct operator application costs approximately:

```math
O(n_x^2n_y+n_xn_y^2),
```

per transported field, with factor storage of order `n_x^2 + n_y^2`. This describes the current dense directional construction, not an FFT-accelerated implementation. Energy dissipation with spatially varying coefficients needs its own proof; the pseudoinverse factorization guarantees the conservation identities above without establishing every stronger property.

## 2. Nonlinear storage and BDF integration

The semi-discrete state equation is:

```math
J_M(\mathbf m)\dot{\mathbf m}=F(\mathbf m;\theta),
\qquad J_M=\frac{\partial\mathbf M}{\partial\mathbf m}.
```

The implementation evaluates the small storage blocks at each cell and solves for density derivatives explicitly before calling the time integrator. It therefore uses an ODE interface, rather than a general-purpose differential-algebraic solver. Singular or ill-conditioned storage blocks would be a separate failure mode.

Log densities make the working state positive:

```math
y=\log\mathbf m,\qquad
\dot y=\mathrm{diag}(\mathbf m)^{-1}J_M(\mathbf m)^{-1}F(\mathbf m;\theta).
```

The code includes finite-range clipping when evaluating trial states and converts seconds to days in the right-hand side. That numerical protection is not a proof that the continuous system preserves positivity under all admissible parameters.

Fast fracture transport and slow storage/exchange create stiffness. The base solver uses SciPy's implicit BDF integrator with relative tolerance `3e-5` and absolute tolerance `1e-7`; the maximum time step depends on the experiment. BDF adapts its numerical order between 1 and 5. Those are integration orders, not time-fractional derivatives. [SciPy BDF documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.BDF.html).

The baseline call supplies no sparse Jacobian structure. A dense Jacobian has quadratic storage and its direct factorization has cubic worst-case cost in the number of states. Actual run time also depends on time steps, nonlinear iterations, and repeated evaluations. Sparse derivatives, matrix-free methods, and fast nonlocal products are possible improvements, not implemented speedups claimed by this project.

## 3. Parameter estimation and comparison protocols

For a selected parameter vector, the production residual is minimized subject to bounds:

```math
\min_{\theta\in[\theta_{min},\theta_{max}]}
\frac12\sum_{r=1}^{N}
\bigl(q(t_r;\theta)-q_r^{obs}\bigr)^2.
```

Positive parameters such as NF permeability, NF porosity, and the well-index multiplier are often fitted in base-10 logarithms. Reduced relaxation fits instead use log-rate residuals. The residual definition is part of the experiment and changes the meaning of the objective and information criteria.

| Computation | Implemented strategy | Interpretation |
|---|---|---|
| Historical optimized spatial solver | Bounded nonlinear least squares; common parameters fitted on a coarse grid, followed by fine-grid multistart order fitting with optional well-index refitting | Conditional local optima; coarse/fine and well-index permissions must be stated |
| Corrected-formula strict comparison | Adaptive Nelder–Mead with a bounds penalty for common parameters, followed by a discrete/refined search over spatial orders | Budget-limited conditional search; not a TRF result or a global optimum |
| Reduced time-memory models | Bounded multistart least squares on log-rate residuals | Comparison of low-dimensional relaxation families |
| NF profiles and staged time study | Frozen common parameters and enumerated order candidates | Mechanism increments conditional on the fixed baseline |

The least-squares branches use SciPy's trust-region reflective (`trf`) method. It seeks a local bounded least-squares solution; several starts do not establish global optimality. [SciPy least_squares documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html).

The strict common-parameter runs exhausted their stated evaluation budgets. Reports therefore retain the best evaluated candidate and the termination status. A fitted value can also be weakly identified even when the optimizer terminates successfully. Improving the optimizer cannot create observation directions that the data do not contain.

## 4. Caputo memory and L1 time stepping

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

At order 1, the implementation takes the backward-Euler integer limit explicitly. Initial weak singularities can affect observed convergence, so numerical step comparisons accompany the nested-limit tests. The L1 construction belongs to established fractional time discretization; see [Lin and Xu (2007)](https://doi.org/10.1016/j.jcp.2007.02.001). Their analysis of a specified diffusion problem does not provide a theorem for this nonlinear reservoir system.

For full-PDE dynamic sorption, each trial pressure determines the new adsorbed state algebraically from the L1 history. This eliminates adsorption populations from the nonlinear unknown vector at the current step, leaving four density fields. The total-inventory balance uses ordinary time increments. A nonlinear implicit solve is performed at every fixed step, with mass and scaled-residual checks. This memory solver is a separate time-stepping path from the base BDF solver.

Direct history summation costs `O(N_t^2)` operations and `O(N_t)` storage per scalar history. For memory in every spatial cell, these costs also scale with the number of cells and populations. Sum-of-exponentials or other fast-history methods are future implementation options.

## 5. Finite interaction lengths and local refinement

The finite-range prototype truncates and exponentially tempers the existing off-diagonal directional weights, then rebuilds the diagonal. Symmetry, constant preservation, and closed-domain conservation are retained for that discrete construction. The NF-only wrapper can insert it into the four-continuum forward solver.

A separate **linear graph-transport prototype** studies spatial observations and local refinement. It uses positive harmonic-mean conductances and a graph Laplacian. Given fine-grid stiffness and mass matrices, piecewise-constant prolongation `P` defines:

```math
A_c=P^TA_fP,\qquad M_c=P^TM_fP.
```

Cells near fracture channels, sensors, and source/sink locations can retain their fine resolution, while others are aggregated. The projected linear system uses implicit Euler and sparse factorization. It is not an adaptive unstructured-grid implementation of the complete nonlinear four-continuum PDE. A global piecewise-constant projection can conserve mass yet fail to represent channel gradients; the experiments retain that unfavorable result.

## 6. Existing and proposed identifiability diagnostics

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

**This conditional-order projection has not been computed as a project result.** It is an explanatory proposal for a further experiment. Active bounds, nonlinear effects, and prior information require modified analysis; neither this local formula nor the existing SVD proves global identifiability.
