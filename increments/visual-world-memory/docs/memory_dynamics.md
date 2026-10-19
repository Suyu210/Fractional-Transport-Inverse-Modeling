# Transport, memory and bounded visual features

The pilot separates two operations: transporting past information to its current spatial location, and assigning a temporal weight to that information. This note describes the finite memory actually implemented and two elementary properties useful for its analysis.

## A transported history

Fix a velocity hypothesis $v$. Let $P_{t,s}$ be the composition of periodic translations from time $s$ to time $t$, including the known camera displacements. Each translation permutes the spatial grid, preserving nonnegativity and the maximum norm. Write $q_s$ for the nonnegative observation assignment and $f_s$ for a bounded feature. Both are spatial arrays, zero outside the observed patch.

For a nonnegative history kernel, the feature numerator and evidence are

```math
N_t=\sum_{s\leq t}k(t-s)P_{t,s}(q_s f_s),
\qquad
D_t=\sum_{s\leq t}k(t-s)P_{t,s}q_s.
```

Multiplication inside each summand is pointwise. The normalized representation is $R_t=N_t/\max(\varepsilon,D_t)$, with the maximum and division also pointwise. In the network, different velocity hypotheses remain distinct until the learned decoder combines them.

The temporal approximation has a finite positive spectrum:

```math
k(\ell)=\sum_{j=1}^{M}c_j\rho_j^\ell,
\qquad c_j\geq0,
\qquad 0\lt\rho_j\leq1.
```

One numerator and one evidence map per mode suffice to evaluate this sum recursively. In the implementation's exponential moving-average convention, $c_j=w_j(1-\rho_j)$ for the decaying modes. The persistent reference instead uses visible-region replacement without decay. It is a separate reference update, rather than the zero-gain limit of an exponential moving average.

## Boundedness of normalized memory

Suppose every input feature satisfies $\lVert f_s\rVert_\infty\leq F$. Nonnegative coefficients, nonnegative assignments and positivity-preserving transport imply

```math
\lvert N_t(x)\rvert\leq F D_t(x)
\quad\Longrightarrow\quad
\lvert R_t(x)\rvert\leq F.
```

To see this, apply the triangle inequality to the history sum. Each transported term has absolute value bounded by the transported assignment times $F$. Summing yields the first inequality. Dividing by a denominator at least as large as $D_t(x)$ gives the second.

Thus normalized memory stays bounded even as observation evidence accumulates. This applies to the pilot's image channel, whose values lie between zero and one, and its learned feature channel, whose hyperbolic-tangent activation lies between minus one and one. It also applies during intervals without observations. The property concerns the stored representation; prediction accuracy remains an empirical question.

## Conditional propagation of kernel error

Consider a prescribed observation/write path and prescribed transports. Compare kernels $k$ and $\widetilde k$ on a finite horizon $H$, with $0\leq q_s\leq1$. Define

```math
\delta_H=\sum_{\ell=0}^{H}\lvert k(\ell)-\widetilde k(\ell)\rvert.
```

At a location where both evidence denominators are at least $d_0\gt0$ and the numerical floor is inactive, the normalized representations satisfy

```math
\lvert R_t-\widetilde R_t\rvert
\leq\frac{2F\delta_H}{d_0}.
```

Indeed, positivity-preserving transport gives $\lvert N_t-\widetilde N_t\rvert\leq F\delta_H$ and $\lvert D_t-\widetilde D_t\rvert\leq\delta_H$. Use

```math
\frac{N_t}{D_t}-\frac{\widetilde N_t}{\widetilde D_t}
=\frac{N_t-\widetilde N_t}{D_t}
+\frac{\widetilde N_t(\widetilde D_t-D_t)}{D_t\widetilde D_t},
```

then apply $\lvert\widetilde N_t\rvert\leq F\widetilde D_t$ and $D_t\geq d_0$.

This bound explains why a kernel-fit error should be reported together with observation support. It is conditional on the same writes: in the trained model the writer itself depends on previous memory. Extending the bound to that feedback requires a Lipschitz bound for the writer and decoder. The current pilot tests the coupled network directly while retaining this simpler result as the mathematical starting point.

## What the first experiment isolates

The four-mode fractional and free-spectrum models use identical transport hypotheses, writers, decoders and state dimensions. They start with the same positive spectrum. Training the free weights tests the value of relaxing the fractional constraint. Camera-compensation ablations test the spatial transport separately. The finite-state fractional-memory developments in [FRAC](https://arxiv.org/abs/2609.36314) and [FRACTAL](https://proceedings.mlr.press/v306/li26cx.html), together with the spatial-memory structure in [FloWM](https://arxiv.org/abs/2601.01075), provide the immediate context. This pilot examines the interaction of their temporal and spatial ingredients under an explicit state budget.
