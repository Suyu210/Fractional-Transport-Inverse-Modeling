# From memory kernels to finite-sample risk

Standard risk decompositions and kernel perturbation bounds turn the first experiment's findings into a testable mathematical question: can a fractional spectral constraint make memory representations more efficient to learn with limited state and training recordings? The next comparison will vary the spectral family, training-sample size and degree of mismatch.

## 1. Define the prediction target

Let $Y_t$ indicate the true sound event, and let $\widetilde Y_t$ denote the dataset's per-second annotator consensus. MAESTRO annotations are constructed from overlapping ten-second segments. The true event and the consensus describe the acoustic process and its measurement process, respectively. Given the available history $\mathcal H_t$, the optimal predictor under soft-label squared loss is

```math
p^*_{\mathrm{ann}}(\mathcal H_t)
=\mathbb E[\widetilde Y_t\mid\mathcal H_t].
```

The experiment first estimates risk for this annotation target. Errors at true event onsets and offsets require additional temporally precise annotations or controlled data with known ground truth.

## 2. Where a fractional constraint can help

Fix $M$ poles and collect their resulting states into a feature vector $\phi_t$. A linear readout takes the form

```math
f_w(\mathcal H_t)=w^{\mathsf T}\phi_t.
```

If the fractional weight curve lies within the space of free weights, then

```math
\mathcal F_{\mathrm{frac}}\subseteq\mathcal F_{\mathrm{free}},
\qquad
\inf_{f\in\mathcal F_{\mathrm{free}}}R(f)
\leq
\inf_{f\in\mathcal F_{\mathrm{frac}}}R(f).
```

This orders the optimal population risks. Finite-sample learners can have a different risk ordering because they differ in the degrees of freedom they estimate, their exposure to ill-conditioned directions and their regularization. Fair controls should include free-weight ridge regression tuned on validation data and a generic smooth spectral prior with the same parameter count.

For a linear target model, assume that test features are independent of the training estimation process and that the noise has zero conditional mean. With $\Sigma=\mathbb E[\phi\phi^{\mathsf T}]$, the unclipped linear output satisfies the bias–variance identity

```math
\mathbb E\lVert\widehat w-w_*\rVert_\Sigma^2
=
\lVert\mathbb E\widehat w-w_*\rVert_\Sigma^2
+
\mathrm{tr}\!\left(\Sigma\,\mathrm{Cov}(\widehat w)\right).
```

The matrix seminorm is defined by $\lVert v\rVert_\Sigma^2=v^{\mathsf T}\Sigma v$. A structural constraint can reduce variance by restricting the space to be estimated, while introducing a quantifiable mismatch bias. The research goal is to identify sample sizes at which variance reduction dominates in broad-spectrum systems and to characterize the bias–variance crossover. Acoustic features are temporally dependent, so the estimation-variance analysis will use original recordings as sampling units and preserve within-recording dependence.

Clipping the output to the unit interval cannot increase pointwise squared error for soft labels in that interval. The identity first analyzes the unclipped linear estimator; this pointwise property then connects it to the probability scores used in practice.

## 3. Propagating kernel approximation error to prediction risk

On a prescribed finite lag interval, let

```math
r_t=\sum_{\ell=0}^{H-1}k_\ell x_{t-\ell},
\qquad
\widetilde r_t=\sum_{\ell=0}^{H-1}\widetilde k_\ell x_{t-\ell},
\qquad
\lVert x_t\rVert\leq B.
```

If the same output function is $L$-Lipschitz in the memory representation and returns probability scores in the unit interval, then

```math
|p_t-\widetilde p_t|
\leq LB\sum_{\ell=0}^{H-1}|k_\ell-\widetilde k_\ell|.
```

For any label $y$ in the unit interval, the squared-loss difference satisfies

```math
\left|(p_t-y)^2-(\widetilde p_t-y)^2\right|
\leq2LB\sum_{\ell=0}^{H-1}|k_\ell-\widetilde k_\ell|.
```

The proof follows from the triangle inequality and the difference-of-squares factorization. The bound relates finite-horizon kernel approximation error to the change in risk for a fixed readout, giving an analytical objective for choosing the state count and exponential poles. The next step is to combine this perturbation term with readout estimation error, spectral mismatch and quantization error. Extending the result to an infinite history also requires separate control of the truncated tail. A finite exponential sum has an asymptotic tail determined by its slowest pole, so a power-law approximation must specify its effective time range.

## 4. The central comparison for the next experiment

For tasks with a broad range of time scales, limited training recordings and identifiable observations, does a fractional spectral constraint reduce estimation variance more than it adds mismatch bias, relative to ordinary ridge regularization? Does this relationship reverse when only a few discrete time scales are present, when dynamics oscillate or when the task switches rapidly?

The first audio experiment has established the predictive value of longer history. The next experiment will make these questions concrete by jointly varying four quantities: the number of training recordings, persistent-state bytes, the distance between the true memory spectrum and the target spectrum, and the time scale of event changes. Free-spectrum ridge regularization and a generic smooth spectrum provide the controls. Sound sequences with known event boundaries will separate the statistical benefit of the structural prior from its response cost.
