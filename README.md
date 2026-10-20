# Fractional Transport and Inverse Modeling

**From nonlocal physical transport to compact memory for perception.**

How can a model represent effects spread across many spatial or temporal scales while keeping computation manageable? FTIM approaches this question through a reservoir inverse problem and two subsequent studies of memory in small learning models.

My work on FTIM began in a faculty-led project on nonlocal gas transport, as a coauthor of the resulting manuscript. The four-continuum physical model and original spatial solver came from the supervising project; the [collaborative attribution](docs/provenance.md) accompanies the reservoir baseline. This work shaped my interest in how conservation and nonlocality survive discretization, and what observations can identify about a model.

I subsequently initiated the audio and visual studies as independent extensions. Limited access to reservoir field data and the difficulty of independent validation motivated the move to public recordings and image sequences. The question became: **which information should a small model retain, and how can mathematical structure make that memory useful under a fixed state budget?**

These extensions contribute a controlled study of acoustic history, a visual memory that combines temporal decay with spatial transport, and a mathematical analysis of what its normalized state retains. The progression is from identifying useful information, to designing its representation, to explaining the resulting predictions. It carries a modeling approach from physical transport into learning: choose the relationships worth preserving, make them computable, and test their effect.

## 1. Reservoir baseline: infer nonlocal transport from production

Gas production connects storage in nanoporous material to rapid flow through fractures and into a well. The model represents this system with four coupled continua: kerogen, inorganic matrix, natural fractures and hydraulic fractures. The inverse problem is to infer how spatially nonlocal transport changes the observed production curve.

For the vector of molar densities $\mathbf m$, the governing structure is

```math
\frac{\partial\mathbf M(\mathbf m)}{\partial t}
=\mathcal T_{\mathbf s}(\mathbf m)+E\mathbf T(\mathbf m)-\mathbf q_w(\mathbf m),
\qquad \mathbf1^TE=0,
\qquad q(t)=\mathcal H(\mathbf m(t)).
```

Here $\mathbf M$ describes stored gas, $\mathcal T_{\mathbf s}$ transports it within each continuum, and $E\mathbf T$ exchanges it between continua. Paired exchange preserves total mass; the well supplies the measured output. Riesz operators introduce spatial orders between one and two, with order two recovering local second-order transport. Time derivatives retain their integer-order form.

**The numerical method preserves this physical structure.** Reflected Grünwald operators and a discrete flux-divergence assembly enforce conservative spatial transport. Implicit BDF integration handles the stiff dynamics, and bounded trust-region reflective least squares fits the production response. The comparison first calibrates the integer-order model, then estimates fractional orders and a well-index factor while sharing the calibrated permeability and porosity.

The accompanying manuscript, *Nonlocal Transport in Shale Gas Reservoirs: A Riesz Fractional Quadruple-Continuum Approach*, reports the following Barnett history match using 17 digitized observations over 800 days.

| Model | SSE | RMSE, $10^5~\mathrm{m}^3/\mathrm{day}$ | $R^2$ |
|---|---:|---:|---:|
| Integer-order | 0.60601 | 0.18881 | 0.89839 |
| Diffusion-fractional | **0.30106** | **0.13308** | **0.94952** |
| Diffusion-and-pressure-fractional | **0.30106** | **0.13308** | **0.94952** |

![Barnett production history match](reports/figures/paper_history_match.png)

*Table values follow manuscript Table 3. Curves are redrawn from the saved Figure 2 reproduction using rounded manuscript parameters.*

The diffusion-fractional formulation reduces SSE by **50.32%** and RMSE by **29.52%** in this calibrated comparison. Both fractional configurations reach essentially the same fit, favoring the more focused placement of nonlocal terms in the diffusion-fractional model. The [formulation](docs/02_formulation.md), [numerical methods](docs/03_methods.md) and [manuscript results](reports/README.md) provide the full model and evidence.

## 2. Audio increment: establish the value of longer history

The reservoir work suggested a broader modeling question: **which effects outside the immediate observation should a reduced model retain?** Moving to public environmental recordings makes that question experimentally accessible. A brief sound can be ambiguous; its history can reveal a persistent background or a changing event.

I designed the first audio experiment to isolate the predictive value of history while holding the readout structure fixed. A linear ridge readout receives the current one-second log-mel feature $x_t\in\mathbb R^{48}$ and a mean of strictly earlier features:

```math
\phi_t^{(H)}=
\begin{bmatrix}
x_t\\[2pt]
\displaystyle\frac{1}{H}\sum_{\ell=1}^{H}x_{t-\ell}
\end{bmatrix}.
```

The current-only control sets the history block to zero. Training-recording statistics standardize the inputs; validation recordings choose regularization and history length. Evaluation uses all 49 recordings in the public **MAESTRO Real** development set, the official five recording-level folds, and a common 30-second warm-up.

| Acoustic information | Recording-averaged squared error ↓ |
|---|---:|
| Current second | 0.038756 |
| Current + past 5 seconds | 0.035802 |
| Current + past 30 seconds | **0.034788** |

![Longer acoustic history and paired recording differences](increments/audio-event-detection/reports/context_pilot/context_pilot.png)

Thirty seconds of history reduces error by **10.24%** relative to the current second alone and **2.83%** relative to five seconds, improving 34 of 49 recordings. The score averages squared error to soft annotation targets within each recording, then weights recordings equally.

Decomposing prediction error into squared mean error and centered temporal variance shows improvement in both components. This turns an empirical gain into a design principle: pair a slow background estimate with a faster event response. **The contribution is a measured information target and a concrete direction for compact memory.** The audio comparison of fractional, free, uniform and single-scale recurrent kernels is the next experiment; the [audio report](increments/audio-event-detection/reports/first_pilot.md) and [mathematical analysis](increments/audio-event-detection/docs/mathematical_scope.md) develop that step.

## 3. Visual increment: retain and transport useful history

Longer history helps only if the retained information stays useful. In vision, that means remembering both content and where it moves. A controlled world built from public MNIST images makes these mechanisms observable: three moving digits can leave a camera's view, and the model must continue predicting through missing observations using its memory and the known camera actions.

### A finite state across time scales

For the visual study, I developed a finite-state memory that couples multiple retention scales with motion transport. Its feature and evidence states undergo the same retention and transport, linking what is remembered to where it moves and how much evidence supports it. A regularized fractional kernel specifies retention across observation ages; the controlled occlusion model approximates it with four exponential modes:

```math
k_\alpha(\ell)=(1+\ell)^{\alpha-1}
\approx\sum_{j=1}^{4}c_j\rho_j^\ell,
\qquad \alpha=\tfrac12,
\qquad c_j\geq0,\quad \sum_jc_j=1,\quad 0\lt\rho_j\lt1.
```

Each mode stores feature numerators $Z$ and nonnegative evidence $E$ for candidate object velocities $v$. A learned writer supplies features $f_t$ and assignments $q_{v,t}$. Writing the current image and transporting the state gives

```math
\begin{aligned}
Z^+_{j,v,t}&=Z^-_{j,v,t}+g_jq_{v,t}f_t,
&E^+_{j,v,t}&=E^-_{j,v,t}+g_jq_{v,t},\\
Z^-_{j,v,t+1}&=\rho_j\mathcal T_{v-a_t}Z^+_{j,v,t},
&E^-_{j,v,t+1}&=\rho_j\mathcal T_{v-a_t}E^+_{j,v,t}.
\end{aligned}
```

The camera action is $a_t$; transport shifts each memory map by candidate object motion relative to the camera. Superscripts distinguish states before and after writing. During occlusion, writing stops while transport and retention continue. A decoder reads normalized features and evidence confidence to predict the next view.

The write gain $g_j$ connects the stored state to the effective kernel: the motion pilot uses $1-\rho_j$ with compensating readout weights; the controlled occlusion experiment uses unit writes. The [memory analysis](increments/visual-world-memory/docs/memory_dynamics.md) establishes boundedness and propagates kernel approximation error into representation error along a prescribed write path. The state size and work per update stay fixed as the observed history grows.

### First align the memory, then test its retention

In the earlier motion-alignment pilot, camera compensation reduced fractional-memory prediction error by **48.3%**. This established the geometric requirement: useful history must be carried to the correct location.

To test whether this structure supports longer prediction horizons, the next experiment trained on occlusions of 1, 2 and 4 frames and tested gaps up to 32 frames. All multi-scale controls share the same four decay rates, writer and decoder architectures, and **972 KiB** recurrent state; the comparison varies whether mixture weights are fractional, uniform or freely learned. Selection uses short-gap validation. The primary result averages foreground-weighted MSE over the last four hidden frames of a 32-frame gap, across 128 test episodes and five training seeds.

| Temporal memory | State | Error at gap 32 ↓ |
|---|---:|---:|
| Fixed fractional | 972 KiB | **0.025588** |
| Free mixture, fractional initialization | 972 KiB | 0.025508 |
| Fixed uniform | 972 KiB | 0.025780 |
| Free mixture, uniform initialization | 972 KiB | 0.025719 |
| Single scale | 243 KiB | 0.034786 |
| Single scale, matched state | 972 KiB | 0.034926 |

![Prediction error across increasing occlusion lengths](increments/visual-world-memory/reports/occlusion/assets/error_by_gap.png)

**The prescribed spectrum reaches essentially the same accuracy as the learned alternatives.** Its primary error is 0.31% above the free mixture initialized from fractional weights and 0.75% below uniform mixing. The writer and decoder are learned; the fractional mixture weights remain fixed. The benefit is a compact, prescribed temporal structure that carries useful information through gaps eight times longer than those used in training.

The fractional model has **22,619 parameters**. On an RTX 4060 Laptop GPU, its measured single-stream update P95 was **2.87 ms**, reported as the median across five runs. The timed update includes assimilation, transport and readout with inputs already on the device. The [occlusion report](increments/visual-world-memory/reports/occlusion/report.md) retains the full comparisons, diagnostics and resource measurements.

## What the experiments reveal about memory

To explain the close kernel comparisons, I analyzed how the normalized readout depends on the contents and weights of its modes. Fix one velocity hypothesis and its modal states at occlusion onset. Along their common transport path, with positive modal evidence, the ideal normalized feature after $h$ transitions without new observations is a convex combination of the mode contents:

```math
\begin{aligned}
R_h&=\sum_j\pi_j(h)r_j,
\qquad r_j=\frac{z_j}{e_j},
\qquad \pi_j(h)=\frac{w_je_j\rho_j^h}{\sum_iw_ie_i\rho_i^h},\\
\frac{\partial R_h}{\partial\log w_j}&=\pi_j(h)(r_j-R_h).
\end{aligned}
```

Here $z_j,e_j$ are the feature numerator and evidence at occlusion onset, and $w_j$ is a positive readout weight. The sensitivity identity makes the mechanism explicit: **a temporal weight matters through its mode's current share and the difference between that mode's content and the mixture.** When modes hold similar content, changing their weights has little effect on that feature. This identifies changing motion and conflicting observations as informative next tests of temporal selection. Evidence confidence also enters the decoder.

Numerical normalization matters as well. A diagnostic on frozen checkpoints lowered the denominator floor and removed roughly **70–74% of the original single-scale error gaps** to fractional memory. This leads to a concrete improvement: store normalized content and log evidence so that very small evidence values remain usable. That representation has been derived and is the next implementation step.

The research now centers on **when a constrained temporal spectrum improves prediction under a fixed memory and training budget**. The audio study supplies a measured history benefit; the visual study supplies an implemented recurrence and a mechanism for interpreting its behavior. Stable normalization, changing histories and controlled comparisons of fixed and learned spectra provide the next tests. The [normalized-memory analysis](increments/visual-world-memory/docs/occlusion_memory_analysis.md) gives the derivations and proposed formulation.

## Reproduce and explore

| Study | Mathematics and evidence | Reproduction |
|---|---|---|
| Reservoir baseline | [Physical closures](docs/model_components.md), [evaluation](docs/04_evaluation.md), [paper results](reports/README.md) | [Paper run guide](experiments/README.md) |
| Audio · v0.1.1 | [Full study](increments/audio-event-detection/README.md), [protocol](increments/audio-event-detection/docs/research_protocol.md), [results](increments/audio-event-detection/reports/context_pilot/metrics.json) | [Audio setup and commands](increments/audio-event-detection/README.md#reproduce-this-baseline) |
| Visual · v0.2.3 | [Full study](increments/visual-world-memory/README.md), [occlusion protocol](increments/visual-world-memory/docs/occlusion_protocol.md), [results](increments/visual-world-memory/reports/occlusion/results_summary.json) | [Visual run guide](increments/visual-world-memory/REPRODUCING.md) |

The [motion demonstration](increments/visual-world-memory/reports/demo.html) and [occlusion/recovery demonstration](increments/visual-world-memory/reports/occlusion/demo.html) run offline after downloading the repository. The [motion animation](increments/visual-world-memory/reports/assets/comparison.gif) is directly viewable on GitHub. Audio and MNIST source data are acquired from their original providers; attribution and acquisition details are in the [audio](increments/audio-event-detection/data/README.md) and [visual](increments/visual-world-memory/data/README.md) data guides.

The reservoir code and both increments retain separate entrypoints and experimental records. Audio and visual versions are independently recorded in their [component baselines](increments/README.md#independent-versions). The wider transport investigations remain available in the [supporting-study index](reports/coverage.md).
