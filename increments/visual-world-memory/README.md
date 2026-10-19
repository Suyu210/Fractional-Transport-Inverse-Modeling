# Visual world memory: carry the scene beyond the last observation

**Can a small world model keep predicting when its camera can no longer see?**

This FTIM research increment combines spatial transport with a finite approximation to fractional history. A learned writer places visual evidence into moving memory maps; four temporal modes retain it across time scales; a decoder predicts the next view from that state and the known camera action. The model uses **22,619 parameters and 972 KiB of recurrent state**, with fixed state size and work per update as the observation history grows.

The experiments build one argument: align the memory with motion, test it beyond the interruptions seen in training, and use the resulting successes and near-ties to understand what temporal structure contributes.

- **Geometry makes memory useful.** Camera compensation reduces fractional-memory prediction error by 48.3% in the motion-alignment comparison.
- **A fixed spectrum carries useful information through long occlusion.** After training on gaps of at most four frames, the model predicts through a 32-frame gap with error 0.31% above a learned mixture and 0.75% below uniform mixing.
- **The next improvement follows from the mathematics.** The normalized state explains why similar historical contents produce similar predictions, while small evidence values reveal a concrete route to more stable memory.

[Reproduce](REPRODUCING.md) · [Mathematical analysis](docs/occlusion_memory_analysis.md) · [Interactive demonstration](reports/occlusion/demo.html) · [Component baseline](BASELINE.md)

![Short-gap training, long-gap prediction](reports/occlusion/assets/error_by_gap.png)

## Carry the remembered scene to the right place

A camera sees a 24 by 24 crop of a 48 by 48 moving world. Three MNIST digits can leave the view while continuing to move. Keeping the last image predicts the wrong location; storing a static map ignores object motion. The model therefore maintains nine candidate velocity maps and transports each by the candidate object velocity minus the camera action.

The learned writer uses the current image and memory summary to assign visible information to these hypotheses. It never receives the true object velocities or positions. Spatial transport supplies a geometric structure; temporal memory determines which observed contents remain available within it.

![Remembered content after observations stop](reports/assets/prediction_contact_sheet.png)

## A fixed-size state for a power-law history

For temporal mode $j$ and velocity hypothesis $v$, let $Z_{j,v,t}$ store feature numerators and $E_{j,v,t}$ store nonnegative evidence. The writer produces a feature $f_t$ and assignment $q_{v,t}$; the camera action is $a_t$. Superscripts $-$ and $+$ denote states before and after writing the current image. With write gain $g_j$, the recurrence is

~~~math
\begin{aligned}
Z^+_{j,v,t}&=Z^-_{j,v,t}+g_jq_{v,t}f_t,\\
E^+_{j,v,t}&=E^-_{j,v,t}+g_jq_{v,t},\\
Z^-_{j,v,t+1}&=\rho_j\mathcal T_{v-a_t}Z^+_{j,v,t},\\
E^-_{j,v,t+1}&=\rho_j\mathcal T_{v-a_t}E^+_{j,v,t}.
\end{aligned}
~~~

The transport operator $\mathcal T$ shifts the maps on the periodic grid, and $0\lt\rho_j\lt1$ sets each mode's decay. During occlusion, the write increments vanish. The decoder receives a normalized mixture of features together with bounded evidence confidence.

The temporal prior approximates a regularized fractional kernel:

~~~math
k_\alpha(\ell)=(1+\ell)^{\alpha-1}
\approx\sum_{j=1}^{4}c_j\rho_j^\ell,
\qquad \alpha=\tfrac12,
\qquad c_j\geq0,
\qquad \sum_jc_j=1.
~~~

Here $\ell$ is observation age and $c_j$ is a coefficient of the kernel normalized at age zero. To connect this shape to the stored state, let $w_j$ be the nonnegative readout weights, with $\sum_jw_j=1$. The actual injection kernel and its normalized coefficients are

~~~math
K(\ell)=\sum_j w_jg_j\rho_j^\ell,
\qquad
c_j=\frac{w_jg_j}{\sum_iw_ig_i},
\qquad
\frac{K(\ell)}{K(0)}=\sum_jc_j\rho_j^\ell.
~~~

The motion-alignment experiment uses $g_j=1-\rho_j$ and fits readout weights that account for this write gain. The controlled occlusion experiment uses $g_j=1$, giving $w_j=c_j$ and unit gain at age zero. This makes kernel shape the controlled variable while retaining both experiments' original numerical definitions. The persistent reference uses visible-region replacement without decay, a separate update from the decaying-mode recurrence above.

The [memory analysis](docs/memory_dynamics.md) proves boundedness under nonnegative writes and positive transport, then propagates finite-horizon kernel approximation error into representation error for a prescribed write path. Four recurrent modes replace a growing observation history with a constant-sized state.

## Establish the role of geometry and time scales

The motion-alignment comparison observes 24 frames and predicts 48 future views from memory and camera actions. Training supervises a 12-frame rollout. There are 384 training episodes, 48 validation episodes and 96 test episodes, with distinct MNIST identities and episode seeds across splits. Six methods share the same examples and two training seeds.

| Memory | Camera compensation | Weighted MSE | State |
|---|---|---:|---:|
| Fractional, four modes | Yes | **0.016150** | 972 KiB |
| Free mixture, four modes | Yes | 0.016153 | 972 KiB |
| Single exponential, eight-frame time constant | Yes | 0.017564 | 243 KiB |
| Persistent memory | Yes | 0.019595 | 243 KiB |
| Fractional, four modes | No | 0.031229 | 972 KiB |
| Single exponential | No | 0.030914 | 243 KiB |
| Zero-image reference | — | 0.033739 | — |
| Latest-view reference | — | 0.038619 | — |

**Geometry supplied the largest improvement.** Camera compensation reduced fractional-memory error by 48.3%. With alignment in place, the fractional model improved on the compact single-scale and persistent references by 8.0% and 17.6%, respectively. Those comparisons also use four times the recurrent state.

**The prescribed spectrum already matched the learned spectrum.** The equal-capacity fractional/free pair differed by about 0.02% in weighted error. That near-tie focuses the kernel comparison: what part of the behavior requires power-law weighting, and what part comes from having several time scales?

![Error across the 48-frame prediction](reports/assets/error_by_horizon.png)

The world has an exact 48-frame return period because velocities and positions are integer-valued on a periodic grid. The camera need not return to the same location. The late-horizon error decrease therefore exposes a transport consistency test as well as a memory test. The occlusion comparison below ends all scored sequences before the first complete world return.

## Test the temporal prior beyond the training gap

The alignment result establishes the spatial mechanism. The near-tie between fractional and free mixtures then motivates a sharper temporal question: **what does a prescribed power-law spectrum contribute when short interruptions in training become long occlusions at test time?**

Three controls make the question concrete. Uniform mixing separates fractional weighting from generic multi-scale memory. A state-matched single-scale model separates temporal structure from recurrent bytes. Unit writes equalize the instantaneous contribution, and scoring before the world's first complete return isolates retention from that periodic event.

| Design choice | Motion-alignment comparison | Occlusion comparison |
|---|---|---|
| Observed prefix | 24 frames | 12 frames |
| Training prediction | 12-frame open-loop rollout | Gaps of 1, 2 and 4 frames, followed by recovery |
| Test prediction | 48-frame open-loop rollout | Gaps of 4, 8, 16 and 32 frames, with four recovery predictions |
| Write gain | Mode-dependent | Unit gain; effective kernels normalized at age zero |
| Single-scale control | Fixed eight-frame time constant | Short-validation selection; compact and state-matched models |
| Replication | Two seeds, 96 test episodes | Five seeds, 128 test episodes |
| Spatial return | Included in long rollout | All scored frames before frame 48 |

The occlusion comparison uses 512 training episodes and 64 validation episodes. Every recovery image is predicted before that image enters the model. The longest training gap has four hidden frames; the first recovery prediction is also supervised after a fifth transition without a new image. The 32-frame test therefore extends the training gap eightfold.

Time constants and checkpoints are selected using four-frame validation alone. Long-gap test results do not select a model. The two experimental configurations retain their own data, losses and runners so each reported score can be reproduced under its original protocol.

### Compare temporal kernels at a fixed state budget

The four multi-scale methods share the same four poles, nine velocity hypotheses, writer, decoder, feature channels and 972 KiB state. Each observation writes the same feature/evidence increment to every mode. Their effective kernels satisfy

~~~math
k(0)=1,
\qquad
k(\ell)=\sum_{j=1}^{4}c_j\rho_j^\ell,
\qquad c_j\geq0,
\qquad \sum_jc_j=1.
~~~

The fractional weights fit $(1+\ell)^{-1/2}$ and are fixed. Uniform mixing gives each mode one quarter of the initial mass. The two free mixtures learn positive weights from the fractional and uniform initializations.

The single-scale reference uses 243 KiB. Its matched-state counterpart uses 11 feature channels instead of two, bringing state to 972 KiB and parameters to 57,836. This explicitly matches recurrent bytes, while the larger writer and decoder remain part of the reported cost.

A separate tuning seed selects each single-scale time constant from 2, 8, 32 and 128 frames. Both short-validation selections are two frames.

## Long-occlusion prediction remains useful

The formal comparison contains 30 trained models. The primary metric is foreground-weighted MSE over the last four hidden frames of the 32-frame gap, averaged over the same 128 episodes and five training seeds.

| Memory | Gap 4 | Gap 8 | Gap 16 | **Gap 32** | Seed SD at gap 32 |
|---|---:|---:|---:|---:|---:|
| Fixed fractional | 0.010495 | 0.020368 | 0.023381 | **0.025588** | 0.000225 |
| Free, fractional start | 0.010328 | 0.020258 | 0.023350 | 0.025508 | 0.000218 |
| Fixed uniform | 0.010585 | 0.020461 | 0.023452 | 0.025780 | 0.000336 |
| Free, uniform start | 0.010461 | 0.020347 | 0.023408 | 0.025719 | 0.000263 |
| Single scale, 243 KiB | 0.009407 | 0.019612 | 0.025192 | 0.034786 | 0.000330 |
| Single scale, 972 KiB | 0.010484 | 0.020406 | 0.025313 | 0.034926 | 0.000241 |

![Prediction error as occlusion length increases](reports/occlusion/assets/error_by_gap.png)

The fractional model's primary error is **33.7% below a zero-image prediction** and **44.5% below repeating the last observation**. Transported memory preserves useful scene information through the long gap.

Within the multi-scale controls, fractional weighting improves on uniform mixing by **0.75%**, with lower error in three of five paired training seeds. Its error is **0.31% above** the free mixture initialized from fractional weights. All four multi-scale means fall within a range of about 1.1%.

This is a useful positive result for a prescribed temporal prior: the fixed spectrum reaches essentially the same operating accuracy as the learned alternatives. It also narrows the role of power-law weighting in this fixed-motion scene; the larger single-scale gap requires its own explanation.

## Separate remembered objects from unseen scene content

A complete scene can contain objects the model never observed clearly. An additional metric scores only foreground from objects that contributed at least half their sprite intensity in at least two prefix frames. These masks are used for evaluation only.

| Memory | Known-object foreground MSE, late occlusion | First reappearance weighted MSE | Weighted MSE after three new images |
|---|---:|---:|---:|
| Fixed fractional | 0.071770 | 0.025633 | 0.006806 |
| Free, fractional start | 0.070353 | 0.025518 | 0.006776 |
| Fixed uniform | 0.074220 | 0.025821 | 0.006535 |
| Free, uniform start | 0.073768 | 0.025716 | 0.006425 |
| Single scale, 243 KiB | 0.215062 | 0.036525 | 0.006895 |
| Single scale, 972 KiB | 0.218308 | 0.036417 | 0.007563 |

The fractional kernel improves known-object foreground error by about **3.3%** relative to uniform mixing. After new observations arrive, the uniform-initialized free mixture has the lowest mean error. Retention and adaptation therefore provide distinct optimization targets.

Known-object foreground exists in 39.65% of the primary interval's frames. Frames without such foreground are omitted from that conditional metric and remain in the full-scene metric. The demonstration displays each episode's known-object count.

## Use the single-scale gap to improve the representation

A two-frame time constant gives

~~~math
\rho^{32}=\exp(-32/2)\approx1.13\times10^{-7}.
~~~

The original implementation divides by evidence clamped below at $10^{-6}$. Once evidence falls under that floor, the feature numerator keeps decaying while the denominator stops. In an ideal single-mode ratio, their common decay would cancel.

A frozen-checkpoint diagnostic changes only the two denominator floors to $10^{-12}$:

| Single-scale reference | Formal result | Lower-floor diagnostic | Reduction in its own error |
|---|---:|---:|---:|
| 243 KiB | 0.034786 | 0.027953 | 19.64% |
| 972 KiB | 0.034926 | 0.028348 | 18.83% |

This removes **74.3% and 70.4% of the original absolute gaps** to fractional memory. The fractional result remains 8.46% and 9.74% lower than these diagnostic scores, respectively. The full original gaps are therefore a mixture of temporal and numerical effects.

A second diagnostic evaluates all eight already-trained tuning candidates on long gaps. These use one tuning seed, separately from the formal five-seed comparison. At 243 KiB, a 32-frame time constant scores 0.025620; at 972 KiB, a 128-frame time constant scores 0.025788. Both approach multi-scale accuracy. These long-gap diagnostic scores explain time-scale sensitivity; the formal comparison retains its short-validation selections.

![Time-scale and normalization-floor diagnostics](reports/occlusion/assets/mechanism_diagnostics.png)

The productive conclusion is specific: short validation favors rapid forgetting, while a prescribed multi-scale prior includes slow traces in advance. Stable evidence normalization is needed to determine how much of that benefit truly comes from the shape of the memory kernel.

## Why different kernels can make similar predictions

Fix the state at occlusion onset and follow one transported path within one velocity hypothesis. Let $z_j,e_j$ be its initial feature numerator and positive evidence. After $h$ transitions with no new writes,

~~~math
R_h
=\frac{\sum_jw_j\rho_j^h z_j}{\sum_jw_j\rho_j^h e_j}
=\sum_j\pi_j(h)r_j,
\qquad
r_j=\frac{z_j}{e_j},
\qquad
\pi_j(h)=\frac{w_je_j\rho_j^h}{\sum_i w_ie_i\rho_i^h}.
~~~

The normalized feature is a convex combination of the mode contents. Its local weight sensitivity is

~~~math
\frac{\partial R_h}{\partial\log w_j}
=\pi_j(h)(r_j-R_h).
~~~

When modes retain similar contents, changing their weights has little effect on the normalized feature. Greater differences between recent and older contents give the kernel a stronger role. The decoder also sees evidence confidence, so cancellation of the normalized feature alone does not imply identical image predictions.

The [mathematical analysis](docs/occlusion_memory_analysis.md) derives the finite-time convergence toward slow-mode contents and the interval before the evidence floor intervenes. It then describes recovery as an explicit convex combination of old content and the new observation.

## The mathematical route to stronger memory

For the integer-shift transport used here, which permutes grid cells, the proposed numerical state is normalized content and log evidence:

~~~math
R_j=Z_j/E_j,
\qquad L_j=\log E_j,
\qquad
R_j^{\mathrm{next}}=\mathcal T R_j,
\qquad
L_j^{\mathrm{next}}=\mathcal T L_j+\log\rho_j.
~~~

Stable log-sum-exp operations can combine evidence without first materializing tiny absolute values. This uses the same number of state channels and is algebraically equivalent to the ideal ratio on positive support. Zero support requires explicit handling. **This formulation is derived but has not yet been implemented or measured.**

This representation gives the research a focused continuation:

1. Implement the stable representation and measure its latency at the same state budget.
2. Introduce motion changes, contradictory visible histories and repeated occlusions so that mode contents differ.
3. Compare fixed fractional weights, a learned fractional order and fully free weights under the same short training budget.
4. Evaluate retention, recovery and cross-duration generalization separately.

## Measured cost and reproducibility

In the motion-alignment experiment, the fractional model has 22,619 parameters and 972 KiB of FP32 feature/evidence state per sequence. Peak allocated training memory was 332.7 MiB on an RTX 4060 Laptop. A separate batch-one streaming benchmark, with images already on the device, measured 3.82 ms GPU P95 and 3.02 ms CPU single-thread P95. Timing included observation assimilation, transport and readout.

The 12 training/validation runs took 688.6 seconds in total. These resource measurements establish the scale of the prototype and make repeated controlled experiments practical on a laptop.

In the occlusion comparison, fractional memory's mean training-plus-validation time was 34.5 seconds per seed, peak allocated GPU memory 186.6 MiB, and the median across five update-P95 measurements 2.87 ms. All 30 formal training/validation runs took 18.7 minutes. These timings exclude data preparation, held-out evaluation, tuning and diagnostics.

Update timing uses 20 warm-ups and 100 synchronized batch-one synthetic updates, including assimilation, transport and readout. Fixed uniform mixing has the same training-memory footprint as fractional mixing; avoiding gradients through mixture weights is a benefit shared by fixed kernels.

### Inspect the evidence

| Material | What it contains |
|---|---|
| [Memory dynamics](docs/memory_dynamics.md) and [normalized memory analysis](docs/occlusion_memory_analysis.md) | Boundedness, kernel approximation, mixture sensitivity, slow-mode convergence, recovery and the log-evidence proposal |
| [Motion protocol](docs/protocol.md) and [occlusion protocol](docs/occlusion_protocol.md) | Exact task definitions, controls, splits, selection rules and scoring |
| [Motion report](reports/first_pilot.md) and [occlusion report](reports/occlusion/report.md) | Detailed experimental accounts in Chinese, including all resource measurements |
| [Motion results](reports/results.json) and [occlusion results](reports/occlusion/results_summary.json) | All formal method/seed records, paired comparisons, resources and diagnostics |
| [Selection histories](reports/evidence/README.md) | All 50 training/tuning histories and the configurations behind checkpoint selection |
| [Motion demonstration](reports/demo.html) and [occlusion/recovery demonstration](reports/occlusion/demo.html) | Frame-by-frame comparison of four fixed held-out episodes in each experiment |

Download the repository and open the HTML demonstrations locally; they work offline. GitHub's file viewer displays their source. Static plots and the [motion animation](reports/assets/comparison.gif) are directly viewable here.

[REPRODUCING.md](REPRODUCING.md) provides one environment and the commands for data acquisition, both experimental configurations, checkpoint replay and diagnostics. MNIST archives, checkpoints and complete prediction arrays are regenerated locally; [data provenance](data/README.md) records attribution and splits. Reports, numerical summaries and visual examples are included.

**Component version: 0.2.1, prepared for review.** This is one visual-memory research component with one [baseline](BASELINE.md) and one [change record](CHANGELOG.md). The audio increment has its own baseline. FTIM's transport solvers, inverse-modeling results and original entrypoints remain the parent research baseline.
