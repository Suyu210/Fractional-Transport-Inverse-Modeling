# Increment 02 — Short training, long occlusion

**Scientific increment v0.2 · experiments completed 19 October 2026**

The pilot showed that transporting remembered content helps, and that a fixed fractional spectrum can match a learned mixture. This increment asks a harder question: **after learning from only short missing-image intervals, how well does that memory survive a much longer loss of observation?**

The result has two parts. A fixed fractional kernel delivers long-occlusion accuracy close to both learned mixtures. Investigating the larger single-scale gap then reveals how small evidence values can distort otherwise persistent normalized content. That observation leads to a concrete mathematical reformulation.

[Previous increment](../01-motion-memory/README.md) · [Full report, Chinese](../../reports/occlusion/report.md) · [Protocol](../../docs/occlusion_protocol.md) · [All results and diagnostics](../../reports/occlusion/results_summary.json)

## Change the question while preserving the pilot

| Design choice | First pilot | This increment | Purpose |
|---|---|---|---|
| Observed prefix | 24 frames | 12 frames | Begin occlusion with less observed history |
| Training prediction | 12-frame open-loop rollout | Missing-image gaps of 1, 2, 4 frames, followed by recovery | Learn from short interruptions |
| Test prediction | 48-frame open-loop rollout | Gaps of 4, 8, 16, 32 frames and four recovery predictions | Separate retention from adaptation |
| Kernel controls | Fractional and free mixtures | Add fixed uniform and uniform-initialized free mixtures | Isolate the prescribed weight shape |
| Write gain | Mode-dependent | Unit gain; kernels normalized at age zero | Equalize the instantaneous contribution |
| Single-scale controls | Fixed eight-frame time constant | Short-validation selection; small and matched-state versions | Separate time-scale choice from state budget |
| Replication | Two seeds, 96 test episodes | Five seeds, 128 test episodes | Examine repeatability across training and scenes |
| Spatial return | Included in long rollout | All scored frames are before frame 48 | Study retention before the first full-world return |

The observed prefix is followed by hidden frames and then recovery images. **Every recovery image is predicted before that image enters the model.** The longest training gap has four hidden frames, while the first recovery prediction also receives supervision after a fifth transition without a new image. Thus 32 frames is eight times the training *gap*, not eight times every supervised prediction interval.

Time constants and checkpoints are selected using four-frame validation alone. Long-gap test results do not select a model. The implementation lives in separate occlusion modules, leaving the first pilot's model and runner intact.

## Make kernel shape the controlled variable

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

![Prediction error as occlusion length increases](../../reports/occlusion/assets/error_by_gap.png)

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

## Diagnose the single-scale gap before assigning a cause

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

A second diagnostic evaluates all eight already-trained tuning candidates on long gaps. These use one tuning seed, separately from the formal five-seed comparison. At 243 KiB, a 32-frame time constant scores 0.025620; at 972 KiB, a 128-frame time constant scores 0.025788. Both approach multi-scale accuracy. The formal two-frame selections remain unchanged.

![Time-scale and normalization-floor diagnostics](../../reports/occlusion/assets/mechanism_diagnostics.png)

The productive conclusion is specific: short validation favors rapid forgetting, while a prescribed multi-scale prior includes slow traces in advance. Stable evidence normalization is needed to determine how much of that benefit truly comes from the shape of the memory kernel.

## Explain the near-tie through the recurrence

Fix the state at occlusion onset and follow one transported path within one velocity hypothesis. Let $z_j,e_j$ be its initial feature numerator and positive evidence. With no new writes,

~~~math
R_h
=\frac{\sum_jc_j\rho_j^h z_j}{\sum_jc_j\rho_j^h e_j}
=\sum_j\pi_j(h)r_j,
\qquad
r_j=\frac{z_j}{e_j}.
~~~

The normalized feature is a convex combination of the mode contents. Its local weight sensitivity is

~~~math
\frac{\partial R_h}{\partial\log c_j}
=\pi_j(h)(r_j-R_h).
~~~

When modes retain similar contents, changing their weights has little effect on the normalized feature. Greater differences between recent and older contents give the kernel a stronger role. The decoder also sees evidence confidence, so cancellation of the normalized feature alone does not imply identical image predictions.

The [mathematical analysis](../../docs/occlusion_memory_analysis.md) derives the finite-time convergence toward slow-mode contents and the interval before the evidence floor intervenes. It then describes recovery as an explicit convex combination of old content and the new observation.

## A precise next increment

The proposed numerical state is normalized content and log evidence:

~~~math
R_j=Z_j/E_j,
\qquad L_j=\log E_j,
\qquad
R_j^{\mathrm{next}}=\mathcal T R_j,
\qquad
L_j^{\mathrm{next}}=\mathcal T L_j+\log\rho_j.
~~~

Stable log-sum-exp operations can combine evidence without first materializing tiny absolute values. This uses the same number of state channels and is algebraically equivalent to the ideal ratio on positive support. Zero support requires explicit handling. **This formulation is derived but has not yet been implemented or measured.**

The next scientific test then becomes sharper:

1. Implement the stable representation and measure its latency at the same state budget.
2. Introduce motion changes, contradictory visible histories and repeated occlusions so that mode contents differ.
3. Compare fixed fractional weights, a learned fractional order and fully free weights under the same short training budget.
4. Evaluate retention, recovery and cross-duration generalization separately.

## Resource measurements and reproduction

For fractional memory, mean training-plus-validation time was 34.5 seconds per seed, peak allocated GPU memory 186.6 MiB, and the median across five update-P95 measurements 2.87 ms. All 30 formal training/validation runs took 18.7 minutes. These timings exclude data preparation, held-out evaluation, tuning and diagnostics.

Update timing uses 20 warm-ups and 100 synchronized batch-one synthetic updates, including assimilation, transport and readout. Fixed uniform mixing has the same training-memory footprint as fractional mixing; avoiding gradients through mixture weights is a benefit shared by fixed kernels.

The [full report](../../reports/occlusion/report.md) contains all resource rows. [REPRODUCING.md](../../REPRODUCING.md) runs tuning, formal evaluation and the two diagnostics in order. [Evidence records](../../reports/evidence/README.md) preserve validation histories and selection. Open the [offline demonstration](../../reports/occlusion/demo.html) locally to compare fixed test episodes frame by frame.

