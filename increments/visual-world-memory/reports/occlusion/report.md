# Long-occlusion visual prediction after short-horizon training

2026-10-19 · Long-occlusion experiment

**Fixed fractional memory transfers from short-occlusion training to long-occlusion prediction, using preset weights to reach accuracy close to a learned free kernel.** Training limits missing-image intervals to 1, 2, and 4 frames; testing extends them to 8, 16, and 32 frames. Fractional, free, and fixed uniform-mixture kernels achieve similar long-horizon errors. Further analysis of the single-scale references identifies concrete improvements in numerical memory representation and the selection of historical information.

[Interactive demonstration](demo.html) · [Complete results](results_summary.json) · [Experimental protocol](../../docs/occlusion_protocol.md) · [Mathematical analysis](../../docs/occlusion_memory_analysis.md)

## From a short observation prefix to a long invisible interval

The camera first observes 12 local images, then receives no further images during the occlusion; camera actions remain available. The model must continue predicting the objects within its view. At recovery, it predicts the returning image before receiving that image and continuing prediction.

The scene contains three moving MNIST digits in a 48 × 48 world, viewed through a 24 × 24 window. Training, validation, and testing use 512, 64, and 128 sequences, respectively, with image identities and sequence seeds separated across splits. Each method is trained five times for 320 steps at a batch size of 4. Time constants and checkpoints are selected using only validation with 4-frame occlusions. The same selected checkpoint is then evaluated on longer occlusions.

The primary metric is fixed in advance as **foreground-weighted MSE for a 32-frame occlusion, averaged over its last 4 frames**. It directly measures how much predictive information remains after a long interval without new images. Every scored test image occurs at or before frame 47, before the world's periodic return at frame 48. The longest training occlusion is 4 frames; prediction of the first recovery image before its injection also receives supervision at transition 5. A 32-frame occlusion is eight times the maximum training occlusion length.

## Long-occlusion results

Every value below is averaged over the same 128 test sequences and five training seeds. Each column scores the last 4 frames of its corresponding occlusion. Lower is better.

| Memory structure | 4 frames | 8 frames | 16 frames | 32 frames: primary metric | Across-seed SD at 32 frames |
|---|---:|---:|---:|---:|---:|
| Fixed fractional kernel | 0.010495 | 0.020368 | 0.023381 | 0.025588 | 0.000225 |
| Free kernel, fractional initialization | 0.010328 | 0.020258 | 0.023350 | 0.025508 | 0.000218 |
| Fixed uniform-mixture kernel | 0.010585 | 0.020461 | 0.023452 | 0.025780 | 0.000336 |
| Free kernel, uniform initialization | 0.010461 | 0.020347 | 0.023408 | 0.025719 | 0.000263 |
| Single scale, 243 KiB | 0.009407 | 0.019612 | 0.025192 | 0.034786 | 0.000330 |
| Single scale, 972 KiB | 0.010484 | 0.020406 | 0.025313 | 0.034926 | 0.000241 |

![Prediction error by occlusion length](assets/error_by_gap.png)

The fractional kernel improves the primary metric by **0.75%** relative to the uniform kernel, performing better in three of five paired training seeds. Its error is **0.31%** higher than that of the free kernel initialized with fractional weights. The four multiscale models span approximately 1.1% in mean error. These results support the fixed fractional kernel as a useful, compact temporal prior; the additional accuracy attributable specifically to power-law weighting is small in this experiment.

For full-scene references, the zero-image predictor scores 0.038576 and repetition of the last observed image scores 0.046080 on the primary metric. Fractional memory reduces these errors by approximately **33.7%** and **44.5%**, respectively. Retaining and transporting historical visual content therefore supports long-occlusion prediction.

Shaded bands in the figure show the minimum and maximum of the five training-seed means. Paired statistics also retain each seed's difference and test-sequence resampling intervals conditional on these five trained models.

## Remembering observed objects and seeing them again

Full images also contain objects that were poorly observed during the initial prefix. To examine memory more directly, a separate metric considers objects for which at least half of the sprite intensity was visible on at least two occasions within the initial 12 frames. Scoring includes only the foreground pixels these objects actually contribute to the final composited image. The scoring mask is never supplied to the model.

| Memory structure | Previously observed foreground MSE at the end of the long occlusion | First recovery-frame error | Prediction error after receiving 3 images |
|---|---:|---:|---:|
| Fixed fractional kernel | 0.071770 | 0.025633 | 0.006806 |
| Free kernel, fractional initialization | 0.070353 | 0.025518 | 0.006776 |
| Fixed uniform-mixture kernel | 0.074220 | 0.025821 | 0.006535 |
| Free kernel, uniform initialization | 0.073768 | 0.025716 | 0.006425 |
| Single scale, 243 KiB | 0.215062 | 0.036525 | 0.006895 |
| Single scale, 972 KiB | 0.218308 | 0.036417 | 0.007563 |

The first column is ordinary MSE on previously observed foreground. The other two columns are foreground-weighted errors over the full image. The first recovery image is predicted before that image enters the model.

![Prediction recovery after observations resume](assets/recovery.png)

Fractional memory's error on previously observed foreground is approximately **3.3%** below the uniform kernel's. After observations resume, the free kernel with uniform initialization achieves a lower mean error. Long-term retention and the integration of new observations are two processes that can be optimized separately.

On average, the initial prefix sufficiently reveals 1.16 objects per test sequence. Across the 32-frame blind interval, 39.14% of frames contain scorable, previously observed foreground; in the final 4 frames, this proportion is 39.65%. Frames without such foreground remain in the full-image metrics and receive a missing value for the conditional foreground metric. The demonstration uses the first four test sequences and displays the number of previously observed objects in each sequence.

## Diagnosing the single-scale gap

Short-horizon validation selects a time constant of $\tau=2$ for both single-scale models. After 32 transitions without observations, their decay factor is

```math
\exp(-32/2)\approx1.13\times10^{-7}.
```

The original implementation floors the evidence denominator at $10^{-6}$. Below this level, the numerator continues to decay while the denominator remains fixed at the floor, weakening the normalized content. In the ideal single-mode ratio, the common decay factor would cancel.

Keeping all ten trained single-scale checkpoints frozen, changing only the two normalization floors to $10^{-12}$, and repeating the same inference yields:

| Single-scale model | Primary metric with original floor | Primary metric with smaller floor | Reduction in the model's own error | Previously observed foreground MSE with smaller floor |
|---|---:|---:|---:|---:|
| 243 KiB | 0.034786 | 0.027953 | 19.64% | 0.090353 |
| 972 KiB | 0.034926 | 0.028348 | 18.83% | 0.098069 |

Fractional memory reduces error by 26.44% and 26.74% relative to the two original baselines. Against the smaller-floor diagnostic, the respective reductions are 8.46% and 9.74%. This numerical change removes **74.3% and 70.4%** of the original absolute error gaps. Slow time scales retain stronger evidence and make the current implementation more robust. A complete algorithmic comparison must also account for the numerical representation of single-scale memory.

A second diagnostic evaluates long occlusions using all eight checkpoints already produced during time-constant tuning. These checkpoints share seed 101. The table retains every candidate; the formal five-seed comparison continues to use the time constants selected by short-horizon validation.

| Single-scale capacity | Time constant | Short-horizon validation error | 32-frame primary metric | Selected for the formal comparison |
|---|---:|---:|---:|---|
| 243 KiB | 2 | 0.007324 | 0.034671 | Yes |
| 243 KiB | 8 | 0.008013 | 0.026147 |  |
| 243 KiB | 32 | 0.008478 | 0.025620 |  |
| 243 KiB | 128 | 0.008780 | 0.026220 |  |
| 972 KiB | 2 | 0.008168 | 0.035495 | Yes |
| 972 KiB | 8 | 0.008392 | 0.025931 |  |
| 972 KiB | 32 | 0.009115 | 0.026292 |  |
| 972 KiB | 128 | 0.009139 | 0.025788 |  |

Longer single-scale time constants also approach the multiscale methods' long-horizon error in this single-seed diagnostic. Short-horizon validation favors fast forgetting, while long occlusion benefits from slow decay. This gives the preset multiscale prior a concrete role: it supplies a structure that covers both short and long time scales. The current results do not isolate a benefit unique to the power-law shape.

For this tuning seed, consider previously observed foreground locations that have historical write support. At the end of the 32-frame blind interval, both models with time constant 2 have aggregated evidence below the original floor at 100% of these locations. This does not occur for any of the other time constants. The observation agrees with the frozen-checkpoint floor diagnostic.

![Mechanism diagnostics for time constants and numerical floors](assets/mechanism_diagnostics.png)

## How the temporal kernel affects prediction

All four-mode methods share the same decay coefficients, unit write gains, and network architecture. The kernel gain on newly written information is one. The fractional kernel approximates

```math
k_\alpha(\ell)=(1+\ell)^{\alpha-1}
\approx\sum_{j=1}^{4}c_j\rho_j^\ell,
\qquad \alpha=\tfrac12,
\qquad \sum_j c_j=1.
```

The fixed fractional weights are approximately 0.367, 0.374, 0.133, and 0.126; the uniform kernel assigns equal weight to all four modes. Under short-horizon supervision, both free kernels shift weight toward fast modes. For fractional initialization, the combined weight of the two slow modes falls from approximately 25.9% to an average of 14.8%; for uniform initialization, it falls from 50.0% to 30.7%.

![Fixed and learned temporal kernels](assets/memory_kernels.png)

The kernel shapes change, yet the resulting image errors remain close. This is consistent with the model's normalization structure. Along the same motion hypothesis and transport trajectory, the feature readout after observations stop is

```math
R_h=
\frac{\sum_j c_j\rho_j^h z_j}
     {\sum_j c_j\rho_j^h e_j}
=\sum_j\pi_j(h)r_j,
\qquad r_j=\frac{z_j}{e_j}.
```

This analysis fixes the mode states at occlusion onset and considers positive evidence before a numerical floor becomes active. If the modes contain the same content, a weight change cancels between numerator and denominator. If they retain different histories, weighting changes the content. The local sensitivity is

```math
\frac{\partial R_h}{\partial\log c_j}
=\pi_j(h)\bigl(r_j-R_h\bigr).
```

Understanding the role of power-law structure therefore requires examining historical differences between modes, remaining evidence strength, and the combination of old and new information at recovery. Fixed appearance and object velocity in the current scene provide a clear test of spatial transport and retention through occlusion. Motion changes, conflicting histories, and repeated reappearance would further test how each time scale selects information.

The [mathematical analysis](../../docs/occlusion_memory_analysis.md) derives the common-transport recurrence, positive mixtures, a finite-time error bound for the slow mode, and the update at recovery. These results concern recurrences from a fixed state; they do not treat separately trained networks as identical models.

## Laptop compute cost

All formal training runs use an RTX 4060 Laptop GPU. Persistent state includes both features and evidence in FP32. Update latency includes one image write, state transport, and readout.

| Method | Persistent state | Trainable parameters | Peak training GPU memory | Single-stream update P95 | Training and validation per run |
|---|---:|---:|---:|---:|---:|
| Fixed fractional kernel | 972 KiB | 22,619 | 186.6 MiB | 2.87 ms | 34.5 seconds |
| Free kernel, fractional initialization | 972 KiB | 22,623 | 246.8 MiB | 3.32 ms | 40.8 seconds |
| Fixed uniform-mixture kernel | 972 KiB | 22,619 | 186.6 MiB | 3.34 ms | 39.6 seconds |
| Free kernel, uniform initialization | 972 KiB | 22,623 | 246.8 MiB | 2.87 ms | 37.1 seconds |
| Single scale, smaller capacity | 243 KiB | 22,619 | 129.3 MiB | 3.02 ms | 36.5 seconds |
| Single scale, matched capacity | 972 KiB | 57,836 | 372.1 MiB | 3.18 ms | 35.8 seconds |

The latency column reports the median of the P95 measurements across training seeds. Each measurement uses 20 warm-up updates and 100 synchronized timed updates on a single synthetic input stream, excluding image capture and video decoding. Training times are means over five runs. The 30 formal training and short-horizon validation runs take **18.7 minutes** in total, with testing, tuning, and diagnostics taking additional time.

The state-matched single-scale model allocates its capacity to more feature channels, which also increases its static network parameter count. Fractional and uniform kernels use the same training memory. The backward-pass saving of fixed kernels relative to free kernels is shared by fixed weights generally. Four learned weights have little effect on static model size.

![Prediction error against actual state capacity](assets/error_vs_state.png)

## Next mathematical and algorithmic steps

The first step is to implement the **equivalent recurrence in normalized features and log evidence**. Each mode stores content and log evidence; log-domain addition and normalization handle long-term decay while retaining low-evidence content within the same number of state channels. The formulas are derived in the mathematical analysis. This version has not yet been implemented or trained, and its runtime cost remains to be measured.

Next, introduce controlled motion changes, visual distractors, and repeated occlusions so that histories of different ages form different summaries. Retain the fixed state budget, short-horizon model selection, and common controls while evaluating long-term prediction and recovery updates separately. This connects power-law weighting directly to the selection of historical information.

Finally, compare the fixed fractional kernel, a fractional family that learns only its order, and a free kernel. Measure adaptation speed under a finite training budget, together with error and stability across occlusion lengths. These comparisons turn the value of low-dimensional mathematical structure into measurable questions.

## Reproduction and supporting material

- [Experiment configuration](../../configs/occlusion.json) and [full protocol](../../docs/occlusion_protocol.md): data, causal timing, loss, model selection, and metric definitions.
- [Numerical summary](results_summary.json): five-seed results, measured resources, kernel weights, paired statistics, and both diagnostics.
- [Independent recomputation](../../scripts/check_occlusion_run.py): checks data and source digests, then recomputes the fixed examples on the CPU with independently scheduled observation and prediction steps and NumPy scoring.
- [Time-constant diagnostic](../../scripts/analyze_occlusion_timescales.py) and [numerical-floor diagnostic](../../scripts/analyze_occlusion_floor.py): explain the differences using existing checkpoints.
- [Interactive demonstration](demo.html): training seed 17 and test sequences 0 through 3, with occlusion-length selection and frame-by-frame inspection. Images come from saved prediction arrays.
- [Motion-memory pilot](../first_pilot.md): preserves the earlier experiment. The two experiments use different data protocols, write gains, and model-selection procedures, so their results are reported separately.
