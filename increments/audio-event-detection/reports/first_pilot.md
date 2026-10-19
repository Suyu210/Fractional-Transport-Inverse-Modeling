# Measured benefits of longer history and a route to fractional memory

First MAESTRO Real experiment · 2026-10-12

## Research progress: longer history provides a measurable benefit

The first five-fold experiment supports further study of fractional long memory for small models. With the same causal acoustic features and linear predictor, adding the past 30 seconds reduces recording-averaged soft-label squared error by **10.24%** relative to using the current second alone, and by a further **2.83%** relative to the past 5 seconds. **34 of 49 recordings** benefit.

This provides a concrete starting point: an inexpensive representation of history already has predictive value. The next question is how to retain that information with a fixed number of states and use fractional structure to learn a better memory representation from limited training data.

Recording-averaged error for the three classes shared across scenes—people talking, footsteps and children voices—falls by **4.54%**. Macro F1 rises from **37.65%** to **38.54%**. Validation data in all five folds select 5 seconds as the short history and 30 seconds as the long history, giving direct experimental support for studying multiple time scales.

## Experimental results

The data cover 49 original recordings from 5 scene types, with a measured total duration of **189 minutes 51.54 seconds**. The official recording-level five-fold split places each recording in a test set exactly once. All models use the same 9,899 evaluation timestamps, discarding the first 30 seconds of every recording.

At the end of each second, the frontend emits a 48-dimensional log-mel feature for that second. History summaries use only earlier complete seconds. Ridge regularization and F1 thresholds are selected on validation data. The primary metric computes soft-label squared error over the available classes within each recording, then averages recordings equally; it is called Brier below.

| Available information | Recording-averaged Brier ↓ | Class-averaged Brier ↓ | Macro F1 ↑ |
|---|---:|---:|---:|
| Current second only | 0.038756 | 0.036637 | 37.05% |
| Current + past 1 second | 0.037353 | 0.035639 | 37.00% |
| Current + past 5 seconds | 0.035802 | 0.035588 | 37.65% |
| Current + past 15 seconds | 0.035377 | 0.035754 | 37.65% |
| Current + past 30 seconds | 0.034788 | 0.035640 | 38.54% |
| Training mean for the known scene | 0.029828 | 0.035402 | 36.36% |

![History length and recording-level improvements](context_pilot/context_pilot.png)

The long-minus-short Brier difference is **−0.00101317**. For these fixed predictions, the descriptive 95% interval obtained by resampling recordings is **[−0.00191975, −0.00009905]**. The recording-averaged improvement exceeds the pre-specified 2% threshold and the three shared classes improve overall. The experiment therefore meets the predefined screening criterion.

The improvements vary by scene:

| Scene | Recordings improved | Relative improvement in recording-averaged error |
|---|---:|---:|
| Cafe / restaurant | 9 / 10 | +8.60% |
| City center | 6 / 10 | -0.64% |
| Grocery store | 7 / 9 | +6.62% |
| Metro station | 4 / 9 | -0.14% |
| Residential area | 8 / 11 | +2.48% |

This makes the improvement target more specific: retain the long-history gains in cafes, grocery stores and residential areas while improving responses to changes in city-center and metro-station events. The small rise in class-averaged Brier, about 0.15%, also calls for attention to the balance across event classes alongside the overall average.

## Mathematical mechanism: what longer memory improves

### 1. Improving both the mean prediction level and temporal error

For each recording and each annotated class, decompose the time-dependent prediction error into its mean and centered components:

```math
\frac{1}{T}\sum_{t=1}^{T}e_t^2
=\overline{e}^{\,2}
+\frac{1}{T}\sum_{t=1}^{T}(e_t-\overline{e})^2,
\qquad
\overline{e}=\frac{1}{T}\sum_{t=1}^{T}e_t.
```

Here, error is the prediction minus the soft label. Applying the primary metric's recording and class weights gives

| Error component | Past 5 seconds | Past 30 seconds | Share of total improvement |
|---|---:|---:|---:|
| Squared mean error per recording and class | 0.02109600 | 0.02055868 | 53.03% |
| Centered temporal error variance | 0.01470563 | 0.01422977 | 46.97% |
| Total | 0.03580163 | 0.03478845 | 100% |

Longer history improves both components. This suggests two complementary tasks for the next model: estimate a relatively stable acoustic background and track event changes above that background. The post-experiment decomposition identifies where to improve the model; its temporal error variance is distinct from estimation variance across training samples.

### 2. A fractional kernel organizes memory across time scales

A fixed-window average gives equal weight to information within its window and cuts off at the endpoint. A fractional approach can assign historical weights through a smoothly decaying power law, such as the following discrete memory kernel:

```math
k_{\beta}(\ell)=(\ell+1)^{-\beta},
\qquad 0\lt\beta\lt1.
```

A single decay exponent connects nearby and distant time scales, making this a useful structure for studying sound tasks in which brief event changes coexist with slower background changes. The measured gain from 5 to 30 seconds directly motivates such a multiscale representation.

The next experiment will use an exponential-sum approximation over a finite time range to express multiscale memory recursively:

```math
z_{j,t+1}=\rho_j z_{j,t}+(1-\rho_j)x_t,
\qquad
h_t=\sum_{j=1}^{M}w_j z_{j,t},
\qquad 0\lt\rho_j\lt1.
```

Different decay rates retain information over different time scales, while the fractional prior constrains how those scales combine. With fixed poles, learning a few spectral-shape parameters can reduce the degrees of freedom in the memory weights and provide structure for learning from small samples. This is the statistical benefit the project will test.

### 3. Fixed state makes longer memory practical for continuously running small models

The recurrence updates existing states, so work per step does not grow with accumulated audio duration. For 48-dimensional features and 4, 8 or 16 poles, the float32 memory-state requirements are

| Poles | Scalar states | Memory-state bytes |
|---:|---:|---:|
| 4 | 192 | 768 |
| 8 | 384 | 1,536 |
| 16 | 768 | 3,072 |

```math
N_{\mathrm{state}}=Md,
\qquad S_{\mathrm{state}}=4Md\ \mathrm{bytes},
\qquad C_{\mathrm{step}}=O(Md).
```

Frontend buffers, model parameters and readout buffers are counted separately in the full deployment cost. This representation turns a longer observation history into a question of allocating a fixed memory state. It brings the multirate dynamics and elimination of hidden variables studied in FTIM into a learning problem. The mathematical analysis can relate kernel approximation error, state count and fractional-order constraints to prediction error; see [the mathematical formulation](../docs/mathematical_scope.md).

## Next experiment: turn the observed benefit into an algorithm

**Separate background estimation from event tracking.** The training-mean reference for the known scene achieves a Brier of 0.029828, showing the value of background information. The next experiment will first add a scene baseline estimated from training data and test what history contributes to the remaining event variation. It will then study a slow background state estimated from audio, working alongside a fast event branch. This uses background stability while providing a concrete way to improve the response after an event ends.

**Compare fractional memory at fixed state capacity.** With a common causal frontend and equal memory-state bytes, compare ordinary exponential memory, a free exponential mixture, a fractional spectral constraint and a generic smooth spectral constraint. Start with the three small budgets in the table above and progressively reduce the number of training recordings to identify the sample sizes at which the structural prior is most useful. A GRU or stable state-space model can provide subsequent controls.

**Report predictive gains alongside computational cost.** Retain recording-averaged error, shared-class error and macro F1, and measure CPU inference time at batch size 1, complete state memory and the response after event offsets in controlled sound sequences with known boundaries. The goal is to improve predictive value per unit of state capacity and computation time.

These experiments address a focused mathematical question: with limited samples and limited state, how does the estimation benefit of a fractional spectral constraint vary with the true memory structure and its match to the prior?

## Experimental record and reproduction

The long-history screen on real data is complete; the benefit of fractional recurrent models is the next experimental question. The data use one-second soft consensus labels derived from overlapping ten-second segment annotations, and the current metrics use the classes available in each scene. Fine-grained event boundaries will be evaluated on controlled sequences.

- Data files pass the official MD5 and ZIP CRC checks; all 49 recordings match their annotations.
- All 14 causality, data-isolation and model-selection checks pass; synthetic positive and negative controls behave as expected.
- Independent recomputation from exported predictions differs from the original statistics by at most approximately 0.00000000444; the error-decomposition identity holds to floating-point precision.
- [Complete first-experiment metrics](context_pilot/metrics.json), [per-recording results](context_pilot/per_record.csv), [scene and class diagnostics](context_diagnostics.json), and [data checks](data_audit.json).
- [Experimental protocol](../docs/research_protocol.md) and [experiment provenance and numerical evidence](experiment_provenance.json). Scene, class and error-decomposition analyses are diagnostics performed after the first results; they do not change the original screening criteria.
- Data and methods: [MAESTRO Real](https://zenodo.org/records/7244360), [the soft-label paper](https://arxiv.org/abs/2302.14572), and [DCASE 2023 Task 4B](https://dcase.community/challenge2023/task-sound-event-detection-with-soft-labels).
