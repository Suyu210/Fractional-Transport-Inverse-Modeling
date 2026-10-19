# Research question and first-experiment protocol

Version: 2026-10-12, specified before fitting models on real audio.

## Research question

At the same persistent-state capacity and causal decision latency, can a fractional memory prior reduce sound event detection error with limited labels? How does its benefit vary with the true dependence on history and mismatch in the prior?

The study proceeds in two steps. The first asks whether a longer past provides additional usable information in the selected data. The second tests the statistical benefit of fractional structure under a fixed budget. A positive history result provides the empirical motivation for the second experiment.

## Mathematical formulation

For causally extracted acoustic features $x_t$, consider exponential memory states:

```math
z_{j,t+1}=\rho_j z_{j,t}+(1-\rho_j)x_t,
\qquad 0\lt\rho_j\lt1.
```

A fractional kernel can be approximated by an exponential sum over a specified finite time range:

```math
k(\ell)\approx\sum_{j=1}^{M}a_j\rho_j^\ell.
```

If the readout uses $h_t=\sum_jw_jz_{j,t}$, the effective kernel coefficients above are $a_j=(1-\rho_j)w_j$; kernel fitting includes this input normalization factor. With fixed poles, the fractionally constrained weight family is generally contained in the free-weight family. The focus is to reduce finite-sample estimation difficulty through structure and characterize its tradeoff with prior mismatch. The fractional order is a memory parameter in this project, rather than a physical property of an acoustic material.

Storing $d$ features for each scalar pole produces $Md$ persistent states. Frontend buffers, normalization, classifier buffers and numerical precision also contribute to the budget. The pole count alone is not the full state count.

## P0: Screen for useful longer history

The dataset is fixed to Zenodo record 7244360. The study uses the five recording-level folds from DCASE 2023 Task 4B, with disjoint training, validation and test recordings in each fold. Official recording lists and class definitions are pinned to source commit `1f9e1a04d03ee17d4124b3e860867e6b0ae27662`.

- Frontend: native sample rate, averaged stereo channels, 25 ms Hann analysis windows, 10 ms hops and 48 mel bands. Only complete short windows within the current second are used; power is averaged before taking the logarithm.
- Timing: the first feature uses the first second of audio and is emitted at that second's end. A decision for the current one-second bin waits up to one second for information relative to the bin's start. Computational runtime is not the complete event-response latency.
- History conditions: the current one-second feature plus mean features from the past 0, 1, 5, 15 or 30 seconds. The history window excludes the current second. Every condition discards the first 30 seconds of each recording to keep evaluation timestamps identical.
- Model: linear ridge regression with an intercept predicts soft labels; outputs are clipped to the unit interval. Input dimensions are the same across history conditions, while history buffers differ. This stage therefore does not compare equal-state models.
- Regularization candidates: 0.0001, 0.001, 0.01, 0.1, 1 and 10. The objective is mean squared error plus a squared-weight penalty; the intercept is unpenalized. Normalization is fitted on training data alone.
- Selection: validation data alone select regularization strength, the short-history candidate from 1/5 seconds and the long-history candidate from 15/30 seconds within each fold. Test data do not select windows or thresholds.
- Primary evaluation: compute soft-label Brier error only for classes offered to annotators in the corresponding scene. Missing per-second entries are zero-filled under the export convention; this differs from human-confirmed event absence and remains explicit in the interpretation.
- Robustness evaluation: the three classes shared across scenes are children voices, footsteps and people talking. Also report a scene-information reference using training-set scene means. It uses known scene metadata and is not a deployable acoustic model.
- F1: select class thresholds on validation data alone from the 0.10 to 0.90 grid in increments of 0.05. The primary results do not optimize thresholds against test labels.
- Unit of inference: the original recording. Adjacent seconds are not independent samples. Recording-level resampling intervals describe uncertainty over test recordings for fixed trained predictions; they do not cover uncertainty from retraining, model selection or generalization to new scenes.

The provisional criterion for proceeding is that the validation-selected long-history model improves recording-averaged Brier by at least 2% relative to the short-history model, the upper endpoint of the 95% bootstrap interval for paired recording differences is below zero, and the three shared classes do not deteriorate overall. The 2% threshold is a working choice for this project, not a statistical constant. If only particular classes benefit, analyze their mechanisms first. If the overall result does not support longer history, stop increasing model size and reconsider task suitability.

This development-set experiment is exploratory. Even if it meets the criterion, supplementary tests of label smoothing, scene recognition and persistent event backgrounds remain necessary, with independent data reserved for subsequent confirmation.

## Known confounders and follow-up validation

MAESTRO's per-second labels come from annotations of overlapping ten-second segments with a one-second hop. Longer history may fit this annotation mechanism. Gains from histories exceeding ten seconds are therefore of particular interest, but they alone do not establish physical long memory.

The data contain 49 independent recordings; partitioning them into tens of thousands of timestamps does not by itself establish a large sample. Class annotations depend on the scene, and a scene-constant prior may provide a strong shortcut. Scores from the official offline bidirectional network are not a direct comparison under the same causal budget.

False positives after an event ends can be defined in this dataset only relative to the per-second consensus labels. Precise onsets and offsets, response latency and label uncertainty should be evaluated separately on controlled sound sequences with known temporal boundaries.

## P1: After the history screen passes

Use a common causal frontend and readout to compare a free exponential mixture, a fractional spectral constraint, a generic smooth spectral prior with the same parameter count, a stable state-space model and a unidirectional GRU. Define sample size by the number of training recordings and form training subsets subject to scene-coverage constraints. Hold state bytes fixed, and separately report the actual parameter count, frontend memory, P50/P95/P99 inference time and algorithmic waiting time.

After P0, choose the model order, memory horizon, training budget and independent validation data for the next phase based on the effects that the screen can resolve. P1 has not yet been implemented or run.

## Relation to prior work

- [FRAC (2026)](https://arxiv.org/abs/2609.36314): direct prior work on fractional dynamics, exponential sums and finite-state recurrences.
- [FRACTAL (ICML 2026)](https://proceedings.mlr.press/v306/li26cx.html): fractional measures for recurrent representations.
- [LongSpike (2026)](https://arxiv.org/abs/2606.12895): speech-command experiments with fractional state-space models.
- [HiPPO Zoo (2026)](https://arxiv.org/abs/2602.21340): a systematic study of multiscale and interpretable memory.
- [The MAESTRO paper](https://arxiv.org/abs/2302.14572): the source for annotation construction and soft-label training.

The contribution to be tested is the finite-sample benefit under a fixed budget and the conditions under which it holds. Combining modules or choosing an application domain is not, by itself, the novelty claim.
