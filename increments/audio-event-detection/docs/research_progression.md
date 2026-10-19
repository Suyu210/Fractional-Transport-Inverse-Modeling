# Research progression: from useful history to a memory design

The audio line begins with a practical question: can a small causal predictor use past sound to interpret the present? The first experiment, run on 12 October 2026, answers this with a window-based probe. The steps below separate the observed result, the mechanism suggested by the result, and the next test.

## 1. Define the target before choosing a memory

MAESTRO Real provides soft event activity labels on a one-second grid. The target is annotator consensus, estimated from overlapping ten-second windows. A squared-loss predictor therefore estimates its conditional mean:

```math
p^*_{\mathrm{ann}}(\mathcal H_t)
=\mathbb E[\widetilde Y_t\mid\mathcal H_t].
```

The frontend emits one 48-dimensional feature after each complete second, with no future audio and with recording boundaries resetting the history. The [data contract](data_contract.md) makes label availability, scene masks, folds, and timing explicit.

**Established:** a reproducible causal task on 49 original recordings. Tests verify that changing future samples cannot change completed features or past context.

**Next question:** how much additional history is useful with the acoustic representation held fixed?

## 2. Test history before introducing a special kernel

The probe adds past 1-, 5-, 15-, or 30-second means to the current feature and uses the same class of ridge readouts. Each condition is scored on identical time points. All hyperparameter and short/long window choices use validation recordings.

The selected 30-second condition gives a recording-mean Brier of 0.034788, compared with 0.035802 for the selected 5-second condition and 0.038756 for the current-only condition. The relative improvements are 2.83% and 10.24%, respectively. All five validation folds independently choose 5 seconds from the short pair and 30 seconds from the long pair.

The pre-specified screening criterion passes. Separately, a synthetic target with a known 30-second dependency passes the same screening pipeline; a target depending only on the current input does not. The [synthetic control results](../reports/synthetic_controls.json) support the interpretation of the measurement procedure.

**Established:** longer history contains useful information for this frontend and label target. Window buffers differ, so this stage measures information value rather than equal-memory efficiency.

**Next question:** is the gain mainly a more stable estimate of the background, a better response to event changes, or both?

## 3. Use the error structure to sharpen the model

The mean-error identity decomposes held-out squared loss into squared mean error and centered temporal variance. From 5 to 30 seconds, the mean-error component accounts for 53.03% of the net improvement; temporal variance accounts for 46.97%. This diagnostic was computed after the history screen and retains its original predictions and selection rules.

The improvement is not distributed evenly. Café/restaurant recordings improve by 8.60% on average, grocery stores by 6.62%, and residential areas by 2.48%; city-center and metro-station means worsen by 0.64% and 0.14%. The three shared classes improve overall, while pooled class-averaged Brier increases slightly. All of these outcomes remain in the [first report](../reports/first_pilot.md).

A reference predictor using the known scene identity and training-label means has a Brier of 0.029828. This exposes a useful source of information: a large part of the task concerns background activity rates. A causal acoustic model can aim to estimate that background from sound and combine it with a faster residual signal.

**Established:** both mean level and temporal variation contribute to the observed improvement; scene context is especially informative.

**Design consequence:** study slow background memory and fast event response jointly. Compare methods on overall error and their response when an event ends.

## 4. Ask what structure buys at a fixed state budget

A finite bank of exponential states offers constant storage in the length of the stream. The mathematical choice is how to combine those states. A fractional spectrum imposes a low-dimensional relation between timescales and weights. A free spectrum can fit more shapes, but also estimates more degrees of freedom.

For a fractional family contained in a free family,

```math
\mathcal F_{\mathrm{frac}}\subseteq\mathcal F_{\mathrm{free}},
\qquad
\inf_{f\in\mathcal F_{\mathrm{free}}}R(f)
\leq\inf_{f\in\mathcal F_{\mathrm{frac}}}R(f).
```

The research opportunity lies in finite-sample learning: a structured family may estimate a useful memory law more reliably when recordings are scarce. The [mathematical analysis](mathematical_scope.md) formulates this through bias and estimation variance, and relates finite-horizon kernel approximation error to prediction risk.

The next experiment will hold the frontend, readout, state precision, persistent-state bytes, and data splits fixed. Fractional, free, uniform, and single-scale memories will be compared with a generic smooth-spectrum prior. Varying the number of training recordings will test when the constraint is most valuable. Controlled sequences with known event boundaries will measure the balance between persistence and delayed turn-off.

**Current boundary:** version 0.1.1 implements and preserves the history-availability experiment and its diagnostics. Fixed-capacity fractional-memory models, measured CPU latency, and exact event-boundary experiments belong to the next increment.

## Evidence carried forward

| Research question | Evidence retained in this baseline | Next test |
|---|---|---|
| Does past sound help? | Five-fold window comparison; common time points; paired recording results | Replace the longer buffer with a finite recurrent state |
| Is the measurement sensitive to history? | Positive history-dependent and negative memoryless synthetic controls | Add controlled spectral mismatch |
| What accounts for the improvement? | Mean/temporal error decomposition; scene and class diagnostics | Slow background plus fast residual |
| Does fractional structure improve learning? | Risk formulation and finite-horizon approximation bound | Same-capacity kernels across training-set sizes |
| Does the model meet a streaming budget? | Causal frontend and explicit one-second information timing | Full persistent memory and batch-one CPU latency measurements |

This baseline makes each transition inspectable: the numerical result motivates the next question, and the next model has an observable purpose.

