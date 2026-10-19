# Changelog

## 0.1.1 — English documentation and mathematical typesetting

- Revised all research documentation in English while preserving its structure, mathematical arguments and experimental results.

- Separated inline mathematics from adjacent Chinese punctuation so GitHub renders every intended formula.
- Preserved the model, data, metrics and numerical results of 0.1.0.

## 0.1.0 — Causal acoustic history, 2026-10-19

First independently versioned audio increment within FTIM. The scientific experiment dates from 2026-10-12; this version records its reproducible research baseline.

### Included experiment

- Native-rate causal log-mel extraction with one-second outputs and explicit observation timing.
- Official five-fold, recording-level history comparison on MAESTRO Real: current-only and 1-, 5-, 15-, and 30-second histories.
- Validation-only regularization, short/long history selection, and class thresholds.
- Recording-level scores, paired differences, synthetic controls, and post-experiment scene/class and mean/temporal-error diagnostics.
- A mathematical route from finite-state kernel approximation to finite-sample prediction risk.

### Publication and portability

- Added an English increment README, research progression, independent version contract, and data provenance.
- Pinned fresh metadata acquisition to the experiment's official-source commit; `--refresh` remains an explicit opt-in to a newer version.
- Corrected the first-download sequence to populate official metadata before an offline audit.
- Moved newly generated source snapshots to `runs/` so reproductions preserve the published experiment provenance.
- Retained the original frontend, model fitting, scoring, numerical results, and figure.

### Next experiment

Fixed-capacity fractional, free, uniform, single-scale, and generic smooth-spectrum memories; training-sample sensitivity; and streaming memory, latency, and event-response measurements.

