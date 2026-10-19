# Visual world memory: scientific increments

These versions identify the component's research baselines. The initial public review package assembles both completed studies; the experiment dates below are not claims of earlier GitHub releases.

## 0.2.0 — Short training, long occlusion

Experiment completed 19 October 2026. Current candidate baseline.

- Added an explicit occlusion/recovery timeline with 12 observed frames, training gaps of 1, 2 and 4, and test gaps up to 32.
- Added uniform mixing, a second free-kernel initialization and a single-scale reference with matched recurrent state.
- Equalized effective zero-age gain with unit writes; selected single-scale time constants using short validation alone.
- Expanded to five training seeds and 128 test episodes, with scoring before the world's first complete return.
- Added known-object foreground scoring and prediction-before-observation recovery measurements.
- Preserved the formal comparison and added separate frozen-checkpoint normalization-floor and one-seed time-scale diagnostics.
- Derived normalized-mixture sensitivity, a finite-time slow-mode bound and a prospective content/log-evidence state.
- Added a dedicated report, seven figure pairs, an offline comparison and an independent numerical replay checker.

The first pilot's generator, model, runner and tests remain present. The second study has its own modules and configuration. The new log-evidence representation is a mathematical proposal for a future version.

## 0.1.0 — Motion-aligned finite memory

Experiment completed 14 October 2026. Preserved scientific baseline.

- Established the partial-view moving-digit task and action-conditioned prediction interface.
- Implemented transported feature/evidence states with fractional, free, single-exponential and persistent temporal structures.
- Isolated camera compensation through aligned and unaligned comparisons.
- Compared six methods across two training seeds and 96 held-out episodes.
- Recorded state bytes, training memory, update latency, horizon errors and foreground metrics.
- Derived boundedness and finite-horizon kernel-to-representation error propagation for prescribed writes.
- Delivered the first report, machine-readable results, static figures, animation and offline demonstration.

## Baseline relationship

Component versions are independent of the parent FTIM release and the audio-memory increment. This directory supplies its own dependencies, configuration, tests, results and reproduction commands. The parent transport and inverse-modeling code remains outside the component.

