# Increment 01 — Align memory before asking it to last

**Scientific baseline v0.1 · experiments completed 14 October 2026**

The first question is geometric: a remembered object is useful only if the model carries it to the position where it will appear next. This study combines a spatial memory with a finite approximation to fractional history, then separates camera compensation from temporal weighting.

[Component overview](../../README.md) · [Full report, Chinese](../../reports/first_pilot.md) · [Protocol](../../docs/protocol.md) · [Numerical results](../../reports/results.json)

## Start from a visible failure mode

A camera sees a 24 by 24 crop of a 48 by 48 moving world. Three MNIST digits can leave the view while continuing to move. Keeping the last image predicts the wrong location; storing a static map ignores object motion. The model therefore maintains nine candidate velocity maps and transports each by the candidate object velocity minus the camera action.

The learned writer uses the current image and memory summary to assign visible information to these hypotheses. It never receives the true object velocities or positions. After 24 observed frames, image input stops; the model predicts 48 future views using its recurrent state and the known camera actions.

![Remembered content after observations stop](../../reports/assets/prediction_contact_sheet.png)

## Add temporal structure at fixed history cost

For mode $j$, velocity hypothesis $v$, writer assignment $q_{v,t}$ and feature $f_t$, the pilot uses

~~~math
\begin{aligned}
Z^+_{j,v,t}&=Z^-_{j,v,t}+(1-\rho_j)q_{v,t}f_t,\\
E^+_{j,v,t}&=E^-_{j,v,t}+(1-\rho_j)q_{v,t},\\
Z^-_{j,v,t+1}&=\rho_j\mathcal T_{v-a_t}Z^+_{j,v,t},\\
E^-_{j,v,t+1}&=\rho_j\mathcal T_{v-a_t}E^+_{j,v,t}.
\end{aligned}
~~~

Features and evidence are accumulated separately. The decoder receives the normalized mixture and bounded evidence confidence. Four positive modes approximate a regularized power-law kernel with order $\alpha=0.5$. The fitted weights account for the mode-dependent write gain $1-\rho_j$. The free-mixture model starts from the same effective kernel and learns four mixing parameters.

The [mathematical analysis](../../docs/memory_dynamics.md) proves boundedness under nonnegative writes and positive transport, then propagates a finite-horizon kernel approximation error into a representation error for a prescribed write path. These properties connect the numerical memory approximation to the visual representation it produces.

## What the first comparison found

Training uses 384 episodes, validation 48 and testing 96, with distinct MNIST identities and episode seeds across splits. Six methods share the same examples and two training seeds. Training supervises a 12-frame rollout; testing extends it to 48 frames.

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

**The prescribed spectrum already matched the learned spectrum.** The equal-capacity fractional/free pair differed by about 0.02% in weighted error. That finding made the next question more focused: what part of the behavior requires power-law weighting, and what part comes from having several time scales?

![Error across the 48-frame prediction](../../reports/assets/error_by_horizon.png)

The world has an exact 48-frame return period because velocities and positions are integer-valued on a periodic grid. The camera need not return to the same location. The late-horizon error decrease therefore exposes a transport consistency test as well as a memory test. The next study ends all scored sequences before the first complete world return.

## A small model with measured cost

The fractional model has 22,619 parameters and 972 KiB of FP32 feature/evidence state per sequence. Peak allocated training memory was 332.7 MiB on an RTX 4060 Laptop. A separate batch-one streaming benchmark, with images already on the device, measured 3.82 ms GPU P95 and 3.02 ms CPU single-thread P95. Timing included observation assimilation, transport and readout.

The 12 training/validation runs took 688.6 seconds in total. These resource measurements establish the scale of the prototype and make repeated controlled experiments practical on a laptop.

## The decision that produced Increment 02

Three features of the pilot informed the next experiment:

1. **The fractional/free tie called for a uniform-mixture control.** This distinguishes the power-law shape from generic multi-scale memory.
2. **The single-scale comparison mixed capacity and temporal structure.** The next study adds a state-matched single-scale model and selects its time constant on short validation data.
3. **A long rollout includes the world's spatial return.** The next study uses explicit missing-image intervals and scores entirely before that return.

Increment 02 also uses unit write gain and normalizes all effective kernels to unit gain at age zero. The pilot remains unchanged, so results from the two protocols stay separately interpretable.

Continue with [Increment 02: short training, long occlusion](../02-long-occlusion/README.md). Reproduction commands are in [REPRODUCING.md](../../REPRODUCING.md); the [offline demonstration](../../reports/demo.html) contains the first four fixed test episodes. Training histories and supporting configuration are indexed in [the evidence record](../../reports/evidence/README.md).

