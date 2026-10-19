# Controlled visual-memory pilot

## Question and prediction task

The experiment asks whether a fractional temporal structure helps a fixed-capacity spatial memory predict a partially observed dynamic scene. The primary comparison holds the velocity hypotheses, temporal poles, feature dimensions, writer and decoder architecture fixed while changing the mixture constraint.

At time $t$, the model receives a grayscale local image $o_t$ and a camera action $a_t$. The action is a displacement from the current frame to the next frame, ordered by image row and column. Given a prefix of observations and a proposed future action sequence, the model predicts future local images.

Only `observation` and `action` enter the model. Ground-truth object positions, velocities, identities and full-world images remain evaluation fields. Future actions are known intervention inputs; future observations are prediction targets.

## Transported finite memory

Let $v$ denote one of nine fixed velocity hypotheses, $j$ a temporal mode, and $\mathcal T_\delta$ a periodic image translation by displacement $\delta$. Each mode stores a feature numerator $Z_{j,v}$ and evidence $E_{j,v}$. A shared visual writer produces a nonnegative assignment $q_{v,t}$ and features $f_t$ from the current view and current memory summary. Writes occupy only the visible patch.

For exponential and fractional memories, the observe and advance operations are:

```math
\begin{aligned}
Z^+_{j,v,t}&=Z^-_{j,v,t}+(1-\rho_j)q_{v,t}f_t,\\
E^+_{j,v,t}&=E^-_{j,v,t}+(1-\rho_j)q_{v,t},\\
Z^-_{j,v,t+1}&=\rho_j\mathcal T_{v-a_t}Z^+_{j,v,t},\\
E^-_{j,v,t+1}&=\rho_j\mathcal T_{v-a_t}E^+_{j,v,t}.
\end{aligned}
```

During open-loop prediction, the two write operations are skipped. Transport and decay continue at every step. The decoder receives the weighted feature summary and a bounded function of its evidence:

```math
R_{v,t}=\frac{\sum_j w_j Z_{j,v,t}}
{\max\left(\varepsilon,\sum_j w_j E_{j,v,t}\right)},
\qquad w_j\geq0,
\qquad \sum_jw_j=1.
```

Evidence normalization separates remembered appearance from accumulated observation support. The temporal kernel therefore describes the unnormalized history contributions; the final prediction also depends on the evidence and learned decoder.

The fractional version uses fixed order $\alpha=0.5$ and four logarithmically spaced time constants from one to 256 frames. Nonnegative least squares fits the prescribed power-law kernel at ages zero through 96, with relative-error weighting and no image or validation data. The free version uses the same poles and initial mixture, then learns the mixture weights. Both combine modes before the shared writer and decoder, so mode-specific output matrices cannot absorb the tested weights. The fitted approximation and learned spectrum can be inspected directly through the model's kernel interface.

The persistent reference replaces memory within the currently observed patch and preserves the rest, then transports it without temporal decay. The camera ablations retain object-velocity transport but replace camera displacement by zero.

## Capacity and resource accounting

The configuration uses four temporal modes, nine velocity hypotheses, two feature channels, one evidence channel and a 48 by 48 memory map. The total persistent float32 state per episode is:

```math
B=4M\cdot9\cdot(2+1)\cdot48^2\ \text{bytes}.
```

| Method | Modes | Actual state bytes | Comparison role |
|---|---:|---:|---|
| `fractional_aligned` | 4 | 995,328 | Structured temporal mixture with motion alignment |
| `free_aligned` | 4 | 995,328 | Same-capacity freely learned positive mixture |
| `exponential_aligned` | 1 | 248,832 | Compact single-timescale reference |
| `persistent_aligned` | 1 | 248,832 | Compact memory without temporal decay |
| `fractional_unaligned` | 4 | 995,328 | Camera-compensation ablation |
| `exponential_unaligned` | 1 | 248,832 | Camera-compensation ablation at one mode |

The fractional/free pair tests temporal structure at equal capacity. Single-mode references use their smaller actual states; comparisons with them include the storage difference. Static network parameters and buffers are reported separately from persistent per-episode state.

Latency measures observation assimilation, memory transport and image readout together at batch size one. Twenty warm-up updates precede 100 measurements. GPU measurements synchronize before and after each timed update; the report gives the median, 95th and 99th percentiles. Training reports peak allocated GPU memory and elapsed training-plus-validation time. The recorded environment identifies the device, library versions and CPU thread count.

## Data and relation to MNIST World

The simulator follows the core task introduced by [FloWM](https://flowequivariantworldmodels.github.io/): independently moving digits occupy a larger world while a camera observes a local window. This project supplies a controlled pilot generator with explicit, testable geometry.

| Property | Pilot setting |
|---|---|
| World and view | 48 by 48 torus; camera-centred 24 by 24 patch |
| Objects | Three MNIST sprites, resized to 10 by 10 with antialiased bilinear interpolation |
| Dynamics | Constant integer velocity per object; each axis selected from minus one, zero and one |
| Camera | Integer displacements from the same nine choices; a new choice every eight steps |
| Rendering | Periodic wrapping and pixelwise maximum where sprites overlap |
| Splits | 384 train, 48 validation and 96 test episodes |

Training uses original MNIST training-image indices 0 through 49,999; validation uses indices 50,000 through 59,999. Test episodes use the original MNIST test set. Split-specific episode seeds provide independent scenes and actions. The formal pilot uses data seed 10414, distinct from the resource probe's seed 10401. Every method receives the same episode tensors, whose hashes are recorded before model fitting.

The inspected FloWM release loads pre-generated videos and configures 32 by 32 observations with previous-to-current actions. Here, frames are generated on demand, actions point from the current frame to the next, and split sizes and horizons are set for a laptop experiment. These differences are recorded in [data provenance](../data_sources.json); the resulting scores describe this controlled pilot.

With integer velocity components and a 48-cell periodic domain, every object returns to its initial world position after 48 steps. The full world image therefore repeats after 48 frames, or sooner in a static scene; the camera trajectory generally does not repeat. This supplies an exact periodic consistency check for memory transport. The full horizon curve distinguishes prediction between spatial returns from recovery around a complete cycle. Evidence for temporal weighting comes from paired methods sharing this geometry, interpreted together with the shorter horizon bands.

## Training and checkpoint selection

The configuration in [pilot.json](../configs/pilot.json) specifies two training seeds, 17 and 29. Each model receives 200 updates, batch size four, AdamW with learning rate 0.002 and weight decay 0.0001, and gradient clipping at norm one.

Training observes 24 frames and predicts the next 12 without future-image feedback. A smaller auxiliary loss teaches one-step prediction within the observed prefix. For target pixel $y_i$, the foreground weight is:

```math
\omega_i=1+4\mathbf 1\{y_i\gt0.15\},
\qquad
\ell(\hat y,y)=\frac{\sum_i\omega_i(\hat y_i-y_i)^2}{\sum_i\omega_i},
\qquad
L=L_{\mathrm{future}}+0.25L_{\mathrm{prefix}}.
```

The training loss first normalizes within each episode and then averages episodes. Validation uses the 12-frame future weighted error, evaluated at the first update and every 40 updates. Each run selects its lowest-validation-error checkpoint. Test scores do not enter checkpoint selection.

## Held-out evaluation

Testing provides the same 24-frame observed prefix and predicts 48 future frames. The first 12 match the training horizon; frames 13–24 and 25–48 test longer prediction. Report the full-horizon average and these three bands for each training seed.

- **Foreground-weighted MSE:** primary prediction metric, using the same pixel weights as training.
- **MSE:** full-image squared error, supplemented by separate foreground and background errors.
- **Foreground IoU:** overlap after thresholding both prediction and target at 0.15.
- **Zero-image reference:** measures the score attainable by predicting only background.
- **Latest-view reference:** repeats the last observed local image throughout the rollout.

Evaluation first computes each frame's metric, then averages frames and episodes. Foreground error excludes frames with no foreground pixels; IoU is one when both foreground masks are empty. These conventions apply to all methods and references; foreground and full-image scores are read together.

Per-episode arrays preserve paired comparisons. The first four test episodes are saved for reproducible visual examples. The intended display shows the observed prefix, ground-truth future views, competing predictions and error growth with horizon. A memory-kernel plot connects the visual result to the temporal mechanism.

## Reproduction and references

Follow the commands in [the README](../README.md). Run artifacts contain the effective configuration, environment, split hashes, validation traces, selected checkpoints, predictions and per-episode metrics. A short probe exercises the complete data-to-prediction path before the full two-seed run.

The mathematical design draws on [FloWM](https://arxiv.org/abs/2601.01075) for motion-respecting visual memory, [diagonal state-space models](https://arxiv.org/abs/2206.11893) for compact multiscale state, and [exponential approximation of fractional history](https://arxiv.org/abs/1511.03453) for finite recursive evaluation. [MNIST](https://yann.lecun.org/exdb/mnist/) supplies the original digit images. Attribution and data transformations are recorded separately in [data_sources.json](../data_sources.json).

[FRAC](https://arxiv.org/abs/2609.36314) is a direct architectural neighbour: it approximates fractional power-law memory with a finite, logarithmically spaced exponential bank and uses that bank in a selective sequence model. [FRACTAL](https://proceedings.mlr.press/v306/li26cx.html) follows a different mathematical route through fractional-measure projection operators, a tunable singularity index and diagonal state-space representations. These works establish the broader fractional-memory context. The present pilot isolates a narrower question: how a prescribed temporal spectrum and action-conditioned spatial transport combine when visual observations cease. Its six methods are controlled internal comparisons; subsequent external comparisons can adapt the published architectures to the same visual task.
