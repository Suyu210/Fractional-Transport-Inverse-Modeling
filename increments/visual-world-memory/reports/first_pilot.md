# Fractional visual memory with a fixed state: motion-memory pilot

2026-10-14 · Fractional Visual Memory

**This pilot establishes a controlled comparison of motion alignment and finite temporal memory.** Given 24 observed frames followed by 48 frames of uninterrupted prediction, spatially aligned fractional memory achieves a foreground-weighted mean squared error of 0.016150: 8.0% below single-scale exponential memory and 17.6% below persistent memory. The model has 22,619 trainable parameters and maintains 972 KiB of persistent state per sequence.

The clearest finding is that **memory must move with the objects and camera before multiple time scales can combine their histories effectively.** Spatial alignment determines whether a remembered shape reaches the right location; temporal structure determines how past observations contribute to prediction. The model combines FTIM's transport modeling with finite-state approximation of history kernels for partially observed visual prediction.

[Frame-by-frame comparison](demo.html) · [Full animation](assets/comparison.gif) · [Mathematical mechanism and derivations](../docs/memory_dynamics.md) · [Experimental protocol](../docs/protocol.md)

## What must the model remember?

Three digits move independently through a periodic 48 × 48 world. The camera sees only a 24 × 24 window at a time. Objects enter and leave the view, overlap, and reappear. The model updates its internal state from visible images and predicts the next image using the camera action.

Both training and testing begin with 24 observed frames. Training predicts the next 12 frames; testing extends uninterrupted prediction to 48 frames. During this prediction interval, the model uses only its accumulated memory and the given future camera actions. The training, validation, and test splits contain 384, 48, and 96 complete episodes, respectively, with digit image identities and episode seeds separated across splits. All methods share the same episodes and use training seeds 17 and 29.

This independently implemented, controlled environment makes the geometry of visual memory directly observable. It is inspired by FloWM's MNIST World. Image dimensions, action definitions, and training scale are recorded in [data sources](../data_sources.json).

![Ground-truth future and four model predictions for the same test episode](assets/prediction_contact_sheet.png)

The demonstration uses training seed 17 and the first four test episodes, showing the first episode by default. The first 24 frames display the shared input; subsequent frames come from each model's saved predictions. Playback supports pausing, timeline scrubbing, and episode selection.

## Results: spatial alignment and multiple time scales both contribute

All values below are averages over two training seeds, 96 test episodes, and 48 predicted frames. Weighted MSE assigns ground-truth foreground pixels five times the background weight and normalizes weights within each frame; lower is better. Foreground IoU uses a threshold of 0.15; higher is better.

| Method | Spatial alignment | Persistent state | Weighted MSE | Full-image MSE | Foreground IoU |
|---|---|---:|---:|---:|---:|
| Fractional, four modes | Yes | 972 KiB | **0.016150** | **0.006233** | 0.3498 |
| Free kernel, four modes | Yes | 972 KiB | 0.016153 | 0.006233 | **0.3499** |
| Single-scale exponential | Yes | 243 KiB | 0.017564 | 0.006719 | 0.3367 |
| Persistent memory | Yes | 243 KiB | 0.019595 | 0.009112 | 0.2210 |
| Fractional, four modes | No camera compensation | 972 KiB | 0.031229 | 0.011153 | 0.1524 |
| Single-scale exponential | No camera compensation | 243 KiB | 0.030914 | 0.009818 | 0.1585 |
| All-background reference | — | — | 0.033739 | 0.008361 | 0.2687 |
| Repeat the last observed image | — | — | 0.038619 | 0.015144 | 0.1276 |

The all-background reference receives an IoU of one on frames with no foreground, so its IoU should be read alongside the foreground-weighted error. The fractional model's foreground MSE is 0.10403, compared with 0.25351 for the all-background reference: its predictions retain foreground information.

**Spatial alignment provides the largest improvement.** With the same four-mode fractional state, compensating for camera displacement reduces weighted error by 48.3%. Transporting memory to the correct location allows previously observed shapes to support prediction in future views.

**Multiple time scales provide a further improvement.** Fractional memory reduces error by 8.0% relative to the single-scale reference with a fixed time constant of eight frames, and by 17.6% relative to memory that overwrites visible regions while retaining invisible regions indefinitely. The four-mode method also uses four times as much persistent state. The figure below presents this capacity–accuracy tradeoff.

**The fractional structure supplies a competitive temporal prior.** The free-spectrum model has the same state capacity, starts from the same four-mode weights, and learns four additional mixture parameters. Their weighted errors differ by only about 0.02%, making them effectively tied in this pilot. The fixed fractional spectrum reaches the accuracy of the learned spectrum, allowing subsequent work to focus on the interaction between temporal scales and spatial transport.

![Prediction error against actual persistent state capacity](assets/error_vs_state.png)

## What happens as prediction continues?

| Prediction interval | Fractional memory | Free kernel, four modes | Single-scale exponential | Persistent memory |
|---|---:|---:|---:|---:|
| Frames 1–12 | 0.012853 | 0.012837 | 0.013760 | 0.015957 |
| Frames 13–24 | 0.018861 | 0.018870 | 0.020854 | 0.021986 |
| Frames 25–48 | 0.016444 | 0.016452 | 0.017821 | 0.020220 |

Fractional memory outperforms the current single-scale and persistent references in all three intervals. Training supervises only 12 consecutive prediction frames, while testing covers a longer evolution.

![Prediction error by forecast horizon](assets/error_by_horizon.png)

The late decline in the error curve has a specific geometric cause. Integer velocities and a periodic boundary of 48 cells return the complete world to the same configuration every 48 frames, although the camera can occupy a different position. This recurrence tests transport consistency. Adding nonperiodic motion and velocity changes would further separate periodic return from the contribution of historical memory.

## Why fractional memory fits this problem

For a candidate object velocity $v$ and camera displacement $a_t$, each memory map shifts by $v-a_t$ per step. A visual writer uses the current image and existing memory to distribute new information among nine velocity hypotheses. Each hypothesis contains four time scales, accumulating image features and observation evidence separately.

Temporal weights follow a regularized fractional-type power-law kernel:

```math
k_\alpha(\tau)=(1+\tau)^{\alpha-1},
\qquad \alpha=0.5,
\qquad
k_\alpha(\tau)\approx\sum_{j=1}^{4}c_j\rho_j^\tau.
```

Four positive exponential modes approximate this curve over the design interval from zero to 96 frames. Each update touches a fixed number of states, so computation and storage remain constant as the history grows. A mode's actual impulse contribution includes both its mixture weight and its write gain; the [memory-kernel plot](assets/memory_kernels.png) shows the effective kernel used by the implementation.

Features and observation evidence are transported and accumulated separately, then normalized. This allows remembered content and the amount of supporting observation evidence to enter the decoder separately. The [mathematical description](../docs/memory_dynamics.md) derives two directly testable properties: positive weights and positivity-preserving transport keep normalized features bounded; with a fixed write path, kernel approximation error yields a representation error bound. These properties provide a starting point for studying finite-state approximation, write feedback, and stability in dynamic scenes.

## Measured laptop cost

Experiments use an Intel Core Ultra 9 185H, 32 GB of RAM, and an RTX 4060 Laptop GPU with 8 GB of memory. Inputs, parameters, and states use FP32, with PyTorch's default cuDNN numerical settings retained.

| Resource | Measurement |
|---|---:|
| Fractional-model parameters | 22,619 |
| Persistent state per sequence, including features and evidence | 972 KiB |
| Fractional-model peak GPU tensor allocation during training | 332.7 MiB |
| Largest peak GPU tensor allocation across the six methods | 425.2 MiB |
| Training and validation for each 200-step run | Approximately 50–62 seconds |
| Total training and validation for 12 runs | 688.6 seconds, approximately 11.5 minutes |

Peak GPU memory refers to tensor memory allocated by PyTorch. The runtime and desktop display have additional costs. The prototype leaves substantial room for multiple seeds, parameter comparisons, and larger environments. Streaming latency is recorded separately and includes receiving an image tensor, updating the state, and producing a prediction.

After training, the checkpoints from seed 17 were timed on a fixed test episode using 20 warm-up updates followed by 200 measured updates. The table below reports fractional-model latency. Inputs were already on the compute device; state initialization and input transfer were excluded. GPU timing synchronized the device before and after each update.

| Device | P50 | P95 | P99 |
|---|---:|---:|---:|
| CPU, one thread | 1.85 ms | 3.02 ms | 4.79 ms |
| CPU, four threads | 1.72 ms | 2.29 ms | 2.59 ms |
| RTX 4060 Laptop | 2.17 ms | 3.82 ms | 4.64 ms |

At this scale, the CPU can handle each streaming update. GPU scheduling overhead is appreciable for small tensors, supporting a practical division between GPU training or batched prediction and a deployment-specific choice of streaming device. Against a 30 frames-per-second target and its 33.3 ms frame budget, the memory module leaves considerable compute headroom. Higher-resolution visual encoding, video decoding, and action planning must be included separately in a complete system budget.

## Mathematical questions motivated by the pilot

**How should finite-capacity fractional memory adjust its temporal weights when motion changes and old information becomes stale?** The question brings together visibility, spatial transport error, and multiscale history in a focused research problem.

1. **Strengthen comparisons under a common budget.** Select the single-scale time constant on the same validation set, train the free spectrum sufficiently, and add a ConvGRU or diagonal state-space model adapted to the same inputs and outputs. Compare accuracy at equal state bytes and, separately, at equal measured latency budgets.
2. **Introduce changes in motion.** Retain the fixed test set and add velocity changes, turns, and longer invisible intervals. Examine when old observations aid recovery and when they produce residual images. These data can still be generated locally.
3. **Study forgetting conditioned on observation evidence.** Adjust the fractional order or mode weights using visibility and motion consistency while preserving positive weights and fixed state capacity. The mathematical focus is how boundedness under write feedback, kernel approximation error, and transport error jointly affect multistep prediction.
4. **Test longer histories.** Extend the observation prefix and invisible intervals gradually. Report five training seeds, error–capacity curves, and error–latency curves, then connect the model to partial-observation tasks on public natural video.

The current results motivate **geometrically consistent fractional visual memory that retains multiple temporal scales in a small world model with a finite state.** [FloWM](https://arxiv.org/abs/2601.01075) supplies the direct background in spatial memory; [FRAC](https://arxiv.org/abs/2609.36314) and [FRACTAL](https://proceedings.mlr.press/v306/li26cx.html) provide related fractional sequence mechanisms. The research question here concerns their connection to partially observed dynamic vision.

## Reproduction

The public release includes code, effective configurations, per-seed results, model-selection records, and demonstrations built from fixed examples. See [reproduction instructions](../REPRODUCING.md) and the [experiment records](evidence/README.md). Tables report the means of two training runs; complete per-seed values and interval errors are in [results.json](results.json). Original checkpoints and per-episode arrays remain local run outputs and can be regenerated with the reproduction commands. Figures and demonstrations use the original saved predictions.

25 tests and 4 subtests passed, covering data splits, coordinate transport, memory capacity, kernel approximation, gradients, and isolation from future images. All 12 checkpoints were selected at the best validation step. Regenerating each of the three complete data splits reproduced its hash. The first four test episodes for every checkpoint were also rerun on the CPU, and all metrics were independently recomputed from the saved predictions. The maximum CPU/GPU pixel difference was approximately 0.000153; the maximum difference in per-frame weighted error was approximately 0.00000249. See [results.json](results.json) for the summary.
