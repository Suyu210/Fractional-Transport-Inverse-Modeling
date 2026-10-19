# Visual prediction through long occlusions after short-horizon training

The experiment asks: **at the same persistent state capacity, can fractional memory help a small model trained only on short occlusions retain predictive information about a scene that remains invisible for much longer?**

The comparison centers on the structure of temporal weights. Every model transports past features along candidate motion directions into the current coordinates; the fractional model additionally organizes information of different ages through a power law. A fixed uniform mixture tests the effect of multiple time scales alone, free kernels test redistribution of those scales through learning, and single-scale kernels test allocating state to one time scale. The primary results concern the complete scene. Separate metrics for objects actually observed during the initial phase make retention of known information visible.

Experiment parameters are defined in [occlusion.json](../configs/occlusion.json); timing and scoring are implemented in [occlusion_experiment.py](../fvm/occlusion_experiment.py). The controlled visual world is constructed from MNIST sprites for mechanism comparisons. Its generation procedure and original sources are recorded in [data_sources.json](../data_sources.json).

## 1. Shared model and memory kernels with unit-gain writes

The scene is a periodic grid of side length 48. The camera observes its central 24 × 24 image at each step. Three objects are formed from MNIST images resized to 10 × 10; overlapping pixels are combined by their maximum. Each coordinate of object velocity and camera displacement belongs to $`\{-1,0,1\}`$. Object velocities remain fixed within a sequence, while the camera selects a new action every 8 steps. Image coordinates follow row-column order.

Each model stores 9 candidate velocity directions. True object velocity belongs to evaluation metadata; the model learns assignment weights for each direction from the images. Camera actions are known inputs. The common spatial transport uses candidate object velocity minus camera displacement. The write network, evidence normalization and prediction network use the same construction.

Every temporal mode receives the same unit-gain write in this experiment. Let $\rho_j$ be the one-step decay factor and $c_j$ the nonnegative mixture weight used at readout. Then

```math
k(\ell)=\sum_{j=1}^{M}c_j\rho_j^\ell,
\qquad
c_j\geq0,
\qquad
\sum_{j=1}^{M}c_j=1,
\qquad
k(0)=1.
```

This gives all methods the same kernel gain for newly written information, concentrating the comparison on the shape of temporal decay. The four-mode models use time scales geometrically spaced between 1 and 256, with $\rho_j=\exp(-1/\tau_j)$. All four-mode methods share these fixed decay factors.

The fractional target is

```math
k_\alpha(\ell)=(1+\ell)^{\alpha-1},
\qquad \alpha=0.5.
```

Fixed weights are obtained by approximating this target with a nonnegative sum of exponentials over ages 0 to 96, then normalizing the weights to sum to one. The fit uses only the prescribed mathematical function, with no training, validation or test images. A finite set of modes turns power-law memory into a recurrence with fixed state capacity; longer sequences require no additional stored images.

The kernel acts on both the feature numerator and the evidence denominator, and readout also includes normalization and a learned local correction. For a single isolated write, common decay can cancel between numerator and denominator. The temporal kernel therefore acts mainly through relative weights across multiple writes and through evidence strength supplied to the prediction network. Improvements in long-term prediction are measured by the experiments.

The unit-gain write rule is implemented in [occlusion_models.py](../fvm/occlusion_models.py). The transport, normalization and boundedness arguments in [memory_dynamics.md](memory_dynamics.md) from the motion-memory experiment remain applicable. Its exponential-moving-average write gain belongs to that implementation; the occlusion experiment uses the unit-gain definition above.

## 2. Controls and a common state budget

| Method | Temporal weights | Modes | Feature channels | Persistent state per sequence | Learned parameters |
|---|---|---:|---:|---:|---:|
| Fixed fractional kernel | Fixed power-law approximation | 4 | 2 | 972 KiB | 22,619 |
| Free kernel: fractional initialization | Learn mixture weights from a power-law initialization | 4 | 2 | 972 KiB | 22,623 |
| Fixed uniform mixture | Equal weights on four scales | 4 | 2 | 972 KiB | 22,619 |
| Free kernel: uniform initialization | Learn mixture weights from equal weights | 4 | 2 | 972 KiB | 22,623 |
| Single-scale kernel | One exponential selected by short-occlusion validation | 1 | 2 | 243 KiB | 22,619 |
| Single-scale kernel with matched state capacity | One exponential selected by short-occlusion validation | 1 | 11 | 972 KiB | 57,836 |

Free kernels learn four mixture weights through softmax, preserving positivity and unit sum; decay factors remain fixed. The two initializations ask whether relaxing the fractional constraint helps and whether training depends on the fractional starting point. For a given seed, the four multiscale models share network initialization, batch sampling and occlusion-length sampling.

Persistent state contains feature maps and one evidence map for each temporal mode and candidate velocity direction. With FP32 storage, its size in bytes is

```math
B=4 M V(C_f+1)W^2,
\qquad V=9,
\qquad W=48.
```

Four modes with two feature channels give $M(C_f+1)=12$. A single mode with 11 feature channels has the same state capacity. Increasing the channel count also enlarges the write and prediction networks, so the single-scale model with matched state capacity has more learned parameters. The table retains the lower-cost single-scale model to show its actual state cost.

## 3. Short-occlusion training and long-occlusion evaluation

Each sequence begins with 12 complete local observations. Image input then stops, while the model continues to receive camera actions and predict each frame. At the end of occlusion, the model first predicts the returning image, then receives it before predicting the next frame.

| Phase | Training and validation | Test |
|---|---|---|
| Initial observations | 12 frames | The same 12 frames |
| Consecutive missing images | Training samples 1, 2 or 4 frames; validation fixes 4 frames | Separately evaluate 4, 8, 16 and 32 frames |
| Recovery | 4 predictions; receive the first 3 recovery images in order | The same ordering |
| Cached sequence length | 20 frames | 48 frames |

For a 32-frame occlusion, frames 0 through 11 form the observed prefix, frames 12 through 43 are invisible, and frames 44 through 47 form recovery. Before predicting frame 44, the last image received is still frame 11. Frame 44 is received only after its prediction has been made.

The longest missing interval during training is 4 frames. Predicting the first recovery frame advances one more step, so the training loss includes an unobserved prediction **5 steps after the last observation**. The 32-frame test occlusion and its first recovery frame evaluate predictions 32 and 33 steps after the last observation, respectively.

Fixed integer velocities return the complete world to its initial positions at step 48. Evaluation uses only frames 0 through 47; the full-world return at frame 48 does not enter the score. The camera continues to move according to its actions, and some objects may reenter the view earlier. Evaluation retains these naturally occurring scene changes.

For each test occlusion length, the state is reinitialized from the same observed prefix and evaluated with the same checkpoint selected during training. Test images never update model parameters. Images inside the invisible interval enter only the loss or score, and recovery strictly follows prediction before observation.

## 4. Training, tuning and data splits

Training uses 512 sequences, validation uses 64, and testing uses 128. The three sets retain the original MNIST identity split: official training indices 0 through 49,999 for training, 50,000 through 59,999 for validation, and the official test set for testing. Image identities and complete-sequence random seeds are separated across splits; the base generation seed is 10419. Changing sequence length preserves the existing prefix of images, actions and evaluation masks exactly.

Formal training seeds are 17, 29, 43, 61 and 79, giving 5 runs per method. Each run uses 320 steps, batch size 4, learning rate 0.002, AdamW with weight decay 0.0001, and gradient clipping at norm 1. A single randomly sampled training occlusion length is shared within each batch.

The total loss combines prediction during the invisible interval, one-step prediction during the observed prefix, and recovery prediction:

```math
\mathcal L=
\mathcal L_{\mathrm{blind}}
+0.25\mathcal L_{\mathrm{prefix}}
+0.25\mathcal L_{\mathrm{recovery}}.
```

Each loss term is a foreground-weighted mean squared error. A pixel receives weight 5 when its true intensity exceeds 0.15 and weight 1 otherwise. During training, each term is first normalized by pixel weights over its corresponding time interval within each sequence, then averaged across the batch.

Short-occlusion validation runs at step 1 and every 80 steps thereafter. Checkpoints are selected solely by mean weighted error over the 4-frame occlusion interval. Each of the two single-scale methods chooses its time constant from 2, 8, 32 and 128. Every candidate uses the independent tuning seed 101, the same 320-step training budget, and the same short-occlusion validation rule. After selection, the method is retrained with the 5 formal seeds. Test results do not enter time-constant or checkpoint selection. The selected configuration is saved in the tuning run's `selected_config.json`.

## 5. Known-object masks and full-scene scoring

The evaluation mask selects only objects sufficiently observed during the initial 12 frames. Let $S_i$ be the complete object sprite, $O_{i,t}$ its current local image rendered in isolation, and $I_t$ the actual image obtained by taking the maximum across all objects. An object contributes to a pixel in the actual image when

```math
O_{i,t}(x)\geq I_t(x)-10^{-7}.
```

Visible intensity is accumulated only over those pixels. An object is marked as known only if at least two frames in the initial prefix satisfy

```math
\sum_x O_{i,t}(x)
\mathbf 1\{O_{i,t}(x)\geq I_t(x)-10^{-7}\}
\geq\frac12\sum_x S_i(x).
```

Once eligibility is determined, it remains fixed. At each evaluation time, the known-foreground mask is the union of pixels from eligible objects whose intensity exceeds 0.15 and that contribute to the actual maximum-composited image. If a brighter unknown object covers a known object, the covered pixel is excluded from known foreground. Ties at the maximum may be attributed to both objects.

Masks are generated from original digit identities, sprites, object positions and camera positions, and are used only for scoring. Model inputs always remain the images permitted by the observation schedule and the camera actions. Unknown objects remain in the scene and in full-image metrics, and sequences with no known objects remain in the complete test set.

The primary metric is **full-image weighted mean squared error over the last 4 frames of a 32-frame occlusion**, concentrating the evaluation on prediction after a long interval without images. Also report:

- Per-frame errors and mean errors over the full interval for each occlusion length.
- Full-image mean squared error, foreground error, background error and foreground intersection over union.
- Known-foreground error over the same late interval, together with the proportion of frames containing known foreground.
- Prediction error on the last occluded frame, the first recovery frame, and after receiving 3 recovery images.
- Persistent state bytes, model parameter count, peak training GPU memory and latency per update.

Evaluation first normalizes each frame by its pixel weights, then averages over the relevant sequences and times. A frame with no known foreground has a missing known-foreground error rather than zero error; the fraction of eligible frames is also reported. Full-scene metrics cover every test frame. A zero image and the last observed image serve as additional static references.

## 6. Connecting results to mathematical questions

The fractional and fixed uniform kernels share the network, modes, decay factors and state capacity, so their difference directly tests power-law weight allocation. The two free kernels test whether short-occlusion supervision can learn weights suitable for long-term prediction and whether fractional initialization helps. The single-scale kernel with matched state capacity asks whether distributing finite state across time scales retains information longer than adding feature channels at one time scale.

The clearest evidence would be a sustained long-horizon benefit on both the complete scene and known objects across the five training seeds, evaluated on the same test sequences. If a benefit is concentrated in particular time scales, visible histories or recovery phases, per-frame curves and evaluation masks can localize its source and guide changes to kernel shape, write rules and long-term prediction objectives.

Saved results include configurations, source digests, complete split digests, checkpoint-selection histories, metrics for every sequence and time, and the fixed first four test examples. Together they support recomputation from the published plots back to the underlying prediction arrays.

## 7. Additional diagnostics of time constants and numerical representation

After the formal comparison, saved checkpoints are used to explain long-occlusion behavior. Both diagnostics preserve the formal training, short-validation selection and primary results.

The first diagnostic evaluates all eight single-scale checkpoints from tuning under a common procedure. They share one tuning seed and cover two state capacities and four time constants. Short-validation and long-occlusion errors are presented together to examine the time scales favored by short-horizon selection; long-occlusion results do not reselect the formal baseline. Evidence strength is measured only along transport paths with historical write support in known foreground, with distributions recorded both per velocity hypothesis and after aggregation across velocities.

The second diagnostic fixes the ten formal single-scale checkpoints and lowers both evidence-denominator floors at inference from $10^{-6}$ to $10^{-12}$, then evaluates the 32-frame occlusion. Learned parameters, kernels, confidence formulas, output clipping and checkpoint selection remain unchanged. Each diagnostic first replays the original floor and checks the saved metrics, then computes results with the smaller floor. This measures sensitivity of existing checkpoints to the numerical implementation; no model is retrained.

With a short time constant, evidence can become very small during a long invisible interval. Its normalization, range of validity and rules for combining old and new evidence are derived in the [analysis of memory without observations](occlusion_memory_analysis.md). The two diagnostics are implemented in the [time-constant analysis](../scripts/analyze_occlusion_timescales.py) and [evidence-floor analysis](../scripts/analyze_occlusion_floor.py).
