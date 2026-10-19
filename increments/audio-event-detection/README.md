# Audio increment · How much of the past is worth remembering?

**Thirty seconds of acoustic history reduces recording-averaged prediction error by 10.24% relative to the current second alone, and by 2.83% relative to five seconds of history.** This first experiment identifies useful long-context information in real environmental audio. It gives the next algorithmic question a concrete target: retain that information with a fixed number of recurrent states.

This is the independently versioned **audio event detection increment** of [Fractional Transport Inverse Modeling](../../README.md). Version **0.1.0** establishes the causal audio pipeline, the history-availability baseline, and its mechanism analysis. The fractional-kernel comparison is the next experiment. The transport model, its inverse problem, and its numerical results remain the repository's original baseline.

[Results and interpretation](reports/first_pilot.md) · [Research progression](docs/research_progression.md) · [Mathematical analysis](docs/mathematical_scope.md) · [Baseline contract](BASELINE.md)

## 1. From hidden dynamics to acoustic memory

A brief sound can be ambiguous in isolation. Its surrounding history helps determine whether it belongs to a persistent background or marks a change. A streaming detector needs both: stable context and a timely response to new events.

FTIM studies how unresolved dynamics enter a reduced model. This increment carries that modeling question into learning: **what temporal structure should a small memory preserve?** The audio implementation is self-contained. It uses real recordings and estimates soft event activity from already observed sound.

The experiment starts with a simple predictor. If longer history helps even a linear readout, there is measurable information for a structured recurrent memory to capture.

## 2. A causal experiment with one changing ingredient

Let $x_t\in\mathbb R^{48}$ be the log-mel feature computed from the current one-second audio bin. For a history length $H$, form a mean of strictly earlier bins:

```math
m_t^{(H)}=\frac{1}{H}\sum_{\ell=1}^{H}x_{t-\ell},
\qquad
\phi_t^{(H)}=
\begin{bmatrix}x_t\\m_t^{(H)}\end{bmatrix},
\qquad
H\in\{1,5,15,30\}.
```

The current-only control sets the history block to zero. Each condition has 96 input slots; the current-only control has 48 varying inputs. For each class, a ridge-regression readout predicts the soft annotation target:

```math
(\widehat w_c,\widehat b_c)
=\arg\min_{w,b}
\left\{
\frac{1}{n_c}\sum_{i\in\mathcal I_c}
\left(w^{\mathsf T}\bar\phi_i+b-\widetilde y_{i,c}\right)^2
+\lambda\lVert w\rVert_2^2
\right\},
\qquad
\widehat p_{t,c}
=\min\{1,\max\{0,\widehat w_c^{\mathsf T}\bar\phi_t+\widehat b_c\}\}.
```

Here $\bar\phi$ is standardized with training-recording statistics, and $\mathcal I_c$ contains available training labels for class $c$. The intercept is unpenalized. Validation recordings select the regularization strength and class thresholds. They also select the short history from 1 or 5 seconds and the long history from 15 or 30 seconds; every fold selects 5 and 30 seconds respectively.

The [MAESTRO Real development set](https://zenodo.org/records/7244360) contains 49 recordings across five environments. The experiment uses the official five recording-level folds and evaluates every recording exactly once. All history conditions use the same 9,899 time points after a common 30-second warm-up. Predictions become available at the end of each one-second input bin.

The primary score gives each recording equal weight:

```math
R_{\mathrm{rec}}
=\frac{1}{49}\sum_{r=1}^{49}
\frac{1}{|\Omega_r|}
\sum_{(t,c)\in\Omega_r}
\left(\widehat p_{r,t,c}-\widetilde y_{r,t,c}\right)^2.
```

$\Omega_r$ contains the retained time bins and the evaluation classes offered for that recording's scene. This is squared error to soft annotator consensus, called Brier in the result files. The scene-masked score and validation-selected thresholds define this experiment's evaluation; the official DCASE leaderboard uses a different scoring contract. See the [protocol](docs/research_protocol.md) and [data contract](docs/data_contract.md).

## 3. Longer context helps, and the pattern matters

| Available information | Recording-averaged Brier ↓ | Class-averaged Brier ↓ | Macro F1 ↑ |
|---|---:|---:|---:|
| Current second | 0.038756 | 0.036637 | 37.05% |
| Current + past 1 s | 0.037353 | 0.035639 | 37.00% |
| Current + past 5 s | 0.035802 | 0.035588 | 37.65% |
| Current + past 15 s | 0.035377 | 0.035754 | 37.65% |
| **Current + past 30 s** | **0.034788** | 0.035640 | **38.54%** |
| Scene-conditioned training mean¹ | 0.029828 | 0.035402 | 36.36% |

¹ A diagnostic using the known scene identity, with means estimated from training labels. It measures the value of background information; it is not an acoustic detector.

![Longer history and paired recording differences](reports/context_pilot/context_pilot.png)

The selected long history improves **34 of 49 recordings**. Its mean paired Brier difference is **−0.00101317**, with a recording-bootstrap interval of **[−0.00191975, −0.00009905]** for these fixed predictions. The three classes shared across all scenes improve by **4.54%**. The pre-specified history screen passes: at least 2% primary improvement, an interval below zero, and no overall deterioration in the shared classes.

The class-averaged Brier rises slightly from the 5-second to the 30-second condition, by about **0.15%**. Scene-level gains are concentrated in cafés/restaurants, grocery stores, and residential areas. These differences point toward a useful design objective: retain stable context while making the response to local changes more selective.

## 4. The next model follows from an error identity

For each recording and available class, write $e_t=\widehat p_t-\widetilde y_t$. Then

```math
\frac{1}{T}\sum_{t=1}^{T}e_t^2
=\bar e^2+\frac{1}{T}\sum_{t=1}^{T}(e_t-\bar e)^2,
\qquad
\bar e=\frac{1}{T}\sum_{t=1}^{T}e_t.
```

Applying the same recording and class weights as the primary score separates the observed 5-to-30-second improvement:

| Error component | Past 5 s | Past 30 s | Share of net improvement |
|---|---:|---:|---:|
| Squared mean prediction error | 0.02109600 | 0.02055868 | **53.03%** |
| Centered temporal error variance | 0.01470563 | 0.01422977 | **46.97%** |

Both components improve. Together with the strong scene-mean reference, this suggests a slow background estimate paired with a faster event residual. The decomposition measures temporal errors within the held-out recordings; estimation variance across training samples is a separate question for the next experiment.

## 5. From a longer buffer to a structured state

A window mean retains a fixed span and then cuts it off. A fractional prior distributes weight smoothly over a range of scales. One target family is

```math
k_\beta(\ell)=(\ell+1)^{-\beta},
\qquad 0\lt\beta\lt1.
```

Over a chosen finite lag range, this kernel can be approximated by exponentially decaying modes. The planned recurrence uses

```math
z_{j,t+1}=\rho_jz_{j,t}+(1-\rho_j)x_t,
\qquad
h_t=\sum_{j=1}^{M}w_jz_{j,t},
\qquad 0\lt\rho_j\lt1.
```

With this convention, the lag coefficient in $h_{t+1}$ is $\sum_jw_j(1-\rho_j)\rho_j^\ell$. The input factor must be included when fitting a target kernel. A fractional family ties the weights to a small number of spectral parameters; a free mixture estimates the weights separately.

For $d$ features, float32 memory states occupy $4Md$ bytes and take $O(Md)$ work per update, independent of elapsed stream length. At $d=48$, 4, 8, and 16 modes require 768, 1,536, and 3,072 bytes of memory state. Frontend buffers and readout storage are additional costs.

The next comparison asks whether a fractional spectral constraint improves **finite-sample estimation at equal persistent-state bytes**. It will include a tuned free mixture, a uniform mixture, a single-scale memory, and a generic smooth spectral prior. The current window experiment establishes the information target; those kernel results are prospective. The [mathematical note](docs/mathematical_scope.md) develops the bias–variance question and a bound transmitting kernel approximation error into prediction risk.

## Reproduce this baseline

Run commands from this increment directory. The recorded environment uses Python 3.14.3; dependency versions are pinned in `requirements.txt`. A CPU is sufficient for this linear pilot.

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Read the [data license and sources](data/README.md), then acquire the official files:

```powershell
python scripts/fetch_data.py
python scripts/download_audio.py
python scripts/fetch_data.py --audio
python scripts/audit_data.py --require-audio
python scripts/extract_features.py
```

The first audit fetches the official folds and class definitions at the recorded commit. Later audits can add `--offline`. Downloaded audio, labels, metadata caches, features, and predictions stay local.

Use a separate output directory to retain the published results:

```powershell
python scripts/run_context_pilot.py --output-dir runs/context_reproduction
python scripts/analyze_context_results.py --predictions runs/context_reproduction/predictions.npz --output runs/context_diagnostics.json
python scripts/capture_manifest.py
```

The synthetic controls can be rerun with `python scripts/run_synthetic_controls.py`; this regenerates `reports/synthetic_controls.json`. They check that the same pipeline detects a known 30-second dependency and rejects an independent-current target. The full data and source contract is in [BASELINE.md](BASELINE.md); numerical evidence is in [metrics](reports/context_pilot/metrics.json), [paired recording differences](reports/context_pilot/paired_record_differences.csv), and [mechanism diagnostics](reports/context_diagnostics.json).

## Sources and scope

MAESTRO Real is provided by the **Machine Listening Group at Tampere University** under its [experimental and non-commercial license](data/LICENSE.MAESTRO.txt). Audio and annotations are obtained from the original provider. The [annotation paper](https://arxiv.org/abs/2302.14572) and [DCASE Task 4B](https://dcase.community/challenge2023/task-sound-event-detection-with-soft-labels) define the data context. One-second consensus labels are constructed from overlapping ten-second annotation windows; precise acoustic onset and offset behavior will be evaluated with separate, known-boundary sequences.

Fractional recurrences and finite-state kernel approximations have established precedents, including [FRAC](https://arxiv.org/abs/2609.36314), [FRACTAL](https://proceedings.mlr.press/v306/li26cx.html), and [LongSpike](https://arxiv.org/abs/2606.12895). This increment focuses on the relationship between structured memory, sample size, background persistence, and event response in a small causal detector.

