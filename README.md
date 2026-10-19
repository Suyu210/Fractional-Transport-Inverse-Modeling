# Fractional Transport and Inverse Modeling

**From nonlocal transport to compact memory for perception.**

The research develops through three connected questions. The reservoir baseline asks how spatially nonlocal transport changes a production response. The audio increment asks which parts of an observed history improve a streaming prediction. The visual increment asks how that history can be retained, transported and read out from a fixed-size state. Together, these studies connect fractional modeling across scales with the design of compact memory for perception.

The complete studies appear below in that order. Each retains its own mathematical model, experimental protocol and numerical results; the audio and visual components remain independently versioned.

## Baseline · Nonlocal transport and inverse modeling

**A Riesz space-fractional model of gas supply from nanopores to a producing well.**

Shale production connects two very different scales: gas stored in nanoporous organic and inorganic material, and rapid flow through natural and hydraulic fractures. FTIM represents that connection with four coupled continua, combines the relevant storage and transport mechanisms, and estimates spatial fractional orders from the production response.

This repository accompanies *Nonlocal Transport in Shale Gas Reservoirs: A Riesz Fractional Quadruple-Continuum Approach*. The main model, parameter tables, and results below follow the manuscript's spatial-fractional Barnett case. The study brings together **multiphysics modeling, conservative nonlocal discretization, stiff integration, and inverse parameter estimation**.

### From stored gas to a production curve

Kerogen stores free and adsorbed gas. The inorganic matrix and natural fractures carry that gas toward the hydraulic-fracture system and the well. These are overlapping continua with separate states and paired mass exchange:

```mermaid
flowchart LR
    K["Kerogen: storage, desorption, diffusion"] <-->|exchange| M["Inorganic matrix"]
    M <-->|exchange| N["Natural fractures"]
    N <-->|exchange| H["Hydraulic fractures"]
    H --> W["Well production"]
```

For molar densities $\mathbf m=(m_{ke},m_{ma},m_{nf},m_{hf})^T$, pressure is $p_i=ZRTm_i$. The four balances share the structure

```math
\frac{\partial\mathbf M(\mathbf m)}{\partial t}
=\mathcal T_{\mathbf s}(\mathbf m)+E\mathbf T(\mathbf m)-\mathbf q_w(\mathbf m),
\qquad \mathbf1^TE=0.
```

The nonlinear inventory $\mathbf M$ includes pressure-dependent pore volume and Langmuir adsorption. Within-continuum transport combines Knudsen diffusion, pressure-driven flow, surface diffusion, slip, and stress sensitivity. The incidence matrix $E$ pairs each exchange loss with the corresponding gain. Under the closed outer boundary, summing the balances leaves only well extraction.

This organization connects the physical terms to a single observation map, $q(t)=\mathcal H(\mathbf m(t))$: simulated gas production at the well. [Physical model components](docs/model_components.md) gives the complete closures and units.

### Spatial order connects local and nonlocal transport

Riesz operators add symmetric spatial coupling to selected transport terms. Their order $s$ lies between 1 and 2; at $s=2$, the model recovers classical second-order transport. The manuscript compares three configurations:

| Model | Matrix Knudsen diffusion | Natural-fracture pressure | Matrix pressure |
|---|---|---|---|
| Integer-order | Local | Local | Local |
| Diffusion-fractional | Riesz | Riesz | Local |
| Diffusion-and-pressure-fractional | Riesz | Riesz | Riesz |

Hydraulic-fracture transport, surface diffusion, and time derivatives retain their integer-order forms. A common reference length $L_r=\sqrt{L_xL_y}$ gives dimensionally consistent fractional coefficients:

```math
D_{K,i}^{(s_i)}=D_{K,i}L_r^{s_i-2},
\qquad
D_{K,i}=\frac{16}{3}\phi_i^{1/3}
\left(\frac{k_{i,0}RT}{\pi M_g}\right)^{1/2}.
```

This is the Knudsen convention in manuscript Eqs. (13)–(14). The [formulation](docs/02_formulation.md) connects it to the four inventory equations and the three model variants.

### A conservative route from equations to inference

The spatial discretization uses reflected Grünwald operators with zero row sums. For a variable transport coefficient, the fractional gradient is reconstructed on cell faces and assembled through a discrete divergence:

```math
R_s\mathbf1=0,\qquad
G_s=B^+R_s,\qquad
\mathcal L_s^h(u;A)=B\,\mathrm{diag}(A_f)\,G_su.
```

Here $B$ is the face-to-cell divergence, $B^+$ its Moore–Penrose pseudoinverse, and $A_f$ the face-averaged coefficient. Keeping the coefficient inside the flux preserves the conservative structure as pressure and material properties change.

The resulting stiff system is advanced by variable-order implicit **BDF**, using logarithmic density coordinates. A bounded **trust-region reflective least-squares** procedure fits the production residuals:

```math
\min_{\boldsymbol\theta_{\min}\leq\boldsymbol\theta\leq\boldsymbol\theta_{\max}}
\frac12\sum_{r=1}^{N}
\left[q(t_r;\boldsymbol\theta)-q_r^{obs}\right]^2.
```

The manuscript first calibrates natural-fracture permeability, porosity, and the well-index factor under integer-order conditions. Both fractional models share the calibrated permeability and porosity, then estimate their three spatial orders and well-index factor using multiple starts. [Numerical methods](docs/03_methods.md) explains the discretization and solver; [evaluation](docs/04_evaluation.md) defines the calibration and metrics.

### Barnett case: improved history matching

The case uses a **550 m × 145 m × 90 m** reservoir, initial pressure **20.34 MPa**, bottomhole pressure **3.69 MPa**, and temperature **352 K**. Figure 2 covers the first **800 days**, with 17 digitized production observations.

![Barnett production history match for the three manuscript models](reports/figures/paper_history_match.png)

*Curves are redrawn from the saved Figure 2 reproduction using the rounded manuscript parameters. The table below retains the values reported in manuscript Table 3.*

| Model | SSE | RMSE, $10^5~\mathrm{m}^3/\mathrm{day}$ | $R^2$ | AIC |
|---|---:|---:|---:|---:|
| Integer-order | 0.60601 | 0.18881 | 0.89839 | −50.67933 |
| Diffusion-fractional | **0.30106** | **0.13308** | **0.94952** | **−56.57206** |
| Diffusion-and-pressure-fractional | **0.30106** | **0.13308** | **0.94952** | −56.57205 |

For the manuscript's calibrated comparison, the diffusion-fractional model reduces SSE by **50.32%** and RMSE by **29.52%**, while increasing $R^2$ from **0.89839 to 0.94952**. The paper reports an AIC reduction of about **5.89**.

The fitted spatial orders show how the two formulations distribute nonlocal transport across the continua:

| Model | Kerogen order | Matrix order | Natural-fracture order |
|---|---:|---:|---:|
| Diffusion-fractional | 1.5215 | 1.9645 | 1.9413 |
| Diffusion-and-pressure-fractional | 1.7749 | 1.9954 | 1.1667 |

Both fractional configurations describe the production decline with essentially the same aggregate fit. The diffusion-fractional configuration therefore provides the more focused placement of nonlocal terms for this case: matrix diffusion and natural-fracture pressure transmission. The reported comparison includes the jointly calibrated orders and well-index factors.

[Manuscript results](reports/README.md) presents the complete parameter table, interpretation, and reproduction details. Reported table values and fresh calculations from rounded parameters are identified separately, so the manuscript's numerical record remains consistent.

### Reproduce the paper case

From the repository root, using Python 3.10 or newer:

```sh
python -m pip install -e ".[test]"
python -m pytest -q
python experiments/render_paper_results.py
python experiments/reproduce_paper.py
```

The plotting command regenerates the overview from saved curves. The reproduction command solves all three models from the manuscript parameter configuration, using its stated two-day maximum BDF step, and saves predictions and comparisons in ignored **outputs/**. It repeats the forward calculation from saved parameters. [The run guide](experiments/README.md) also describes the five-day setting used by the archived Figure 2 reconstruction.

### Explore the model and supporting studies

| Read | Contents |
|---|---|
| [Problem](docs/01_problem.md) | Multiscale storage, transport, and the production inverse problem |
| [Formulation](docs/02_formulation.md) · [physical closures](docs/model_components.md) | Four inventories, Riesz operators, exchange, stress effects, adsorption, and the well |
| [Methods](docs/03_methods.md) · [evaluation](docs/04_evaluation.md) | Conservative assembly, BDF, bounded fitting, and paper metrics |
| [Paper results](reports/README.md) | Manuscript Tables 2–3 and Figure 2 reproduction |
| [Additional studies](reports/additional_studies.md) · [complete index](reports/coverage.md) | Parameter controls, temporal memory, grid sensitivity, spatial observations, and local models |
| [Research questions](docs/research_questions.md) | Mathematical extensions and proposed measurement designs |
| [Data](data/README.md) · [sources](docs/provenance.md) | Input provenance and model attribution |
| [Numerical verification](reports/numerical_verification.md) | Tests, rerun calculations, and reproducibility records |

The additional studies retain the wider project's results under their own configurations. Temporal Caputo models, alternate constitutive conventions, and independent-grid synthetic experiments belong to that supporting research; the accompanying manuscript develops the spatial Riesz history-matching study presented above.

The reservoir study gives nonlocal interactions an explicit mathematical form and carries that structure through discretization and parameter estimation. The learning increments bring the same modeling discipline to temporal information: identify what matters in the past, choose a compact representation, and test what the imposed structure contributes. Environmental audio provides the first empirical step by measuring the predictive value of longer causal history.

The audio reproduction commands below run from `increments/audio-event-detection/`.

## Audio increment · How much of the past is worth remembering?

**Thirty seconds of acoustic history reduces recording-averaged prediction error by 10.24% relative to the current second alone, and by 2.83% relative to five seconds of history.** This first experiment identifies useful long-context information in real environmental audio. It gives the next algorithmic question a concrete target: retain that information with a fixed number of recurrent states.

This is the independently versioned **audio event detection increment** of [Fractional Transport Inverse Modeling](README.md). Version **0.1.1** establishes the causal audio pipeline, the history-availability baseline, and its mechanism analysis. The fractional-kernel comparison is the next experiment. The transport model, its inverse problem, and its numerical results remain the repository's original baseline.

[Results and interpretation](increments/audio-event-detection/reports/first_pilot.md) · [Research progression](increments/audio-event-detection/docs/research_progression.md) · [Mathematical analysis](increments/audio-event-detection/docs/mathematical_scope.md) · [Baseline contract](increments/audio-event-detection/BASELINE.md)

### 1. From hidden dynamics to acoustic memory

A brief sound can be ambiguous in isolation. Its surrounding history helps determine whether it belongs to a persistent background or marks a change. A streaming detector needs both: stable context and a timely response to new events.

FTIM studies how unresolved dynamics enter a reduced model. This increment carries that modeling question into learning: **what temporal structure should a small memory preserve?** The audio implementation is self-contained. It uses real recordings and estimates soft event activity from already observed sound.

The experiment starts with a simple predictor. If longer history helps even a linear readout, there is measurable information for a structured recurrent memory to capture.

### 2. A causal experiment with one changing ingredient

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

$\Omega_r$ contains the retained time bins and the evaluation classes offered for that recording's scene. This is squared error to soft annotator consensus, called Brier in the result files. The scene-masked score and validation-selected thresholds define this experiment's evaluation; the official DCASE leaderboard uses a different scoring contract. See the [protocol](increments/audio-event-detection/docs/research_protocol.md) and [data contract](increments/audio-event-detection/docs/data_contract.md).

### 3. Longer context helps, and the pattern matters

| Available information | Recording-averaged Brier ↓ | Class-averaged Brier ↓ | Macro F1 ↑ |
|---|---:|---:|---:|
| Current second | 0.038756 | 0.036637 | 37.05% |
| Current + past 1 s | 0.037353 | 0.035639 | 37.00% |
| Current + past 5 s | 0.035802 | 0.035588 | 37.65% |
| Current + past 15 s | 0.035377 | 0.035754 | 37.65% |
| **Current + past 30 s** | **0.034788** | 0.035640 | **38.54%** |
| Scene-conditioned training mean¹ | 0.029828 | 0.035402 | 36.36% |

¹ A diagnostic using the known scene identity, with means estimated from training labels. It measures the value of background information; it is not an acoustic detector.

![Longer history and paired recording differences](increments/audio-event-detection/reports/context_pilot/context_pilot.png)

The selected long history improves **34 of 49 recordings**. Its mean paired Brier difference is **−0.00101317**, with a recording-bootstrap interval of **[−0.00191975, −0.00009905]** for these fixed predictions. The three classes shared across all scenes improve by **4.54%**. The pre-specified history screen passes: at least 2% primary improvement, an interval below zero, and no overall deterioration in the shared classes.

The class-averaged Brier rises slightly from the 5-second to the 30-second condition, by about **0.15%**. Scene-level gains are concentrated in cafés/restaurants, grocery stores, and residential areas. These differences point toward a useful design objective: retain stable context while making the response to local changes more selective.

### 4. The next model follows from an error identity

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

### 5. From a longer buffer to a structured state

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

The next comparison asks whether a fractional spectral constraint improves **finite-sample estimation at equal persistent-state bytes**. It will include a tuned free mixture, a uniform mixture, a single-scale memory, and a generic smooth spectral prior. The current window experiment establishes the information target; those kernel results are prospective. The [mathematical note](increments/audio-event-detection/docs/mathematical_scope.md) develops the bias–variance question and a bound transmitting kernel approximation error into prediction risk.

### Reproduce this baseline

Run commands from this increment directory. The recorded environment uses Python 3.14.3; dependency versions are pinned in `requirements.txt`. A CPU is sufficient for this linear pilot.

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Read the [data license and sources](increments/audio-event-detection/data/README.md), then acquire the official files:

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

The synthetic controls can be rerun with `python scripts/run_synthetic_controls.py`; this regenerates `reports/synthetic_controls.json`. They check that the same pipeline detects a known 30-second dependency and rejects an independent-current target. The full data and source contract is in [BASELINE.md](increments/audio-event-detection/BASELINE.md); numerical evidence is in [metrics](increments/audio-event-detection/reports/context_pilot/metrics.json), [paired recording differences](increments/audio-event-detection/reports/context_pilot/paired_record_differences.csv), and [mechanism diagnostics](increments/audio-event-detection/reports/context_diagnostics.json).

### Sources and scope

MAESTRO Real is provided by the **Machine Listening Group at Tampere University** under its [experimental and non-commercial license](increments/audio-event-detection/data/LICENSE.MAESTRO.txt). Audio and annotations are obtained from the original provider. The [annotation paper](https://arxiv.org/abs/2302.14572) and [DCASE Task 4B](https://dcase.community/challenge2023/task-sound-event-detection-with-soft-labels) define the data context. One-second consensus labels are constructed from overlapping ten-second annotation windows; precise acoustic onset and offset behavior will be evaluated with separate, known-boundary sequences.

Fractional recurrences and finite-state kernel approximations have established precedents, including [FRAC](https://arxiv.org/abs/2609.36314), [FRACTAL](https://proceedings.mlr.press/v306/li26cx.html), and [LongSpike](https://arxiv.org/abs/2606.12895). This increment focuses on the relationship between structured memory, sample size, background persistence, and event response in a small causal detector.

The audio results establish a useful information target: longer observed history improves prediction, and the error decomposition shows improvements in both squared mean prediction error and temporal error variance. The visual study makes the representation question concrete. Remembered features must move with the scene and remain accessible while observations disappear, allowing spatial transport, temporal weighting and numerical normalization to be examined within one finite-state model.

## Visual world memory: carry the scene beyond the last observation

**Can a small world model keep predicting when its camera can no longer see?**

This FTIM research increment combines spatial transport with a finite approximation to fractional history. A learned writer places visual evidence into moving memory maps; four temporal modes retain it across time scales; a decoder predicts the next view from that state and the known camera action. The model uses **22,619 parameters and 972 KiB of recurrent state**, with fixed state size and work per update as the observation history grows.

The experiments build one argument: align the memory with motion, test it beyond the interruptions seen in training, and use the resulting successes and near-ties to understand what temporal structure contributes.

- **Geometry makes memory useful.** Camera compensation reduces fractional-memory prediction error by 48.3% in the motion-alignment comparison.
- **A fixed spectrum carries useful information through long occlusion.** After training on gaps of at most four frames, the model predicts through a 32-frame gap with error 0.31% above a learned mixture and 0.75% below uniform mixing.
- **The next improvement follows from the mathematics.** The normalized state explains why similar historical contents produce similar predictions, while small evidence values reveal a concrete route to more stable memory.

[Reproduce](increments/visual-world-memory/REPRODUCING.md) · [Mathematical analysis](increments/visual-world-memory/docs/occlusion_memory_analysis.md) · [Interactive demonstration](increments/visual-world-memory/reports/occlusion/demo.html) · [Component baseline](increments/visual-world-memory/BASELINE.md)

![Short-gap training, long-gap prediction](increments/visual-world-memory/reports/occlusion/assets/error_by_gap.png)

### Carry the remembered scene to the right place

A camera sees a 24 by 24 crop of a 48 by 48 moving world. Three MNIST digits can leave the view while continuing to move. Keeping the last image predicts the wrong location; storing a static map ignores object motion. The model therefore maintains nine candidate velocity maps and transports each by the candidate object velocity minus the camera action.

The learned writer uses the current image and memory summary to assign visible information to these hypotheses. It never receives the true object velocities or positions. Spatial transport supplies a geometric structure; temporal memory determines which observed contents remain available within it.

![Remembered content after observations stop](increments/visual-world-memory/reports/assets/prediction_contact_sheet.png)

### A fixed-size state for a power-law history

For temporal mode $j$ and velocity hypothesis $v$, let $Z_{j,v,t}$ store feature numerators and $E_{j,v,t}$ store nonnegative evidence. The writer produces a feature $f_t$ and assignment $q_{v,t}$; the camera action is $a_t$. Superscripts $-$ and $+$ denote states before and after writing the current image. With write gain $g_j$, the recurrence is

~~~math
\begin{aligned}
Z^+_{j,v,t}&=Z^-_{j,v,t}+g_jq_{v,t}f_t,\\
E^+_{j,v,t}&=E^-_{j,v,t}+g_jq_{v,t},\\
Z^-_{j,v,t+1}&=\rho_j\mathcal T_{v-a_t}Z^+_{j,v,t},\\
E^-_{j,v,t+1}&=\rho_j\mathcal T_{v-a_t}E^+_{j,v,t}.
\end{aligned}
~~~

The transport operator $\mathcal T$ shifts the maps on the periodic grid, and $0\lt\rho_j\lt1$ sets each mode's decay. During occlusion, the write increments vanish. The decoder receives a normalized mixture of features together with bounded evidence confidence.

The temporal prior approximates a regularized fractional kernel:

~~~math
k_\alpha(\ell)=(1+\ell)^{\alpha-1}
\approx\sum_{j=1}^{4}c_j\rho_j^\ell,
\qquad \alpha=\tfrac12,
\qquad c_j\geq0,
\qquad \sum_jc_j=1.
~~~

Here $\ell$ is observation age and $c_j$ is a coefficient of the kernel normalized at age zero. To connect this shape to the stored state, let $w_j$ be the nonnegative readout weights, with $\sum_jw_j=1$. The actual injection kernel and its normalized coefficients are

~~~math
K(\ell)=\sum_j w_jg_j\rho_j^\ell,
\qquad
c_j=\frac{w_jg_j}{\sum_iw_ig_i},
\qquad
\frac{K(\ell)}{K(0)}=\sum_jc_j\rho_j^\ell.
~~~

The motion-alignment experiment uses $g_j=1-\rho_j$ and fits readout weights that account for this write gain. The controlled occlusion experiment uses $g_j=1$, giving $w_j=c_j$ and unit gain at age zero. This makes kernel shape the controlled variable while retaining both experiments' original numerical definitions. The persistent reference uses visible-region replacement without decay, a separate update from the decaying-mode recurrence above.

The [memory analysis](increments/visual-world-memory/docs/memory_dynamics.md) proves boundedness under nonnegative writes and positive transport, then propagates finite-horizon kernel approximation error into representation error for a prescribed write path. Four recurrent modes replace a growing observation history with a constant-sized state.

### Establish the role of geometry and time scales

The motion-alignment comparison observes 24 frames and predicts 48 future views from memory and camera actions. Training supervises a 12-frame rollout. There are 384 training episodes, 48 validation episodes and 96 test episodes, with distinct MNIST identities and episode seeds across splits. Six methods share the same examples and two training seeds.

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

**The prescribed spectrum already matched the learned spectrum.** The equal-capacity fractional/free pair differed by about 0.02% in weighted error. That near-tie focuses the kernel comparison: what part of the behavior requires power-law weighting, and what part comes from having several time scales?

![Error across the 48-frame prediction](increments/visual-world-memory/reports/assets/error_by_horizon.png)

The world has an exact 48-frame return period because velocities and positions are integer-valued on a periodic grid. The camera need not return to the same location. The late-horizon error decrease therefore exposes a transport consistency test as well as a memory test. The occlusion comparison below ends all scored sequences before the first complete world return.

### Test the temporal prior beyond the training gap

The alignment result establishes the spatial mechanism. The near-tie between fractional and free mixtures then motivates a sharper temporal question: **what does a prescribed power-law spectrum contribute when short interruptions in training become long occlusions at test time?**

Three controls make the question concrete. Uniform mixing separates fractional weighting from generic multi-scale memory. A state-matched single-scale model separates temporal structure from recurrent bytes. Unit writes equalize the instantaneous contribution, and scoring before the world's first complete return isolates retention from that periodic event.

| Design choice | Motion-alignment comparison | Occlusion comparison |
|---|---|---|
| Observed prefix | 24 frames | 12 frames |
| Training prediction | 12-frame open-loop rollout | Gaps of 1, 2 and 4 frames, followed by recovery |
| Test prediction | 48-frame open-loop rollout | Gaps of 4, 8, 16 and 32 frames, with four recovery predictions |
| Write gain | Mode-dependent | Unit gain; effective kernels normalized at age zero |
| Single-scale control | Fixed eight-frame time constant | Short-validation selection; compact and state-matched models |
| Replication | Two seeds, 96 test episodes | Five seeds, 128 test episodes |
| Spatial return | Included in long rollout | All scored frames before frame 48 |

The occlusion comparison uses 512 training episodes and 64 validation episodes. Every recovery image is predicted before that image enters the model. The longest training gap has four hidden frames; the first recovery prediction is also supervised after a fifth transition without a new image. The 32-frame test therefore extends the training gap eightfold.

Time constants and checkpoints are selected using four-frame validation alone. Long-gap test results do not select a model. The two experimental configurations retain their own data, losses and runners so each reported score can be reproduced under its original protocol.

#### Compare temporal kernels at a fixed state budget

The four multi-scale methods share the same four poles, nine velocity hypotheses, writer, decoder, feature channels and 972 KiB state. Each observation writes the same feature/evidence increment to every mode. Their effective kernels satisfy

~~~math
k(0)=1,
\qquad
k(\ell)=\sum_{j=1}^{4}c_j\rho_j^\ell,
\qquad c_j\geq0,
\qquad \sum_jc_j=1.
~~~

The fractional weights fit $(1+\ell)^{-1/2}$ and are fixed. Uniform mixing gives each mode one quarter of the initial mass. The two free mixtures learn positive weights from the fractional and uniform initializations.

The single-scale reference uses 243 KiB. Its matched-state counterpart uses 11 feature channels instead of two, bringing state to 972 KiB and parameters to 57,836. This explicitly matches recurrent bytes, while the larger writer and decoder remain part of the reported cost.

A separate tuning seed selects each single-scale time constant from 2, 8, 32 and 128 frames. Both short-validation selections are two frames.

### Long-occlusion prediction remains useful

The formal comparison contains 30 trained models. The primary metric is foreground-weighted MSE over the last four hidden frames of the 32-frame gap, averaged over the same 128 episodes and five training seeds.

| Memory | Gap 4 | Gap 8 | Gap 16 | **Gap 32** | Seed SD at gap 32 |
|---|---:|---:|---:|---:|---:|
| Fixed fractional | 0.010495 | 0.020368 | 0.023381 | **0.025588** | 0.000225 |
| Free, fractional start | 0.010328 | 0.020258 | 0.023350 | 0.025508 | 0.000218 |
| Fixed uniform | 0.010585 | 0.020461 | 0.023452 | 0.025780 | 0.000336 |
| Free, uniform start | 0.010461 | 0.020347 | 0.023408 | 0.025719 | 0.000263 |
| Single scale, 243 KiB | 0.009407 | 0.019612 | 0.025192 | 0.034786 | 0.000330 |
| Single scale, 972 KiB | 0.010484 | 0.020406 | 0.025313 | 0.034926 | 0.000241 |

![Prediction error as occlusion length increases](increments/visual-world-memory/reports/occlusion/assets/error_by_gap.png)

The fractional model's primary error is **33.7% below a zero-image prediction** and **44.5% below repeating the last observation**. Transported memory preserves useful scene information through the long gap.

Within the multi-scale controls, fractional weighting improves on uniform mixing by **0.75%**, with lower error in three of five paired training seeds. Its error is **0.31% above** the free mixture initialized from fractional weights. All four multi-scale means fall within a range of about 1.1%.

This is a useful positive result for a prescribed temporal prior: the fixed spectrum reaches essentially the same operating accuracy as the learned alternatives. It also narrows the role of power-law weighting in this fixed-motion scene; the larger single-scale gap requires its own explanation.

### Separate remembered objects from unseen scene content

A complete scene can contain objects the model never observed clearly. An additional metric scores only foreground from objects that contributed at least half their sprite intensity in at least two prefix frames. These masks are used for evaluation only.

| Memory | Known-object foreground MSE, late occlusion | First reappearance weighted MSE | Weighted MSE after three new images |
|---|---:|---:|---:|
| Fixed fractional | 0.071770 | 0.025633 | 0.006806 |
| Free, fractional start | 0.070353 | 0.025518 | 0.006776 |
| Fixed uniform | 0.074220 | 0.025821 | 0.006535 |
| Free, uniform start | 0.073768 | 0.025716 | 0.006425 |
| Single scale, 243 KiB | 0.215062 | 0.036525 | 0.006895 |
| Single scale, 972 KiB | 0.218308 | 0.036417 | 0.007563 |

The fractional kernel improves known-object foreground error by about **3.3%** relative to uniform mixing. After new observations arrive, the uniform-initialized free mixture has the lowest mean error. Retention and adaptation therefore provide distinct optimization targets.

Known-object foreground exists in 39.65% of the primary interval's frames. Frames without such foreground are omitted from that conditional metric and remain in the full-scene metric. The demonstration displays each episode's known-object count.

### Use the single-scale gap to improve the representation

A two-frame time constant gives

~~~math
\rho^{32}=\exp(-32/2)\approx1.13\times10^{-7}.
~~~

The original implementation divides by evidence clamped below at $10^{-6}$. Once evidence falls under that floor, the feature numerator keeps decaying while the denominator stops. In an ideal single-mode ratio, their common decay would cancel.

A frozen-checkpoint diagnostic changes only the two denominator floors to $10^{-12}$:

| Single-scale reference | Formal result | Lower-floor diagnostic | Reduction in its own error |
|---|---:|---:|---:|
| 243 KiB | 0.034786 | 0.027953 | 19.64% |
| 972 KiB | 0.034926 | 0.028348 | 18.83% |

This removes **74.3% and 70.4% of the original absolute gaps** to fractional memory. The fractional result remains 8.46% and 9.74% lower than these diagnostic scores, respectively. The full original gaps are therefore a mixture of temporal and numerical effects.

A second diagnostic evaluates all eight already-trained tuning candidates on long gaps. These use one tuning seed, separately from the formal five-seed comparison. At 243 KiB, a 32-frame time constant scores 0.025620; at 972 KiB, a 128-frame time constant scores 0.025788. Both approach multi-scale accuracy. These long-gap diagnostic scores explain time-scale sensitivity; the formal comparison retains its short-validation selections.

![Time-scale and normalization-floor diagnostics](increments/visual-world-memory/reports/occlusion/assets/mechanism_diagnostics.png)

The productive conclusion is specific: short validation favors rapid forgetting, while a prescribed multi-scale prior includes slow traces in advance. Stable evidence normalization is needed to determine how much of that benefit truly comes from the shape of the memory kernel.

### Why different kernels can make similar predictions

Fix the state at occlusion onset and follow one transported path within one velocity hypothesis. Let $z_j,e_j$ be its initial feature numerator and positive evidence. After $h$ transitions with no new writes,

~~~math
R_h
=\frac{\sum_jw_j\rho_j^h z_j}{\sum_jw_j\rho_j^h e_j}
=\sum_j\pi_j(h)r_j,
\qquad
r_j=\frac{z_j}{e_j},
\qquad
\pi_j(h)=\frac{w_je_j\rho_j^h}{\sum_i w_ie_i\rho_i^h}.
~~~

The normalized feature is a convex combination of the mode contents. Its local weight sensitivity is

~~~math
\frac{\partial R_h}{\partial\log w_j}
=\pi_j(h)(r_j-R_h).
~~~

When modes retain similar contents, changing their weights has little effect on the normalized feature. Greater differences between recent and older contents give the kernel a stronger role. The decoder also sees evidence confidence, so cancellation of the normalized feature alone does not imply identical image predictions.

The [mathematical analysis](increments/visual-world-memory/docs/occlusion_memory_analysis.md) derives the finite-time convergence toward slow-mode contents and the interval before the evidence floor intervenes. It then describes recovery as an explicit convex combination of old content and the new observation.

### The mathematical route to stronger memory

For the integer-shift transport used here, which permutes grid cells, the proposed numerical state is normalized content and log evidence:

~~~math
R_j=Z_j/E_j,
\qquad L_j=\log E_j,
\qquad
R_j^{\mathrm{next}}=\mathcal T R_j,
\qquad
L_j^{\mathrm{next}}=\mathcal T L_j+\log\rho_j.
~~~

Stable log-sum-exp operations can combine evidence without first materializing tiny absolute values. This uses the same number of state channels and is algebraically equivalent to the ideal ratio on positive support. Zero support requires explicit handling. **This formulation is derived but has not yet been implemented or measured.**

This representation gives the research a focused continuation:

1. Implement the stable representation and measure its latency at the same state budget.
2. Introduce motion changes, contradictory visible histories and repeated occlusions so that mode contents differ.
3. Compare fixed fractional weights, a learned fractional order and fully free weights under the same short training budget.
4. Evaluate retention, recovery and cross-duration generalization separately.

### Measured cost and reproducibility

In the motion-alignment experiment, the fractional model has 22,619 parameters and 972 KiB of FP32 feature/evidence state per sequence. Peak allocated training memory was 332.7 MiB on an RTX 4060 Laptop. A separate batch-one streaming benchmark, with images already on the device, measured 3.82 ms GPU P95 and 3.02 ms CPU single-thread P95. Timing included observation assimilation, transport and readout.

The 12 training/validation runs took 688.6 seconds in total. These resource measurements establish the scale of the prototype and make repeated controlled experiments practical on a laptop.

In the occlusion comparison, fractional memory's mean training-plus-validation time was 34.5 seconds per seed, peak allocated GPU memory 186.6 MiB, and the median across five update-P95 measurements 2.87 ms. All 30 formal training/validation runs took 18.7 minutes. These timings exclude data preparation, held-out evaluation, tuning and diagnostics.

Update timing uses 20 warm-ups and 100 synchronized batch-one synthetic updates, including assimilation, transport and readout. Fixed uniform mixing has the same training-memory footprint as fractional mixing; avoiding gradients through mixture weights is a benefit shared by fixed kernels.

#### Inspect the evidence

| Material | What it contains |
|---|---|
| [Memory dynamics](increments/visual-world-memory/docs/memory_dynamics.md) and [normalized memory analysis](increments/visual-world-memory/docs/occlusion_memory_analysis.md) | Boundedness, kernel approximation, mixture sensitivity, slow-mode convergence, recovery and the log-evidence proposal |
| [Motion protocol](increments/visual-world-memory/docs/protocol.md) and [occlusion protocol](increments/visual-world-memory/docs/occlusion_protocol.md) | Exact task definitions, controls, splits, selection rules and scoring |
| [Motion report](increments/visual-world-memory/reports/first_pilot.md) and [occlusion report](increments/visual-world-memory/reports/occlusion/report.md) | Detailed experimental accounts, including all resource measurements |
| [Motion results](increments/visual-world-memory/reports/results.json) and [occlusion results](increments/visual-world-memory/reports/occlusion/results_summary.json) | All formal method/seed records, paired comparisons, resources and diagnostics |
| [Selection histories](increments/visual-world-memory/reports/evidence/README.md) | All 50 training/tuning histories and the configurations behind checkpoint selection |
| [Motion demonstration](increments/visual-world-memory/reports/demo.html) and [occlusion/recovery demonstration](increments/visual-world-memory/reports/occlusion/demo.html) | Frame-by-frame comparison of four fixed held-out episodes in each experiment |

Download the repository and open the HTML demonstrations locally; they work offline. GitHub's file viewer displays their source. Static plots and the [motion animation](increments/visual-world-memory/reports/assets/comparison.gif) are directly viewable here.

[REPRODUCING.md](increments/visual-world-memory/REPRODUCING.md) provides one environment and the commands for data acquisition, both experimental configurations, checkpoint replay and diagnostics. MNIST archives, checkpoints and complete prediction arrays are regenerated locally; [data provenance](increments/visual-world-memory/data/README.md) records attribution and splits. Reports, numerical summaries and visual examples are included.

**Component version: 0.2.3.** This is one visual-memory research component with one [baseline](increments/visual-world-memory/BASELINE.md) and one [change record](increments/visual-world-memory/CHANGELOG.md). The audio increment has its own baseline. FTIM's transport solvers, inverse-modeling results and original entrypoints remain the parent research baseline.
