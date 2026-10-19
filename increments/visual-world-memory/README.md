# Visual world memory: carry the scene beyond the last observation

**A moving camera loses sight of an object. What should a small world model keep, where should it keep it, and how long should that information remain useful?**

This independent FTIM increment studies those three questions through **spatial transport, finite temporal memory and evidence-normalized prediction**. It moves from a first motion-memory experiment to a stricter short-training/long-occlusion test, then uses the results to identify a concrete numerical and mathematical improvement.

The current model predicts a controlled moving-digit world from partial images and known camera actions. Four temporal modes approximate a fractional power-law history using **972 KiB of recurrent state and 22,619 learned parameters**. State size and work per update remain fixed as the observation history grows.

[First increment: align and remember](studies/01-motion-memory/README.md) · [Second increment: predict through long occlusion](studies/02-long-occlusion/README.md) · [Reproduce](REPRODUCING.md) · [Version boundary](BASELINE.md)

![Short-gap training, long-gap prediction](reports/occlusion/assets/error_by_gap.png)

## The research progression

| Study | Question added | What the experiment established | What it changed next |
|---|---|---|---|
| **v0.1 — Motion-aligned memory** | Can a compact transported memory predict views after observations stop? | Camera compensation reduced fractional-memory error by **48.3%**. Fixed fractional and learned four-mode mixtures were nearly tied. | Separate the effect of memory shape from spatial alignment, capacity and write gain. |
| **v0.2 — Short training, long occlusion** | Does a prescribed long-memory structure transfer beyond the training gap? | Training gaps of **1, 2 and 4 frames** supported **32-frame** test occlusions. Fractional error was **0.75% below uniform mixing** and **0.31% above a learned mixture**. | Examine why substantially different kernels produce similar predictions. |
| **v0.2 — Mechanism diagnostics** | Which differences come from temporal structure and which come from numerical representation? | Lowering the inference normalization floor removed **70–74% of the original absolute single-scale gap**. Longer single-scale time constants also approached multi-scale accuracy in a separate one-seed diagnostic. | Derive a stable content/log-evidence representation, then test histories whose contents actually disagree. |

These are separate experiments with separate protocols, results and reproduction paths. The first study remains executable. The second adds a new model and runner rather than changing the original experiment.

## A finite memory of transported evidence

For a candidate object velocity $v$ and camera displacement $a_t$, memory moves by $v-a_t$. Each temporal mode stores a feature numerator $Z_{j,v}$ and observation evidence $E_{j,v}$. With no new image, both follow the same transport and decay:

~~~math
Z_{j,v,t+1}=\rho_j\mathcal T_{v-a_t}Z_{j,v,t},
\qquad
E_{j,v,t+1}=\rho_j\mathcal T_{v-a_t}E_{j,v,t}.
~~~

The second study fits a regularized fractional kernel using four positive modes with unit gain at age zero:

~~~math
k_\alpha(\ell)=(1+\ell)^{\alpha-1}
\approx\sum_{j=1}^{4}c_j\rho_j^\ell,
\qquad \alpha=\tfrac12,
\qquad c_j\geq0,
\qquad \sum_jc_j=1.
~~~

The central result of the analysis is that **memory shape matters through differences between historical contents**. Along one transported path, with positive evidence and a fixed starting state,

~~~math
R_h=\sum_j\pi_j(h)r_j,
\qquad
\pi_j(h)=\frac{c_j e_j\rho_j^h}{\sum_i c_i e_i\rho_i^h},
\qquad
\frac{\partial R_h}{\partial\log c_j}
=\pi_j(h)(r_j-R_h).
~~~

Here $r_j$ is a mode's normalized content at the start of occlusion. When all modes contain the same information, their common decay cancels in the ideal normalized feature. When recent and old observations disagree, kernel weights select among different historical summaries. Evidence strength also controls confidence and how strongly a new observation replaces old information.

This gives the next experiment a precise target: **stable numerical memory followed by controlled changes in motion, conflicting observations and repeated occlusion**. The [full derivation](docs/occlusion_memory_analysis.md) includes boundedness, a finite-time slow-mode bound, the normalization floor's validity interval and an algebraically equivalent log-evidence update. The log-evidence version is a proposed next increment; the current measured results use the existing implementation.

## What the current evidence supports

The formal v0.2 comparison uses six methods, five training seeds and the same 128 held-out episodes. Its primary score is foreground-weighted MSE over the last four hidden frames of a 32-frame occlusion.

| Memory | Primary error | State per sequence |
|---|---:|---:|
| Fixed fractional | **0.025588** | 972 KiB |
| Free mixture, fractional initialization | 0.025508 | 972 KiB |
| Fixed uniform mixture | 0.025780 | 972 KiB |
| Free mixture, uniform initialization | 0.025719 | 972 KiB |
| Single scale, short-validation selection | 0.034786 | 243 KiB |
| Single scale, matched state capacity | 0.034926 | 972 KiB |

**A prescribed fractional spectrum is an effective compact prior:** it reaches learned-mixture accuracy without learning the four mixture weights. The four multi-scale methods span about 1.1% in mean error. Their differences are small enough that the useful research question is now *when temporal structure changes the information retained*, together with how that information is represented numerically.

On an RTX 4060 Laptop, the fractional model used **186.6 MiB peak allocated training memory**; the median across five measured update P95 values was **2.87 ms**. These are model-update measurements, including image assimilation, transport and readout. The [study page](studies/02-long-occlusion/README.md) reports the capacity controls, seed variation, diagnostic results and measurement scope.

## Read, inspect, reproduce

| Deliverable | v0.1: motion-memory pilot | v0.2: long-occlusion increment |
|---|---|---|
| English research narrative | [Study 01](studies/01-motion-memory/README.md) | [Study 02](studies/02-long-occlusion/README.md) |
| Full experimental report, Chinese | [First pilot](reports/first_pilot.md) | [Long occlusion](reports/occlusion/report.md) |
| Mathematical analysis | [Memory dynamics](docs/memory_dynamics.md) | [Normalized memory and evidence](docs/occlusion_memory_analysis.md) |
| Experimental protocol | [Pilot protocol](docs/protocol.md) | [Occlusion protocol](docs/occlusion_protocol.md) |
| Machine-readable results | [Pilot results](reports/results.json) | [Results and diagnostics](reports/occlusion/results_summary.json) |
| Offline interactive demonstration | [Motion-memory demo](reports/demo.html) | [Occlusion and recovery demo](reports/occlusion/demo.html) |

Download the repository and open the HTML demonstrations locally; each embeds four fixed test episodes and works offline. GitHub's file viewer displays HTML source rather than running the demonstration. Static plots and the [pilot animation](reports/assets/comparison.gif) are directly viewable here.

Use a separate Python environment inside this directory and follow [REPRODUCING.md](REPRODUCING.md). MNIST is downloaded locally and transformed by the included generator; [data provenance](data/README.md) records attribution and splits. Training runs and checkpoints are regenerated under ignored data and run directories. Reports, numerical summaries and demonstration images are included.

**Component version: 0.2.0, prepared for review.** [CHANGELOG.md](CHANGELOG.md) records the two scientific increments. [BASELINE.md](BASELINE.md) defines their scope and the independent version boundary. FTIM's existing transport solvers, inverse-modeling results and entrypoints remain the parent baseline.
