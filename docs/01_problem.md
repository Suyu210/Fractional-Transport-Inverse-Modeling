# The problem: which transport mechanisms can production data identify?

Shale gas is stored in low-permeability pores and adsorbed phases, while fractures provide comparatively rapid routes to a well. A declining production curve reflects the interaction of storage, exchange, transport, and the well connection. Several different mechanisms can produce similar curves. The research problem is therefore both a forward problem—constructing a conservative transport model—and an inverse problem—determining which of its mechanisms the observations can distinguish.

An initially better fractional fit prompted the central question: **does the gain come from a different transport mechanism, or from the freedom to change the grid, well connection, and shared parameters?** The studies follow that question through controlled spatial comparisons, reduced memory models, full-PDE adsorption kinetics, and synthetic spatial observations. The four-continuum model and original solver were supplied through the supervising research project; [sources and attribution](provenance.md) describe that starting point.

## From heterogeneous storage to an observable signal

The four continua represent kerogen (`ke`), inorganic matrix (`ma`), natural fractures (`nf`), and hydraulic fractures (`hf`). They are coupled state fields that may coexist at one computational location, rather than four successive geological layers. The dominant exchange chain is `ke → ma → nf → hf → well`.

This decomposition makes three questions explicit:

1. **Conservation:** do changes in stored gas equal internal redistribution plus external supply minus production?
2. **Model representation:** does a spatially nonlocal operator, a memory kernel, or a finite interaction length represent a response that the local model cannot represent adequately?
3. **Identification:** does that response remain distinguishable after shared parameters, discretization, and the observation map are taken into account?

The initial spatial model replaces selected local transport terms by Riesz-type operators. A spatial order changes how different spatial scales propagate. It does not automatically reveal the pore geometry or imply that a smaller numerical cell represents a measured physical scale.

The well observes only a compressed output of the internal dynamics. A `10 × 6` grid has 240 density states, whereas the development dataset has 17 production observations through day 800. Comparing these two counts alone does not establish non-identifiability: the equations constrain the states. The relevant difficulty is whether distinct parameter changes produce distinguishable output directions.

## One production curve, several possible explanations

The historical case uses 25 approximately digitized production observations associated with a Barnett example: 17 early points and 8 later points. These are sampled gas rates, not a complete daily production record. The full sequence has informed model development, so the later points are a **development holdout**, even when an individual fitting run excludes them. Data provenance and permitted inputs are described in [data/README.md](../data/README.md).

The project contains several complementary investigations:

| Investigation | Question | Finding and scope |
|---|---|---|
| Four-continuum spatial model | Can nonlocal transport improve the production response? | The corrected comparison leaves the local and nonlocal production curves nearly indistinguishable. |
| Well-index and parameter controls | Can shared parameters explain an apparent fractional improvement? | Fine-grid well-index refitting accounts for the earlier apparent fit advantage within that control. |
| Reduced Caputo relaxation | Can one memory order summarize a broad range of decay times? | Caputo improves pooled rolling prediction, while the biexponential wins the last window. |
| Dynamic sorption in the full PDE | Does the same memory mechanism add value after physical storage and exchange are represented? | The fixed-space order profiles favor the integer-time endpoint. |
| Grid, finite-range, and local-refinement studies | Which spatial responses survive discretization and observation? | Synthetic pressure can select the model family; cross-grid order and range recovery remain biased. |
| Sensitivity and observation design | Which parameter combinations or measurements contain information? | Existing common-parameter SVD and synthetic controls; further conditional-order analysis is proposed |

The [results](../reports/README.md) preserve both favorable and unfavorable findings. Historical manuscript reproduction, a corrected-formula comparison, and later mechanism experiments answer different questions; they are not one interchangeable benchmark.

## Research objective and limits

The objective is to find a parsimonious transport description that preserves the mass-balance structure, has a defined spatial or temporal meaning, and improves predictions by more than numerical and observational uncertainty. A lower calibration error is one piece of evidence. It is insufficient by itself to establish a new mechanism or a unique physical parameter.

The numerical studies concern one digitized development sequence and specified synthetic mechanisms. Field identification still requires independent measurements: controlled desorption for temporal kinetics, and spatial pressure, interference, or tracer responses for nonlocal transport. FTIM is a research implementation rather than a field-calibrated reservoir simulator.

Continue with the [mathematical formulation](02_formulation.md), [numerical methods](03_methods.md), and [evaluation design](04_evaluation.md). The [research questions](research_questions.md) trace the wider scope, including completed, deferred, and superseded directions.
