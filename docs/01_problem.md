# The problem: which transport mechanisms can production data identify?

Shale gas is stored in low-permeability pores and adsorbed phases, while fractures provide comparatively rapid routes to a well. A declining production curve reflects the interaction of storage, exchange, transport, and the well connection. Several different mechanisms can produce similar curves. The research problem is therefore both a forward problem—constructing a conservative transport model—and an inverse problem—determining which of its mechanisms the observations can distinguish.

This project builds on a supervisor-provided four-continuum model and associated solver. Its documented work includes model and implementation audits, numerical reproduction, controlled comparisons, reduced memory models, and spatial-scale prototypes. The repository does not claim that the underlying four-continuum model, all inherited code, or standard fractional-calculus methods were independently invented here. [Provenance](provenance.md) records the attribution and redistribution boundaries separately from numerical validation.

## From heterogeneous storage to an observable signal

The four continua represent kerogen (`ke`), inorganic matrix (`ma`), natural fractures (`nf`), and hydraulic fractures (`hf`). They are coupled state fields that may coexist at one computational location, rather than four successive geological layers. The dominant exchange chain is `ke → ma → nf → hf → well`.

This decomposition makes three questions explicit:

1. **Conservation:** do changes in stored gas equal internal redistribution plus external supply minus production?
2. **Model representation:** does a spatially nonlocal operator, a memory kernel, or a finite interaction length represent a response that the local model cannot represent adequately?
3. **Identification:** does that response remain distinguishable after shared parameters, discretization, and the observation map are taken into account?

The initial spatial model replaces selected local transport terms by Riesz-type operators. A spatial order changes how different spatial scales propagate. It does not automatically reveal the pore geometry or imply that a smaller numerical cell represents a measured physical scale.

The well observes only a compressed output of the internal dynamics. A `10 × 6` grid has 240 density states, whereas the development dataset has 17 production observations through day 800. Comparing these two counts alone does not establish non-identifiability: the equations constrain the states. The relevant difficulty is whether distinct parameter changes produce distinguishable output directions.

## What the available evidence can support

The historical case uses 25 approximately digitized production observations associated with a Barnett example: 17 early points and 8 later points. These are sampled gas rates, not a complete daily production record. The full sequence has informed model development, so the later points are a **development holdout**, even when an individual fitting run excludes them. Data provenance and permitted inputs are described in [data/README.md](../data/README.md).

The project contains several complementary investigations:

| Investigation | Question | Present evidence boundary |
|---|---|---|
| Four-continuum spatial model | Can nonlocal transport improve the production response? | Historical fits and controlled development comparisons; no unique recovery of field properties |
| Well-index and parameter controls | Can shared parameters explain an apparent fractional improvement? | Conditional comparisons under specified optimization permissions |
| Reduced Caputo relaxation | Can one memory order summarize a broad range of decay times? | A useful reduced prediction model on this development sequence |
| Dynamic sorption in the full PDE | Does the same memory mechanism add value after physical storage and exchange are represented? | The reduced-model advantage did not establish an advantage in the full model |
| Grid, finite-range, and local-refinement studies | Which spatial responses survive discretization and observation? | Operator tests and synthetic spatial experiments; stable physical parameter recovery remains unresolved |
| Sensitivity and observation design | Which parameter combinations or measurements contain information? | Existing common-parameter SVD and synthetic controls; further conditional-order analysis is proposed |

The [results](../reports/README.md) preserve both favorable and unfavorable findings. Historical manuscript reproduction, a corrected-formula comparison, and later mechanism experiments answer different questions; they are not one interchangeable benchmark.

## Research objective and limits

The objective is to find a parsimonious transport description that preserves the mass-balance structure, has a defined spatial or temporal meaning, and improves predictions by more than numerical and observational uncertainty. A lower calibration error is one piece of evidence. It is insufficient by itself to establish a new mechanism or a unique physical parameter.

Current work does not reconstruct a reservoir uniquely from a single production curve, validate fractional orders as fixed rock properties, or provide a production-ready reservoir simulator. No independent real desorption, pressure-interference, or new-well dataset has yet established those stronger claims. Synthetic experiments assess the ability of a specified method and observation design to recover a specified synthetic mechanism.

Continue with the [mathematical formulation](02_formulation.md), [numerical methods](03_methods.md), and [evaluation design](04_evaluation.md).
