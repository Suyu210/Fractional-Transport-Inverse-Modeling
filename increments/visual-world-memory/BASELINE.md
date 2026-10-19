# Visual-memory baseline boundary

**Component:** visual-world-memory  
**Version:** 0.2.0  
**Status:** prepared for review; no release or upload is implied by this record  
**Proposed component tag:** visual-memory-v0.2.0

The repository-level commit contains a directory tree; the component version identifies this subtree's research contract. The adjacent audio increment maintains its own version and baseline. A root-level [FTIM README](../../README.md) continues to describe the transport and inverse-modeling baseline.

## Two scientific baselines within the component

| Scope | v0.1: first pilot | v0.2: long occlusion |
|---|---|---|
| Scientific entrypoint | [Study 01](studies/01-motion-memory/README.md) | [Study 02](studies/02-long-occlusion/README.md) |
| Model and runner | [models.py](fvm/models.py), [experiment.py](fvm/experiment.py) | [occlusion_models.py](fvm/occlusion_models.py), [occlusion_experiment.py](fvm/occlusion_experiment.py) |
| Data | [data.py](fvm/data.py) | Shared generator plus [occlusion_data.py](fvm/occlusion_data.py) |
| Configuration | [pilot.json](configs/pilot.json) | [occlusion.json](configs/occlusion.json), followed by short-validation selection |
| Results | [results.json](reports/results.json) | [results_summary.json](reports/occlusion/results_summary.json) |
| Formal tests | The three original test modules | Three additional occlusion test modules |
| Model selection | Minimum pilot validation error | Minimum four-frame-gap validation error; independent tuning seed for time constants |

The initial delivery records both studies. Version 0.1 labels the preserved first scientific experiment, rather than asserting a historic public release. Version 0.2 adds the occlusion experiment and its mechanism diagnostics. Their numerical scores use different protocols and are compared within each study.

## Preservation contract

The first pilot's data, model and training modules retain their recorded source hashes. The occlusion runner imports the shared core and adds its own data timeline, unit-write variant, losses and evaluation. Neither study calls or edits the parent FTIM solver. Both run from this directory in a separate environment.

The following remain independently runnable:

- Original pilot with its original configuration and six original methods.
- New short-to-long occlusion comparison, preceded by short-only time-scale tuning.
- Frozen-checkpoint diagnostics that leave formal results and learned weights unchanged.
- Original and new unit/contract tests.

[REPRODUCING.md](REPRODUCING.md) lists exact entrypoints, generated output directories and data requirements. [The evidence record](reports/evidence/README.md) maps each result to configuration, source digest, validation selection and held-out summary.

## Included and regenerated material

The public package includes source, protocols, mathematical analyses, reports, numerical summaries, selection histories, generated figures and four-episode demonstrations. Original MNIST archives, checkpoints and complete per-episode floating-point arrays remain local outputs under ignored directories and can be regenerated with the supplied commands.

Checksums embedded in historical result metadata identify the original run artifacts. They are provenance identifiers, not assertions that all raw artifacts are committed. The component baseline manifest records the files actually included in this review package.

The current code implements the reported feature-numerator/evidence state. The log-evidence formulation is a derived next step and is not included in the measured implementation.

