# Visual-memory component baseline

**Component:** visual-world-memory

**Version:** 0.2.2

**Status:** released research baseline

**Component tag:** visual-memory-v0.2.2

This directory has one research narrative, one component version and one file baseline. The [README](README.md) develops spatial alignment, finite temporal memory, long-occlusion prediction and numerical mechanisms as a single investigation. The audio increment maintains its own baseline; the repository's original transport and inverse-modeling study remains the parent FTIM baseline.

## Experimental coverage

The component includes two complementary experimental configurations. Their scores are interpreted within their respective protocols; both contribute to the same research argument.

| Experiment | Implementation and configuration | Recorded evidence |
|---|---|---|
| Motion alignment and prediction | [models.py](fvm/models.py), [experiment.py](fvm/experiment.py), [pilot.json](configs/pilot.json) | [Results](reports/results.json): six methods, two seeds, 96 held-out episodes |
| Short training and long occlusion | [occlusion_models.py](fvm/occlusion_models.py), [occlusion_experiment.py](fvm/occlusion_experiment.py), [occlusion.json](configs/occlusion.json) followed by short-validation selection | [Results and diagnostics](reports/occlusion/results_summary.json): six methods, five seeds, 128 held-out episodes |

The common [world generator](fvm/data.py) defines moving scenes; the [occlusion timeline](fvm/occlusion_data.py) adds hidden intervals and recovery. Motion-model checkpoints minimize the original rollout validation error. Occlusion checkpoints and single-scale time constants use four-frame-gap validation alone, with an independent tuning seed for time constants.

## Preservation contract

The recorded generator, models, runners, configurations, tests and numerical results are preserved. Both experiment configurations and the frozen-checkpoint diagnostics remain independently executable within this component. Neither runner imports or edits the parent FTIM solver.

[REPRODUCING.md](REPRODUCING.md) lists exact entrypoints, generated output directories and data requirements. The [evidence map](reports/evidence/README.md) connects results to source digests, validation histories and held-out summaries. The six test modules cover the common model and both experimental protocols.

## Included and regenerated material

The public package includes source, protocols, mathematical analyses, reports, numerical summaries, selection histories, generated figures and four-episode demonstrations. Original MNIST archives, checkpoints and complete per-episode floating-point arrays remain local outputs under ignored directories and can be regenerated with the supplied commands.

Checksums embedded in historical result metadata identify original run artifacts. The adjacent baseline manifest records the files included in this component version, separately from those historical provenance identifiers.

The measured implementation stores feature numerators and evidence. Normalized content with log evidence is the derived improvement described in the mathematical analysis; its implementation and resource measurements are future work.
