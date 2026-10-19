# Experimental evidence map

The package preserves the reported experiments and the reasoning that led from motion alignment to long-occlusion prediction. Scientific observations, selection histories and numerical diagnostics are distinct from generated training artifacts.

| Evidence | Published location | Coverage |
|---|---|---|
| First-pilot formal results | [results.json](../results.json) | All 12 method/seed records, primary and secondary metrics, horizon bands, actual resources, paired comparisons, data/source digests and runtime summary |
| Occlusion formal results | [results_summary.json](../occlusion/results_summary.json) | All 30 method/seed records, four gap lengths, recovery and known-object scores, resources, learned/fixed kernels and paired statistics |
| Validation and checkpoint selection | [training_selection.json](training_selection.json) | All 12 pilot histories, 30 occlusion histories and eight tuning histories; effective configurations, environment, split/source digests and selected time constants |
| Time-scale sensitivity | The occlusion summary's timescale diagnostic | All eight tuning candidates, the single diagnostic seed, per-gap scores, evidence distributions and original checkpoint digests |
| Evidence-floor sensitivity | The occlusion summary's floor diagnostic | All ten fixed single-scale checkpoints, original-floor replay, lower-floor scores and per-episode diagnostic values |
| Fixed visual examples | The [pilot demo](../demo.html), [occlusion demo](../occlusion/demo.html) and figure directories | Training seed 17, first four test episodes; eight-bit display images derived from saved floating-point predictions |

The selection histories permit a direct check that each chosen step minimizes the appropriate validation error. The pilot uses its original rollout validation score; the occlusion comparison and its time-scale tuning use the four-frame blind weighted MSE. The histories contain the complete recorded checkpoints, including training losses and secondary validation scores. Long-gap test scores do not enter these decisions.

## Interpreting source digests

Historical result metadata include checksums of the raw result files, saved example arrays and checkpoints used to generate the report. These identify the original measured artifacts. Some identified files are local run outputs rather than files distributed in this package.

The published summaries preserve their original scientific values and source digests. The first pilot's three core source hashes still match the supplied files. The occlusion comparison records six core source hashes, covering the shared pilot and additional occlusion modules. The component baseline manifest separately identifies the files included in this version.

## Local outputs and reproduction

Raw MNIST archives, learned checkpoint files and full per-frame prediction arrays are regenerated under the ignored data and run directories. The offline demonstrations and complete numerical summaries are available without those files.

[REPRODUCING.md](../../REPRODUCING.md) regenerates the datasets, runs both experimental configurations, verifies data/selection/metrics, runs the two mechanism diagnostics and creates new plots without overwriting the checked-in reports. The full mathematical arguments remain in [memory dynamics](../../docs/memory_dynamics.md) and [occlusion memory analysis](../../docs/occlusion_memory_analysis.md).

