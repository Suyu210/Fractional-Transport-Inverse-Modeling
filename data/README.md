# Data and parameter provenance

## Barnett production observations

[barnett_digitized.csv](barnett_digitized.csv) contains 25 approximately digitized points, not raw field records or 800 daily observations. The columns are `time_day` (days) and `gas_rate_1e5_m3_day` (production in units of 100,000 cubic metres per day). Times span 8 to 1,550 days. The strict comparison uses the 17 points at or before day 800 for fitting and the remaining eight for a development holdout.

The immediate source is Figure 4.9(b), printed page 85, in **Marembo Micheal (2023), Gas transport mechanism and evaluation of production from shale reservoirs with multiscale pores and fractures**, doctoral dissertation, University of Science and Technology of China. The title page and figure were visually checked against the local source copy. The source figure labels these points as field data; this project has the approximate digitization rather than the underlying measurement records. The dissertation and its scanned pages are not distributed here. An independently accessible source URL and the original field-data provenance have not yet been established.

No pressure history, well-control history, independent spatial measurements, measurement-error model, or digitization-error estimates accompany the 25 points. Later observations have been inspected in repeated project development. A training-only fit within one script therefore does not make those points an untouched confirmatory dataset.

The CSV preserves the existing digitization byte for byte. Its SHA-256 is `d2b034839949aeda39972c890bc74a950ce99e4df70c61e671a0f75188efe418`. Redistribution conditions for the digitization remain to be confirmed before publication; inclusion in this local review does not grant a data licence.

## Model parameters

[model_parameters.json](model_parameters.json) preserves the inherited parameter/metric record consumed by the original model. It supplies geometry and initial constitutive values. Its old fit metrics are historical and are not the corrected strict result. Modern validation drivers explicitly reset or freeze the relevant multipliers and read the corrected result where needed. The authoritative strict result is [the corrected protocol record](../reports/archive/barnett_knudsen_fixed_strict_20260815/rerun_metrics.json).

Units and variable roles appear in [the formulation](../docs/02_formulation.md). Effective parameters inferred from production must not be interpreted as independently measured rock properties.

## Synthetic experiments

The reduced-memory, desorption, spatial-selection, and scale-stability experiments generate their own inputs from the seeds and assumptions in [the protocols](../experiments/configs/). Synthetic controls test recovery under their construction mechanisms. They do not add independent field observations. The CSV templates in the time-memory archive are schemas for future measurements, not collected data.

See [evaluation](../docs/04_evaluation.md) for split and model-selection rules and [experiment commands](../experiments/README.md) for reproduction.
