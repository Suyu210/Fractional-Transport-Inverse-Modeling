# Data and parameter provenance

## Barnett production observations

[barnett_digitized.csv](barnett_digitized.csv) contains 25 approximately digitized production observations from day 8 to day 1,550. The columns are `time_day` (days) and `gas_rate_1e5_m3_day` (production in units of 100,000 cubic metres per day). The paper's 800-day history match uses the **17 observations at or before day 800**. The other eight points support the later development studies. The CSV represents a digitized series rather than raw measurement records or daily sampling.

The immediate source is Figure 4.9(b), printed page 85, in **Marembo Micheal (2023), Gas transport mechanism and evaluation of production from shale reservoirs with multiscale pores and fractures**, doctoral dissertation, University of Science and Technology of China. The source figure labels these points as field data; this project has the approximate digitization rather than the underlying measurement records. The dissertation and its scanned pages are not distributed here. An independently accessible source URL and the original field-data provenance have not yet been established.

The supplied observations support production-history matching. Pressure history, well-control history, independent spatial measurements, measurement-error estimates, and digitization-error estimates are not included. The later eight production observations have been used in project development; supplemental 17/8 studies therefore describe them as a development holdout.

The CSV preserves the existing digitization byte for byte. Its SHA-256 is `d2b034839949aeda39972c890bc74a950ce99e4df70c61e671a0f75188efe418`. No data redistribution licence is supplied; see [sources and attribution](../docs/provenance.md).

## Model parameters

[paper_parameters.json](paper_parameters.json) is the paper reproduction input. It contains the physical scenario, the positive one-third Knudsen porosity exponent from Eq. (13), the three rounded Table 2 parameter sets, the Table 3 metrics, and the archived Figure 2 reproduction metrics. NF permeability is **$8.3872\times10^{-18}~\mathrm{m}^2$** and NF porosity is **0.041742** in all three paper models; their spatial orders and well-index multipliers differ. The complete paper metric table appears in [the paper report](../reports/README.md).

The physical inputs retain the precision used by the figure-generation calculation. For example, HF porosity is stored as $4.492288401253919\times10^{-5}$, displayed as $4.492\times10^{-5}$ in the manuscript's physical-parameter table. All scenario inputs are explicit rather than inferred from the solver's default parameter object.

The solver settings distinguish the manuscript's **2-day** maximum BDF step from the archived Figure 2 reconstruction's **5-day** maximum. [reproduce_paper.py](../experiments/reproduce_paper.py) defaults to the former and can replay the latter. The paper's Table 3 values retain their reported precision; metrics computed from rounded Table 2 parameters are recorded separately.

[model_parameters.json](model_parameters.json) preserves an earlier inherited parameter/metric record used by supplemental calibration drivers. It supplies geometry and initial constitutive values; its old fit metrics are a historical record. The negative-exponent validation drivers explicitly reset or freeze the relevant multipliers and use [their own strict protocol result](../reports/archive/barnett_knudsen_fixed_strict_20260815/rerun_metrics.json). These supplemental parameters and results define a separate branch from the paper configuration.

Units and variable roles appear in [the formulation](../docs/02_formulation.md). Effective parameters describe the calibrated production response. Independent measurements would be needed to relate them to measured rock properties.

## Synthetic experiments

The supplemental reduced-memory, desorption, spatial-selection, and scale-stability experiments generate inputs from the seeds and assumptions in [the protocols](../experiments/configs/). Known synthetic truth supports recovery and model-selection tests under those constructions. The CSV templates in the time-memory archive describe future measurement formats; no field measurements are stored in those templates.

See [evaluation](../docs/04_evaluation.md) for split and model-selection rules and [experiment commands](../experiments/README.md) for reproduction.
