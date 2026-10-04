# Sources and attribution

The four-continuum physical model and original spatial solver were supplied through the supervising research project. FTIM adapts that baseline and collects the subsequent formula audit, controlled model comparisons, memory experiments, spatial prototypes, and numerical reproduction studies. Attribution to the supervising project applies to the inherited model and code; the repository does not assign sole authorship of the subsequent work.

| Component | Source and role |
|---|---|
| Four-continuum physical model and baseline solver | Supplied through the supervising research project; the starting point for the spatial model and later controlled comparisons. |
| Knudsen coefficient correction | Audit of the inherited porosity exponent under the capillary/tortuosity closure stated in [the formulation](02_formulation.md). |
| Validation modules and numerical records | Subsequent project experiments: common-parameter controls, reduced and full-PDE memory, grid effects, finite interaction lengths, and synthetic recovery. |
| Riesz operators, Grünwald differences, BDF, TRF, Nelder–Mead, Caputo/L1, SVD, and Galerkin projection | Established mathematical and numerical methods; their roles and supporting references are given in [methods](03_methods.md). |
| English documentation and Python package | A reorganized account of the research, with repository-relative inputs and separate destinations for new runs. |

No software or data redistribution licence is granted by this repository. The production-data source and its unresolved provenance are described in [data/README.md](../data/README.md).

## Reading the numerical archive

[The archive manifest](../reports/archive/manifest.json) records source and repository-file hashes. Private machine-path strings were removed from some JSON metadata; numerical fields were preserved. Source hashes embedded in historical result files identify the code used for those experiments. Their recorded environments and computation times also belong to those runs.

The archive retains the original protocol names. Some use “strict,” “blind holdout,” or “independent” more broadly than the later analysis supports: exclusion from one fit differs from an untouched development dataset, and an independent synthetic channel differs from an independent field measurement. The [experiment index](../reports/coverage.md) identifies the design of each comparison.

New calculations write to `outputs/`. Saved results remain in `reports/archive/`; [numerical verification](../reports/numerical_verification.md) records the tests and experiments repeated with the packaged solver.
