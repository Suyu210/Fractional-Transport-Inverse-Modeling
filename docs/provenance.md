# Sources and attribution

FTIM accompanies the collaborative manuscript **Nonlocal Transport in Shale Gas Reservoirs: A Riesz Fractional Quadruple-Continuum Approach**, by **Jiaye Liu, Suyu Hong, Dazhi Zhao, and Jianxin Luo**, in that author order. Dazhi Zhao is the corresponding author; Suyu Hong's listed affiliation is the Department of Mathematics, University of British Columbia. The repository follows the delivered V15 manuscript for the paper model, Table 2 parameters, Table 3 metrics, and Figure 2 history match.

The four-continuum physical model and original spatial solver were supplied through the supervising research project. FTIM makes the three paper configurations and their numerical records accessible as a Python package, and retains the wider project studies in a separate research archive. The manuscript gives a collaborative author list without an individual CRediT allocation. This repository preserves that attribution without assigning individual ownership of model components or experiments.

| Component | Source and role |
|---|---|
| Delivered paper | V15 manuscript, with the author order above; principal model, calibration protocol, and Barnett history-matching results in [the paper report](../reports/README.md). |
| Four-continuum physical model and original solver | Supplied through the supervising research project; the starting point for the paper spatial model and additional controlled comparisons. |
| Paper parameter reproduction | [paper_model.py](../src/ftim/paper_model.py) retains Eq. (13)'s positive-exponent closure; [paper_parameters.json](../data/paper_parameters.json) records the scenario and rounded Table 2 estimates. |
| Knudsen constitutive audit | A separate negative-exponent branch under the capillary/tortuosity assumptions stated in [the formulation](02_formulation.md); its curves and parameters remain separate from the paper calculation. |
| Additional numerical studies | Common-parameter controls, reduced and full-PDE memory, grid effects, finite interaction lengths, and synthetic recovery, indexed in [additional studies](../reports/additional_studies.md). |
| Riesz operators, Grünwald differences, BDF, TRF, Nelder–Mead, Caputo/L1, SVD, and Galerkin projection | Established mathematical and numerical methods; their roles and supporting references are given in [methods](03_methods.md). |
| English documentation and Python package | A reorganized account of the research, with repository-relative inputs and separate destinations for new runs. |

No software or data redistribution licence is granted by this repository. The production-data source and its unresolved provenance are described in [data/README.md](../data/README.md).

The manuscript acknowledges the High-Performance Computing Platform of Southwest Petroleum University and lists support from the National Natural Science Foundation of China (No. 12471503) and the Central Government Guided Local Science and Technology Development Project (No. 2025ZYD0184). These acknowledgements belong to the collaborative manuscript. The original manuscript files and working materials are retained outside this repository.

## Reading the numerical archive

[The archive manifest](../reports/archive/manifest.json) records source and repository-file hashes. Private machine-path strings were removed from some JSON metadata; numerical fields were preserved. Source hashes embedded in historical result files identify the code used for those experiments. Their recorded environments and computation times also belong to those runs.

The `historical_figure2` directory contains the paper's rounded-parameter figure reconstruction. Its directory name records when the calculation was archived; it remains part of the paper evidence. The paper-reported table values, archived forward-reproduction values, and fresh calculations have separate labels and provenance.

Other directories retain the original supplemental protocol names. The [experiment index](../reports/coverage.md) identifies the design behind labels such as “strict,” “blind holdout,” and “independent”: a held-out time window can be part of the development sequence, while an independent synthetic channel is distinct from a field measurement. This scope accompanies the numerical records.

New calculations write to `outputs/`. Saved results remain in `reports/archive/`; [numerical verification](../reports/numerical_verification.md) records the tests and experiments repeated with the packaged solver.
