# Method, code, and evidence provenance

The four-continuum physical model and the original solver were supplied through the supervising research project. The spatial solver is an adaptation of that baseline. It is not presented as a wholly independent solver invention by the repository maintainer.

The subsequent project material contains a constitutive-formula audit and correction, controlled comparisons, reduced and full-PDE time-memory experiments, spatial-grid and finite-range prototypes, synthetic recovery checks, and manuscript/figure consistency work. This repository organizes those research outputs and their limitations. Exact individual contribution allocation, collaborator names, and redistribution permission for inherited code still require confirmation. No software licence or author declaration has been inferred from file ownership or account names.

| Component | Origin and interpretation |
|---|---|
| Four-continuum physical model and baseline solver | Inherited supervising-project material, subsequently adapted; established physical closures and numerical methods retain their original roles. |
| Corrected Knudsen coefficient | Project correction to the inherited porosity exponent under the stated closure; this is not a new universal transport law. |
| Validation modules and numerical records | Subsequent project experiments. Their presence establishes implemented analyses, not sole personal authorship. |
| Riesz operators, Grünwald differences, BDF, TRF, Nelder-Mead, Caputo/L1, SVD and Galerkin projection | Existing mathematical and numerical tools applied to this model and its validation questions. |
| English research documentation and relative-path package | Organization of the current review edition; numerical assumptions and historical outcomes are retained. |

The current local edition has no redistribution licence. Before publication, confirm inherited-code permission, attribution, data conditions, and an appropriate licence. Original manuscripts, correspondence, source PDFs, document revision histories, and private work notes remain outside this repository.

## Historical evidence versus new execution

[The archive manifest](../reports/archive/manifest.json) records original and review-edition hashes for selected numerical artifacts. Some JSON metadata contained private machine paths; those strings were removed without changing numerical fields. Original code hashes recorded inside historical results identify their historical source version, not the reorganized package. Historical computation times and environment versions are likewise not measurements of the current edition.

Archive records retain their original protocol names and decisions, including historical uses of words such as `strict` and `independent`. [The coverage guide](../reports/coverage.md) explains where later audits narrow those labels. Fresh execution writes to `outputs/`, while `reports/archive/` remains unchanged.

See [local validation](../reports/local_validation.md) for exactly which tests and experiments were rerun for this edition.
