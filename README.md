# Fractional Transport and Inverse Modeling

**When does a nonlocal transport parameter explain information that ordinary physical parameters cannot?** This project studies that question in a four-continuum shale-gas model, connecting conservative spatial discretization, stiff time integration, and small-sample parameter inference.

The model tracks gas in kerogen, inorganic matrix, natural fractures, and hydraulic fractures. Spatial fractional orders extend transport in the first three domains; the hydraulic-fracture equation and time derivative remain integer-order in the principal model. Separate experiments investigate dynamic adsorption and time memory.

This is a research and validation codebase adapted from a supervising-project model. Its contribution is the traceable examination of model assumptions, numerical mechanisms, and evidence for additional fractional parameters. Attribution and redistribution conditions are documented in [provenance](docs/provenance.md); this local review edition has not been published.

## What the evidence says

Under the corrected constitutive formula, the same 10 x 6 grid, and frozen common parameters, the fractional variants give essentially the same post-800-day error as the integer model: RMSE is about **0.22140** in units of $10^5$ cubic metres/day. The best relative improvement is about **0.000535%**. The conditional AICc comparison favors the integer model. Fresh forward solves at the saved parameters reproduce all three models' archived observation-level predictions exactly; the parameter optimization was not repeated.

![Corrected strict comparison: nearly coincident production curves and their small differences](reports/figures/strict_comparison.png)

The plotted comparison uses 17 fitting observations and eight later development observations. The late points have been reused during project development, so they are not independent confirmation. The archive also preserves the earlier figure reproduction and well-index control, which explain why a historical roughly 29.5% fit improvement cannot be attributed to fractional order alone.

Three further outcomes matter:

- Reduced Caputo models show a useful long-tail approximation in development tests, while the later staged full-PDE experiment selects the integer time limit.
- Production-only spatial experiments have very weak sensitivity to fractional orders. Synthetic spatial observations can distinguish model families under their construction assumptions.
- Local refinement reduces cost in a linear spatial prototype, but fractional order and range remain biased across grids. This is not validated adaptive refinement of the full nonlinear PDE.

The [results](reports/README.md) and [complete coverage guide](reports/coverage.md) retain all substantive experiment families, including negative findings and superseded protocols.

## Read the research

| Question | Document |
|---|---|
| What is observed, unknown, and scientifically at stake? | [Problem](docs/01_problem.md) |
| How do conservation, nonlocal transport, and the observation map connect? | [Formulation](docs/02_formulation.md) |
| What does each numerical method do, and what properties are checked? | [Methods](docs/03_methods.md) |
| Which experiment can support which claim? | [Evaluation](docs/04_evaluation.md) |
| What happened, and what remains unresolved? | [Results](reports/README.md) |
| Where do inputs and inherited methods come from? | [Data](data/README.md) and [provenance](docs/provenance.md) |

## Run a local check

Use Python 3.10 or newer from the repository root (this edition was tested with Python 3.14.3):

```sh
python -m pip install -e ".[test]"
python -m pytest -q
python -m ftim.smoke
python experiments/render_summary.py
```

The smoke command exercises a small conservative forward solve. The plotting command recomputes descriptive metrics from archived predictions; it does not refit the model. See [experiment commands and costs](experiments/README.md) before running the larger validations. All new numerical runs write to ignored `outputs/`; archived evidence is kept under `reports/archive/`.

[Validation for this edition](reports/local_validation.md) distinguishes tests, newly rerun experiments, and historical evidence. The package assumes an editable checkout containing its data and protocols.

## Research limits

The field example consists of 25 approximate digitizations from a published figure. It lacks pressure and well-control histories, measurement uncertainties, and independent spatial data. Algebraic conservation and integer-limit tests do not establish a continuous-operator convergence theorem, field confirmation, or identifiable rock properties. The proposed conditional-order sensitivity projection remains future work; the already completed common-parameter sensitivity analysis is reported separately.
