# Manuscript results: Barnett production history matching

The accompanying manuscript, *Nonlocal Transport in Shale Gas Reservoirs: A Riesz Fractional Quadruple-Continuum Approach*, develops a spatial-fractional model of gas supply through kerogen, inorganic matrix, natural fractures, and hydraulic fractures. This report follows its case study and Tables 2–3. The paper's model conventions and calibration define the comparison.

## 1. A common reservoir model with three transport configurations

The computational domain is 550 m × 145 m × 90 m, at 352 K, with initial pressure 20.34 MPa and a constant well pressure of 3.69 MPa. A 10 × 6 grid resolves the common four-continuum model; a 4 × 3 grid supports preliminary screening.

The model combines Langmuir adsorption, surface and Knudsen diffusion, slip, stress sensitivity, intercontinuum exchange, and well extraction. The three configurations place nonlocal operators in different parts of the transport chain:

- **Integer-order:** local second-order transport throughout.
- **Diffusion-fractional:** Riesz operators for kerogen/matrix Knudsen diffusion and natural-fracture pressure transmission.
- **Diffusion-and-pressure-fractional:** the same terms plus nonlocal pressure transport in the kerogen and inorganic matrix.

All configurations use ordinary first-order time derivatives. Their common mathematical structure and integer limit make the effect of these model choices directly computable. The [formulation](../docs/02_formulation.md) and [physical closures](../docs/model_components.md) connect each term to its inventory and flux.

## 2. Calibrated parameters — manuscript Table 2

The first stage estimates natural-fracture permeability, porosity, and the well-index factor under integer-order conditions. The fractional configurations inherit the fitted permeability and porosity, then estimate three spatial orders and their own well-index factor. The manuscript uses bounded trust-region reflective least squares with five order starting points.

| Model | NF permeability, $\mathrm{m}^2$ | NF porosity | Kerogen order | Matrix order | NF order | Well-index factor |
|---|---:|---:|---:|---:|---:|---:|
| Integer-order | $8.3872\times10^{-18}$ | 0.041742 | 2.0000 | 2.0000 | 2.0000 | $2.3265\times10^{-4}$ |
| Diffusion-fractional | $8.3872\times10^{-18}$ | 0.041742 | 1.5215 | 1.9645 | 1.9413 | $1.9526\times10^{-4}$ |
| Diffusion-and-pressure-fractional | $8.3872\times10^{-18}$ | 0.041742 | 1.7749 | 1.9954 | 1.1667 | $1.9528\times10^{-4}$ |

The shared NF properties anchor the matrix–fracture model. The two fractional configurations use different allocations of spatial order, while their fitted well-index factors are close. The reported fitting improvement therefore belongs to each calibrated configuration, including its spatial orders and well connection.

The executable [paper configuration](../data/paper_parameters.json) retains these Table 2 estimates and the Figure 2 scenario constants. Table 1 rounds HF porosity to $4.492\times10^{-5}$; the saved figure calculation retains $4.492288401253919\times10^{-5}$.

## 3. Production response — manuscript Figure 2 and Table 3

The paper evaluates the first 800 days of the Barnett production history. The corresponding digitized series contains 17 observations. The curves connect rapid early decline with slower matrix-supported production.

![Manuscript production responses and reported fit errors](figures/paper_history_match.png)

The left panel redraws the saved Figure 2 forward calculation from rounded Table 2 parameters. The right panel and table below use the manuscript's reported Table 3 values.

| Model | SSE | RMSE, $10^5~\mathrm{m}^3/\mathrm{day}$ | $R^2$ | AIC |
|---|---:|---:|---:|---:|
| Integer-order | 0.60601 | 0.18881 | 0.89839 | −50.67933 |
| Diffusion-fractional | **0.30106** | **0.13308** | **0.94952** | **−56.57206** |
| Diffusion-and-pressure-fractional | **0.30106** | **0.13308** | **0.94952** | −56.57205 |

Source: manuscript Table 3; [machine-readable values](tables/paper_metrics.csv). The paper computes AIC as $N\log(\mathrm{SSE}/N)+2K$, with $K=3$ for the integer model and $K=6$ for each fractional model.

The diffusion-fractional result lowers reported SSE by **50.32%** and RMSE by **29.52%**. $R^2$ increases from **0.89839 to 0.94952**, and AIC decreases by approximately **5.89**. These are improvements in the manuscript's calibrated production-history comparison.

The two fractional configurations achieve essentially identical aggregate metrics. The study therefore obtains the observed fitting performance with nonlocal matrix diffusion and natural-fracture pressure transport; additionally fractionalizing matrix pressure transport brings no visible further improvement in this case. This comparison gives a focused choice of where to place the spatially nonlocal terms.

## 4. Reproducing the numerical record

Two numerical records serve different purposes:

| Record | Values and role |
|---|---|
| Manuscript Tables 2–3 | The reported parameter and result values reproduced above. |
| Saved Figure 2 forward calculation | Curves recomputed using the rounded Table 2 parameters: RMSE 0.1888330109, 0.1330792904, and 0.1330780245. These close, separately recorded values are used to verify code reproduction. |

The saved [curves](archive/historical_figure2/figure2_reproduced_curves.csv), [predictions](archive/historical_figure2/figure2_predictions_at_observations.csv), and [calculation record](archive/historical_figure2/figure2_reproduction_metrics.json) retain the source of the overview figure. The archive directory keeps its historical name.

The manuscript states a maximum BDF step of **2 days**; the stored Figure 2 reconstruction used **5 days**, with the same relative and absolute tolerances of $3\times10^{-5}$ and $1\times10^{-7}$. The reproduction command supports both settings explicitly:

```sh
python experiments/render_paper_results.py
python experiments/reproduce_paper.py
python experiments/reproduce_paper.py --max-step 5
```

The default run uses the paper's stated two-day step; the five-day run checks the saved Figure 2 calculation. Both use the paper's positive-exponent Knudsen closure and saved parameters. Fresh results go to **outputs/paper_reproduction/**. Table 3 remains the manuscript record; the forward runs report their own metrics and differences. The original multistart parameter search is not repeated by these commands.

[Numerical verification](numerical_verification.md) records the completed checks. [The experiment guide](../experiments/README.md) gives settings and output locations.

## 5. Modeling contributions and further study

The manuscript connects three substantive pieces of work:

1. **A coupled physical model.** Four inventories resolve distinct storage and supply mechanisms within one mass-balance system.
2. **A conservative spatial algorithm.** Symmetric Grünwald operators, face-based variable coefficients, local storage coupling, and logarithmic-state BDF make the nonlinear model computable.
3. **A three-model inverse comparison.** Calibrated spatial orders and well-index factors connect the model to the observed Barnett decline and support the reported fit comparison.

The case study describes an 800-day history match from digitized production data. Complementary information from measured pressure, operations, or spatial responses would support further physical interpretation and predictive assessment.

The wider project also contains controlled parameter studies, an alternate Knudsen convention, Caputo adsorption models, spatial-resolution studies, and synthetic observation designs. Their configurations and results are preserved in [additional studies](additional_studies.md) and the [complete experiment index](coverage.md). They extend the research program and retain their own protocols alongside the manuscript case.
