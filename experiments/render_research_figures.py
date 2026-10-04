"""Draw the memory and spatial-inference comparisons from saved experiments.

All plotted values come from archived predictions, summaries, or frozen protocols.
This script performs no simulation, calibration, or model selection.
"""
from pathlib import Path
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "reports" / "archive"
FIGURES = ROOT / "reports" / "figures"
NAVY, TEAL, RUST = "#263859", "#007f82", "#b35920"


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def log_rmse(rows):
    residual = [np.log(float(row["predicted"])) - np.log(float(row["observed"]))
                for row in rows]
    return float(np.sqrt(np.mean(np.square(residual))))


def memory_comparison():
    folder = ARCHIVE / "fractional_value_validation_20260816"
    rows = read_rows(folder / "rolling_predictions.csv")
    saved = json.loads((folder / "validation_results.json").read_text(encoding="utf-8"))
    models = [("single_integer", "One exponential\n2 parameters", NAVY),
              ("biexponential_integer", "Two exponentials\n4 parameters", RUST),
              ("single_caputo", "Caputo relaxation\n3 parameters", TEAL)]
    metrics = [log_rmse([r for r in rows if r["model"] == key])
               for key, _, _ in models]
    for (key, _, _), value in zip(models, metrics):
        np.testing.assert_allclose(value, saved["value_decision"]["field_rolling_log_rmse"][key],
                                   rtol=1e-10, atol=1e-12)
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3), layout="constrained")
    ax = axes[0]
    bars = ax.bar(np.arange(3), metrics, color=[c for _, _, c in models], width=.58)
    ax.bar_label(bars, labels=[f"{v:.4f}" for v in metrics], padding=5, fontsize=10)
    ax.set(xticks=np.arange(3), xticklabels=[name for _, name, _ in models],
           ylabel="Pooled rolling log RMSE (lower is better)", ylim=(0, 1.05),
           title="A compact model captures the long tail")
    ax.grid(axis="y", alpha=.15)
    ax.set_axisbelow(True)

    ax = axes[1]
    folds = sorted({int(row["fold"]) for row in rows})
    x = np.arange(len(folds))
    for offset, (key, name, color) in zip([-.17, .17], models[1:]):
        values = [log_rmse([r for r in rows if r["model"] == key and int(r["fold"]) == fold])
                  for fold in folds]
        bars = ax.bar(x + offset, values, width=.32, color=color,
                      label=name.split("\n")[0])
        ax.bar_label(bars, labels=[f"{v:.3f}" for v in values], padding=4, fontsize=9)
    labels = []
    for fold in folds:
        sample = next(row for row in rows if int(row["fold"]) == fold)
        labels.append(f"{float(sample['train_end_day']):.0f}–"
                      f"{float(sample['validation_end_day']):.0f} d")
    ax.set(xticks=x, xticklabels=labels, ylim=(0, .51), ylabel="Window log RMSE",
           xlabel="Forecast window after each training cutoff",
           title="The advantage does not hold in every window")
    ax.grid(axis="y", alpha=.15)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    fig.suptitle("Reduced models: three rolling development splits of the digitized production series",
                 fontsize=12)
    fig.savefig(FIGURES / "memory_comparison.png", dpi=180)
    plt.close(fig)


def spatial_inference():
    selection = read_rows(ARCHIVE / "spatial_mechanism_direction_20260816"
                          / "spatial_selection_experiments.csv")
    recovery = read_rows(ARCHIVE / "spatial_scale_stability_20260817"
                         / "resolution_summary.csv")
    protocol = json.loads((ARCHIVE / "spatial_scale_stability_20260817"
                           / "spatial_scale_stability_results.json").read_text(encoding="utf-8"))["protocol"]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.6), layout="constrained",
                             gridspec_kw={"width_ratios": [1.15, 1, 1]})
    ax = axes[0]
    roles = ["well_rate_only", "pressure_interference", "pressure_plus_tracer"]
    for offset, truth, label, color in [(-.17, "truncated_tempered_40_7m", "Finite-range truth", TEAL),
                                        (.17, "global", "Global truth", NAVY)]:
        values = [100 * float(next(r["truth_selection_rate"] for r in selection
                                  if float(r["noise_relative"]) == .02
                                  and r["truth_id"] == truth and r["role"] == role))
                  for role in roles]
        bars = ax.bar(np.arange(3) + offset, values, width=.32, color=color, label=label)
        ax.bar_label(bars, labels=[f"{v:.1f}" for v in values], padding=3, fontsize=8)
    ax.set(xticks=np.arange(3), xticklabels=["Well rate", "Rate\n+ pressure", "Rate + pressure\n+ tracer"],
           ylabel="Correct candidate selection (%)", ylim=(0, 128), yticks=[0, 25, 50, 75, 100],
           title="More spatial information\nFixed-grid experiment; 120 replicates")
    ax.legend(frameon=False, loc="upper left", fontsize=8)

    order = ["uniform_12x6", "uniform_24x12", "uniform_48x24",
             "local_12x6_on_48x24", "uniform_64x32_self_check"]
    subset = [next(r for r in recovery if r["resolution"] == grid and r["truth"] == "finite_truth")
              for grid in order]
    labels = ["12×6", "24×12", "48×24", "Local", "64×32\nself-check"]
    for ax, column, true_value, ylabel, title, limits in [
        (axes[1], "modal_finite_order", protocol["finite_truth"]["order"],
         "Modal selected spatial order", "Correct family, biased order\nFinite-range truth", (1.2, 1.83)),
        (axes[2], "modal_finite_length_m", protocol["finite_truth"]["interaction_length_m"],
         "Modal selected interaction length (m)", "Range stays biased across grids\nFinite-range truth", (0, 52)),
    ]:
        values = [float(row[column]) for row in subset]
        ax.axvspan(3.5, 4.5, color="#e7edf5", zorder=0)
        ax.axhline(true_value, color=RUST, ls="--", lw=1.4, label="Generating value")
        ax.plot(range(4), values[:4], "o-", color=TEAL, lw=1.8, label="Inference grid")
        ax.scatter([4], values[4:], color=NAVY, marker="s", s=42, zorder=3)
        for index, value in enumerate(values):
            ax.annotate(f"{value:g}", (index, value), xytext=(0, 9),
                        textcoords="offset points", ha="center", fontsize=9)
        ax.set(xticks=range(5), xticklabels=labels, ylabel=ylabel, title=title,
               ylim=limits, xlim=(-.45, 4.45), xlabel="Cross-grid experiment; 100 replicates")
        ax.tick_params(axis="x", labelsize=8)
        ax.legend(frameon=False, loc="upper left", fontsize=8)
    for ax in axes:
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
    fig.suptitle("Two synthetic experiments at 2% noise: model selection and parameter recovery are different tests",
                 fontsize=12)
    fig.savefig(FIGURES / "spatial_inference.png", dpi=180)
    plt.close(fig)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlepad": 12})
    memory_comparison()
    spatial_inference()
    print("Wrote memory_comparison.png and spatial_inference.png from archived experiments.")


if __name__ == "__main__":
    main()
