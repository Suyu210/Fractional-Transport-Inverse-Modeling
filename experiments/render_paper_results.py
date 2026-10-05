"""Redraw the manuscript history match and reported Table 3 fit metrics.

The curves use the archived forward reproduction from rounded Table 2 values.
The metric panel uses the manuscript's reported values, not rounded-parameter
recalculation values. No optimization or forward solve runs in this script.
"""
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    folder = ROOT / "reports/archive/historical_figure2"
    curves = np.genfromtxt(folder / "figure2_reproduced_curves.csv", delimiter=",", names=True)
    observations = np.genfromtxt(folder / "figure2_predictions_at_observations.csv",
                                 delimiter=",", names=True)
    with (ROOT / "reports/tables/paper_metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
        metrics = {row["model"]: row for row in csv.DictReader(stream)}
    models = [("integer", "Integer-order", "#263859", "--"),
              ("diffusion_fractional", "Diffusion-fractional", "#007f82", (0, (5, 2))),
              ("full_fractional", "Diffusion-and-pressure-fractional", "#b35920", "-")]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlepad": 14})
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5), layout="constrained",
                             gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    for key, label, color, style in models:
        ax.plot(curves["time_day"], curves[key + "_rate_1e5_m3_day"], color=color,
                ls=style, label=label, lw=2)
    ax.scatter(observations["time_day"], observations["observed_rate_1e5_m3_day"],
               s=29, facecolor="white", edgecolor="#333333", linewidth=.9,
               label="Digitized observations", zorder=5)
    ax.set(xlabel="Time (days)", ylabel="Production rate ($10^5$ m$^3$/day)",
           xlim=(0, 800), ylim=(0, 3.3), title="Figure 2: the three production responses")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.grid(alpha=.15)

    ax = axes[1]
    values = [float(metrics[key]["rmse_1e5_m3_day"]) for key, _, _, _ in models]
    bars = ax.bar(range(3), values, width=.55, color=[color for _, _, color, _ in models])
    ax.bar_label(bars, labels=[f"{value:.5f}" for value in values], padding=5)
    ax.set(xticks=range(3), xticklabels=["Integer", "Fractional\ndiffusion", "Fractional diffusion\n+ pressure"],
           ylabel="RMSE ($10^5$ m$^3$/day)", ylim=(0, .235),
           title="Table 3: reported history-match error")
    improvement = 100 * (1 - values[1] / values[0])
    ax.text(.5, .95, f"{improvement:.2f}% lower RMSE", transform=ax.transAxes,
            ha="center", va="top", color="#007f82", fontweight="bold")
    ax.grid(axis="y", alpha=.15)
    ax.set_axisbelow(True)
    fig.suptitle("Barnett Shale: nonlocal matrix supply and fracture transport in a four-continuum model",
                 fontsize=12)
    destination = ROOT / "reports/figures/paper_history_match.png"
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    print("Wrote paper_history_match.png from archived curves and manuscript Table 3.")


if __name__ == "__main__":
    main()
