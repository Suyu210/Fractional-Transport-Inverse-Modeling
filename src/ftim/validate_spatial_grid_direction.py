"""Resource-bounded grid study for the NF spatial-fractional direction."""

from __future__ import annotations

from .paths import REPOSITORY_ROOT, SOURCE_ROOT, DATA_ROOT, CONFIG_ROOT, OUTPUT_ROOT, result_path
from . import baseline as _module_baseline

import csv
import hashlib
import json
import platform
import sys
import time
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.special import erf


ROOT = REPOSITORY_ROOT
SOLVER_FILE = SOURCE_ROOT / 'baseline.py'
FIELD_FILE = DATA_ROOT / 'barnett_digitized.csv'
COMMON_RESULT_FILE = (
    result_path('barnett_knudsen_fixed_strict_20260815', 'rerun_metrics.json')
)
PROTOCOL_FILE = CONFIG_ROOT / 'spatial_grid_direction_protocol.json'
OUT = OUTPUT_ROOT / 'spatial_grid_direction_20260816'
CHECKPOINT_FILE = OUT / "production_checkpoint.json"





def sha256(path: Path):
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def load_field_data():
    data = np.genfromtxt(FIELD_FILE, delimiter=",", names=True)
    return (np.asarray(data["time_day"], dtype=float),
            np.asarray(data["gas_rate_1e5_m3_day"], dtype=float))


def residual_metrics(observed, predicted):
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    residual = predicted - observed
    log_residual = np.log(np.maximum(predicted, 1.0e-12)) - np.log(observed)
    return {
        "sample_count": int(observed.size),
        "linear_sse": float(residual @ residual),
        "linear_rmse": float(np.sqrt(np.mean(residual ** 2))),
        "mae": float(np.mean(np.abs(residual))),
        "log_rmse": float(np.sqrt(np.mean(log_residual ** 2))),
    }


def grid_key(nx, ny, order):
    return f"{int(nx)}x{int(ny)}_s{float(order):.2f}"


def cell_average_gaussian(count, length, scale, center=None):
    """Exact cell averages of exp(-(x-center)^2/(2*scale^2))."""
    if count < 2 or length <= 0.0 or scale <= 0.0:
        raise ValueError("count >= 2 and positive length/scale are required")
    center = float(length / 2.0 if center is None else center)
    edges = np.linspace(0.0, length, count + 1)
    normalized = (edges - center) / (np.sqrt(2.0) * scale)
    integral = (scale * np.sqrt(np.pi / 2.0)
                * (erf(normalized[1:]) - erf(normalized[:-1])))
    return integral / (length / count)


def operator_screen(solver, base, protocol):
    records = []
    settings = protocol["operator_screen"]
    reference_length = np.sqrt(base.lx * base.ly)
    for order in settings["orders"]:
        for scale in settings["gaussian_scales_m"]:
            for grid in settings["grids"]:
                nx, ny = int(grid["nx"]), int(grid["ny"])
                parameters = replace(base, nx=nx, ny=ny, s_nf=float(order))
                x_average = cell_average_gaussian(nx, base.lx, float(scale))
                y_average = cell_average_gaussian(ny, base.ly, float(scale))
                perturbation = np.outer(x_average, y_average)
                coefficient = np.ones_like(perturbation)
                ordinary = solver.ordinary_divergence(
                    perturbation, coefficient,
                    parameters.lx / nx, parameters.ly / ny)
                fractional = solver.RieszFlux(
                    parameters).divergence_of_fractional_gradient(
                        perturbation,
                        coefficient * reference_length ** (float(order) - 2.0),
                        float(order))
                cell_area = parameters.lx / nx * parameters.ly / ny
                ordinary_l1 = float(np.sum(np.abs(ordinary)) * cell_area)
                difference_l1 = float(
                    np.sum(np.abs(fractional - ordinary)) * cell_area)
                records.append({
                    "nx": nx,
                    "ny": ny,
                    "state_count_if_four_domain": int(4 * nx * ny),
                    "dx_m": float(parameters.lx / nx),
                    "dy_m": float(parameters.ly / ny),
                    "scale_m": float(scale),
                    "cells_per_scale_x": float(scale / (parameters.lx / nx)),
                    "cells_per_scale_y": float(scale / (parameters.ly / ny)),
                    "s_nf": float(order),
                    "fractional_integer_operator_contrast_l1": float(
                        difference_l1 / max(ordinary_l1, 1.0e-300)),
                    "ordinary_conservation_residual": float(
                        abs(np.sum(ordinary) * cell_area)),
                    "fractional_conservation_residual": float(
                        abs(np.sum(fractional) * cell_area)),
                })
    finest = settings["grids"][-1]
    current = settings["grids"][0]
    summaries = []
    for order in settings["orders"]:
        for scale in settings["gaussian_scales_m"]:
            subset = [item for item in records
                      if item["s_nf"] == float(order)
                      and item["scale_m"] == float(scale)]
            current_item = next(
                item for item in subset
                if item["nx"] == current["nx"]
                and item["ny"] == current["ny"])
            finest_item = next(
                item for item in subset
                if item["nx"] == finest["nx"]
                and item["ny"] == finest["ny"])
            contrast_current = current_item[
                "fractional_integer_operator_contrast_l1"]
            contrast_finest = finest_item[
                "fractional_integer_operator_contrast_l1"]
            summaries.append({
                "s_nf": float(order),
                "scale_m": float(scale),
                "current_contrast": contrast_current,
                "finest_contrast": contrast_finest,
                "current_underestimation_relative_to_finest": float(
                    (contrast_finest - contrast_current)
                    / max(abs(contrast_finest), 1.0e-300)),
            })
    threshold = protocol["direction_gates"][
        "operator_current_to_finest_relative_change_min"]
    material = [item for item in summaries
                if abs(item["current_underestimation_relative_to_finest"])
                >= threshold]
    return {
        "definition": (
            "L1 norm of fractional-minus-integer divergence divided by the "
            "integer divergence L1 norm for a cell-averaged Gaussian field"
        ),
        "records": records,
        "current_vs_finest": summaries,
        "material_grid_sensitivity_threshold": float(threshold),
        "material_case_count": len(material),
        "case_count": len(summaries),
        "small_scale_operator_grid_sensitive": bool(material),
    }


def pde_prediction(solver, parameters, field_t, order, max_step_day):
    solve_times = np.unique(np.r_[0.0, field_t])
    model = solver.FourEquationModel(
        replace(parameters, s_ke=2.0, s_ma=2.0, s_nf=float(order)),
        fractional_pressure=False, fractional_diffusion=False,
        fractional_nf_pressure=abs(float(order) - 2.0) > 1.0e-12)
    states, rates = model.solve(solve_times, max_step=float(max_step_day))
    return np.interp(field_t, solve_times, rates), states.shape


def checkpoint_hashes():
    return {
        "protocol_sha256": sha256(PROTOCOL_FILE),
        "solver_sha256": sha256(SOLVER_FILE),
        "common_sha256": sha256(COMMON_RESULT_FILE),
        "field_sha256": sha256(FIELD_FILE),
        "driver_sha256": sha256(Path(__file__).resolve()),
    }


def load_checkpoint():
    if not CHECKPOINT_FILE.exists():
        return {}
    content = json.loads(CHECKPOINT_FILE.read_text(encoding="utf-8"))
    if any(content.get(key) != value
           for key, value in checkpoint_hashes().items()):
        return {}
    return content.get("records", {})


def write_checkpoint(records):
    CHECKPOINT_FILE.write_text(json.dumps({
        **checkpoint_hashes(),
        "records": records,
    }, indent=2), encoding="utf-8")


def production_screen(solver, base, field_t, field_q, protocol):
    settings = protocol["production_screen"]
    requests = []
    for grid in settings["grids"]:
        for order in settings["orders_each_grid"]:
            requests.append((int(grid["nx"]), int(grid["ny"]), float(order)))
    for grid in settings["extreme_order_grids"]:
        requests.append((int(grid["nx"]), int(grid["ny"]),
                         float(settings["extreme_order"])))
    records_by_key = load_checkpoint()
    train = field_t <= 800.0
    stopped = []
    for nx, ny, order in requests:
        key = grid_key(nx, ny, order)
        if key in records_by_key:
            print(f"[grid resume] {key}", flush=True)
            continue
        state_count = 4 * nx * ny
        if state_count > int(settings["maximum_state_count"]):
            stopped.append({"key": key, "reason": "maximum_state_count"})
            continue
        parameters = replace(base, nx=nx, ny=ny)
        started = time.perf_counter()
        try:
            prediction, state_shape = pde_prediction(
                solver, parameters, field_t, order,
                settings["max_step_day"])
            elapsed = time.perf_counter() - started
            record = {
                "key": key,
                "success": True,
                "nx": nx,
                "ny": ny,
                "state_count": state_count,
                "dx_m": float(parameters.lx / nx),
                "dy_m": float(parameters.ly / ny),
                "effective_cell_length_m": float(np.sqrt(
                    parameters.lx / nx * parameters.ly / ny)),
                "s_nf": order,
                "elapsed_seconds": float(elapsed),
                "solver_state_array_shape": list(state_shape),
                "training": residual_metrics(field_q[train], prediction[train]),
                "validation": residual_metrics(
                    field_q[~train], prediction[~train]),
                "all_data": residual_metrics(field_q, prediction),
                "prediction": prediction.tolist(),
            }
        except (RuntimeError, ValueError, FloatingPointError,
                np.linalg.LinAlgError) as exc:
            elapsed = time.perf_counter() - started
            record = {"key": key, "success": False, "nx": nx, "ny": ny,
                      "state_count": state_count, "s_nf": order,
                      "elapsed_seconds": float(elapsed), "error": str(exc)}
        records_by_key[key] = record
        write_checkpoint(records_by_key)
        print(f"[grid solve] {key}: success={record['success']}, "
              f"seconds={elapsed:.1f}", flush=True)
        if elapsed > float(settings["per_solve_soft_stop_seconds"]):
            current_index = settings["grids"].index(
                next(item for item in settings["grids"]
                     if item["nx"] == nx and item["ny"] == ny))
            for finer in settings["grids"][current_index + 1:]:
                stopped.append({
                    "grid": finer,
                    "reason": "previous_grid_exceeded_per_solve_soft_stop",
                })
            break
    successful = [item for item in records_by_key.values()
                  if item.get("success")]
    return successful, stopped


def analyze_production(records, field_q, protocol):
    settings = protocol["production_screen"]
    grids = [(int(item["nx"]), int(item["ny"]))
             for item in settings["grids"]]
    comparisons = []
    by_key = {item["key"]: item for item in records}
    for nx, ny in grids:
        integer = by_key.get(grid_key(nx, ny, 2.0))
        if integer is None:
            continue
        for order in (1.5, 1.2):
            fractional = by_key.get(grid_key(nx, ny, order))
            if fractional is None:
                continue
            integer_prediction = np.asarray(integer["prediction"])
            fractional_prediction = np.asarray(fractional["prediction"])
            difference = fractional_prediction - integer_prediction
            validation_improvement = (
                integer["validation"]["linear_rmse"]
                - fractional["validation"]["linear_rmse"]
            ) / integer["validation"]["linear_rmse"]
            comparisons.append({
                "nx": nx,
                "ny": ny,
                "s_nf": order,
                "relative_l2_fractional_integer_curve_contrast": float(
                    np.linalg.norm(difference)
                    / max(np.linalg.norm(integer_prediction), 1.0e-300)),
                "max_absolute_rate_contrast": float(np.max(np.abs(difference))),
                "max_contrast_fraction_of_mean_observed_rate": float(
                    np.max(np.abs(difference)) / np.mean(field_q)),
                "validation_rmse_relative_improvement": float(
                    validation_improvement),
                "integer_elapsed_seconds": integer["elapsed_seconds"],
                "fractional_elapsed_seconds": fractional["elapsed_seconds"],
            })
    integer_records = [by_key[grid_key(nx, ny, 2.0)]
                       for nx, ny in grids
                       if grid_key(nx, ny, 2.0) in by_key]
    finest_integer = integer_records[-1]
    previous_integer = integer_records[-2] if len(integer_records) > 1 else None
    integer_grid_shift = None
    if previous_integer is not None:
        fine_prediction = np.asarray(finest_integer["prediction"])
        previous_prediction = np.asarray(previous_integer["prediction"])
        integer_grid_shift = float(
            np.linalg.norm(fine_prediction - previous_prediction)
            / max(np.linalg.norm(fine_prediction), 1.0e-300))
    finest_grid = (finest_integer["nx"], finest_integer["ny"])
    finest_comparisons = [item for item in comparisons
                          if (item["nx"], item["ny"]) == finest_grid]
    moderate = next(item for item in finest_comparisons
                    if item["s_nf"] == 1.5)
    gates = protocol["direction_gates"]
    detectability = bool(
        moderate["relative_l2_fractional_integer_curve_contrast"]
        >= gates["production_curve_relative_l2_min"])
    predictive = bool(
        moderate["validation_rmse_relative_improvement"]
        >= gates["validation_rmse_relative_improvement_min"])
    signal_ratio = float(
        moderate["relative_l2_fractional_integer_curve_contrast"]
        / max(integer_grid_shift or 0.0, 1.0e-300))
    over_grid_shift = bool(
        signal_ratio
        >= gates["fractional_signal_over_integer_grid_shift_min"])
    production_value = bool(detectability and (predictive or over_grid_shift))

    runtime_records = [item for item in records if item["s_nf"] == 2.0]
    state_counts = np.array([item["state_count"] for item in runtime_records],
                            dtype=float)
    elapsed = np.array([item["elapsed_seconds"] for item in runtime_records],
                       dtype=float)
    exponent = (float(np.polyfit(np.log(state_counts), np.log(elapsed), 1)[0])
                if len(runtime_records) >= 2 else None)
    return {
        "comparisons": comparisons,
        "finest_completed_grid": {"nx": finest_grid[0], "ny": finest_grid[1]},
        "integer_relative_l2_shift_previous_to_finest": integer_grid_shift,
        "finest_s1_5_signal_over_integer_grid_shift": signal_ratio,
        "production_curve_detectability_gate": detectability,
        "validation_predictive_gate": predictive,
        "signal_over_grid_shift_gate": over_grid_shift,
        "bruteforce_production_refinement_value_gate": production_value,
        "integer_runtime_power_exponent_vs_state_count": exponent,
    }


def direction_decision(operator, production):
    operator_sensitive = operator["small_scale_operator_grid_sensitive"]
    production_value = production[
        "bruteforce_production_refinement_value_gate"]
    if production_value:
        judgement = "finer_full_pde_grid_has_directional_value"
        action = "Continue a formal grid-convergence study before recalibration."
    elif operator_sensitive:
        judgement = (
            "small_scale_operator_is_grid_sensitive_but_bruteforce_full_pde_"
            "refinement_has_no_current_output_value")
        action = (
            "Do not brute-force a much denser full-domain PDE now; test a "
            "truncated/tempered NF kernel or subgrid closure with local data.")
    else:
        judgement = "no_directional_value_from_spatial_grid_refinement"
        action = "Keep the current grid for this hypothesis and prioritize data."
    return {
        "small_scale_operator_grid_sensitive": operator_sensitive,
        "bruteforce_production_refinement_value": production_value,
        "judgement": judgement,
        "recommended_action": action,
        "evidence_level": "directional development evidence",
    }


def write_csv(path, rows):
    fields = sorted({field for row in rows for field in row})
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def make_plots(production_records, production, operator, field_t, field_q):
    by_key = {item["key"]: item for item in production_records}
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.scatter(field_t, field_q, color="#202020", s=34,
               label="Digitized observations", zorder=3)
    colors = {"10x6": "#4878A8", "15x9": "#2A9D6F"}
    for label in ("10x6", "15x9"):
        nx, ny = (int(value) for value in label.split("x"))
        for order, style in ((2.0, "-"), (1.5, "--")):
            item = by_key.get(grid_key(nx, ny, order))
            if item is None:
                continue
            ax.plot(field_t, item["prediction"], color=colors[label],
                    linestyle=style,
                    label=f"{label}, s_nf={order:g}")
    ax.set(xlabel="Time (day)", ylabel="Gas rate (1e5 m3/day)",
           title="Grid refinement and NF fractional production response")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "production_grid_comparison.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    for order in (1.2, 1.5, 1.8):
        rows = [item for item in operator["current_vs_finest"]
                if item["s_nf"] == order]
        ax.plot([item["scale_m"] for item in rows],
                [100.0 * item["current_underestimation_relative_to_finest"]
                 for item in rows], marker="o", label=f"s_nf={order:g}")
    ax.axhline(10.0, color="#777777", linestyle="--", linewidth=1,
               label="10% materiality threshold")
    ax.set(xlabel="Gaussian physical scale (m)",
           ylabel="10x6 underestimation vs 160x96 (%)",
           title="Grid sensitivity of the isolated NF operator")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "operator_grid_sensitivity.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    integer = sorted((item for item in production_records
                      if item["s_nf"] == 2.0),
                     key=lambda item: item["state_count"])
    ax.loglog([item["state_count"] for item in integer],
              [item["elapsed_seconds"] for item in integer],
              marker="o", color="#D65F5F")
    ax.set(xlabel="Four-domain state count", ylabel="Solve time (s)",
           title="Observed cost of full PDE grid refinement")
    fig.tight_layout()
    fig.savefig(OUT / "grid_runtime_scaling.png", dpi=180)
    plt.close(fig)


def main():
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(PROTOCOL_FILE.read_text(encoding="utf-8"))
    prior = json.loads(COMMON_RESULT_FILE.read_text(encoding="utf-8"))
    solver = _module_baseline
    base = solver.Parameters(**prior["integer_parameters"])
    field_t, field_q = load_field_data()

    operator = operator_screen(solver, base, protocol)
    production_records, stopped = production_screen(
        solver, base, field_t, field_q, protocol)
    production = analyze_production(
        production_records, field_q, protocol)
    decision = direction_decision(operator, production)
    results = {
        "status": "complete_directional_grid_screen",
        "protocol": protocol,
        "data_note": (
            "All Barnett observations are development data; common parameters "
            "were calibrated at 10x6 and are frozen here."),
        "operator_screen": operator,
        "production_screen": {
            "records": production_records,
            "resource_stops": stopped,
            "analysis": production,
        },
        "direction_decision": decision,
        "limitations": [
            "The 15x9 endpoint is a resource-bounded screen, not a converged grid.",
            "Common parameters were calibrated at 10x6, so cross-grid fit changes combine discretization and calibration transfer.",
            "A global reflected Riesz operator is not equivalent to a physically truncated small-scale fractional kernel.",
            "Single-well production can remain insensitive even when the isolated spatial operator is grid-sensitive."
        ],
        "provenance": {
            "created_local": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_seconds": float(time.perf_counter() - started),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "files_sha256": {path.name: sha256(path) for path in (
                SOLVER_FILE, FIELD_FILE, COMMON_RESULT_FILE, PROTOCOL_FILE,
                Path(__file__).resolve())},
        },
    }
    result_file = OUT / "grid_direction_results.json"
    result_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_csv(OUT / "operator_grid_screen.csv", operator["records"])
    write_csv(OUT / "production_grid_runs.csv", production_records)
    write_csv(OUT / "production_fractional_contrasts.csv",
              production["comparisons"])
    make_plots(production_records, production, operator, field_t, field_q)
    print(json.dumps(decision, indent=2), flush=True)
    print(f"Wrote {result_file}", flush=True)


if __name__ == "__main__":
    from argparse import ArgumentParser
    ArgumentParser(description=__doc__).parse_args()
    main()
