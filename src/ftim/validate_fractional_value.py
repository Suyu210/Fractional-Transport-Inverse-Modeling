"""End-to-end validation of fractional-memory value under small-sample governance.

This is a development-evidence pipeline. It compares a parsimonious Caputo
relaxation with nested and flexible integer alternatives, runs positive and
negative synthetic controls, and performs an NF-only spatial fractional PDE
profile with common physical parameters frozen from the corrected strict run.
"""

from __future__ import annotations

from .paths import REPOSITORY_ROOT, SOURCE_ROOT, DATA_ROOT, CONFIG_ROOT, OUTPUT_ROOT, result_path
from . import baseline as _module_baseline

import csv
import hashlib
import json
import platform
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy

from .fractional_reduced_model import (
    MODEL_PARAMETER_COUNTS,
    evaluate_prediction,
    fit_reduced_model,
    predict_reduced,
)


ROOT = REPOSITORY_ROOT
PROJECT_ROOT = ROOT
FIELD_FILE = DATA_ROOT / 'barnett_digitized.csv'
PROTOCOL_FILE = CONFIG_ROOT / 'fit_protocol_fractional_value.json'
REGISTRY_FILE = CONFIG_ROOT / 'parameter_registry_fractional_value.json'
PDE_SOLVER_FILE = SOURCE_ROOT / 'baseline.py'
PDE_RESULT_FILE = (
    result_path('barnett_knudsen_fixed_strict_20260815', 'rerun_metrics.json')
)
OUT = OUTPUT_ROOT / 'fractional_value_validation_20260816'





def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_field_data():
    data = np.genfromtxt(FIELD_FILE, delimiter=",", names=True)
    return (np.asarray(data["time_day"], dtype=float),
            np.asarray(data["gas_rate_1e5_m3_day"], dtype=float))


def fit_and_score(model_name, train_t, train_q, validation_t, validation_q,
                  dt_day, custom_starts=None, fixed_alpha=None,
                  max_nfev=500):
    fit = fit_reduced_model(
        model_name, train_t, train_q, dt_day=dt_day,
        fixed_alpha=fixed_alpha, custom_starts=custom_starts,
        max_nfev=max_nfev)
    train_prediction = predict_reduced(
        model_name, fit.raw_parameters, train_t, dt_day, fixed_alpha)
    validation_prediction = (predict_reduced(
        model_name, fit.raw_parameters, validation_t, dt_day, fixed_alpha)
        if np.asarray(validation_t).size else np.array([], dtype=float))
    parameter_count = (2 if model_name == "single_caputo"
                       and fixed_alpha is not None
                       else MODEL_PARAMETER_COUNTS[model_name])
    return fit, {
        "parameters": fit.physical_parameters,
        "optimizer": {
            "success": fit.success,
            "nfev_best": fit.nfev,
            "start_count": fit.start_count,
            "all_runs": fit.all_runs,
        },
        "training": evaluate_prediction(
            train_q, train_prediction, parameter_count),
        "validation": (evaluate_prediction(validation_q, validation_prediction)
                       if validation_prediction.size else None),
    }, train_prediction, validation_prediction


def fit_reduced_evidence(protocol, field_t, field_q):
    dt_day = float(protocol["reduced_model"]["time_step_day"])
    split_day = float(protocol["data"]["primary_split_day"])
    train_mask = field_t <= split_day
    models = ("single_integer", "biexponential_integer", "single_caputo")
    primary = {}
    primary_fits = {}
    primary_predictions = {}
    for model_name in models:
        fit, result, train_prediction, validation_prediction = fit_and_score(
            model_name, field_t[train_mask], field_q[train_mask],
            field_t[~train_mask], field_q[~train_mask], dt_day)
        primary[model_name] = result
        primary_fits[model_name] = fit
        primary_predictions[model_name] = np.r_[
            train_prediction, validation_prediction]
        print(f"[reduced primary] {model_name}: "
              f"alpha={result['parameters'].get('alpha_ke', 1.0):.4f}, "
              f"train log-RMSE={result['training']['log_rmse']:.4f}, "
              f"validation log-RMSE={result['validation']['log_rmse']:.4f}",
              flush=True)

    rolling = []
    oof = {model_name: {"observed": [], "predicted": []}
           for model_name in models}
    prediction_rows = []
    for fold_number, fold in enumerate(
            protocol["data"]["rolling_origin_folds"], start=1):
        train_end = float(fold["train_end_day"])
        validation_end = float(fold["validation_end_day"])
        fold_train = field_t <= train_end
        fold_validation = ((field_t > train_end)
                           & (field_t <= validation_end))
        fold_result = {
            "fold": fold_number,
            "train_end_day": train_end,
            "validation_end_day": validation_end,
            "training_count": int(fold_train.sum()),
            "validation_count": int(fold_validation.sum()),
            "models": {},
        }
        for model_name in models:
            fit, result, _, validation_prediction = fit_and_score(
                model_name, field_t[fold_train], field_q[fold_train],
                field_t[fold_validation], field_q[fold_validation], dt_day)
            fold_result["models"][model_name] = result
            oof[model_name]["observed"].extend(
                field_q[fold_validation].tolist())
            oof[model_name]["predicted"].extend(validation_prediction.tolist())
            for time_day, observed, predicted in zip(
                    field_t[fold_validation], field_q[fold_validation],
                    validation_prediction):
                prediction_rows.append({
                    "fold": fold_number,
                    "train_end_day": train_end,
                    "validation_end_day": validation_end,
                    "model": model_name,
                    "time_day": float(time_day),
                    "observed": float(observed),
                    "predicted": float(predicted),
                })
            print(f"[rolling {fold_number}] {model_name}: "
                  f"validation log-RMSE="
                  f"{result['validation']['log_rmse']:.4f}", flush=True)
        rolling.append(fold_result)

    aggregate = {}
    for model_name, values in oof.items():
        aggregate[model_name] = evaluate_prediction(
            values["observed"], values["predicted"])

    full_data = {}
    for model_name in models:
        fit, result, prediction, _ = fit_and_score(
            model_name, field_t, field_q, np.array([], dtype=float),
            np.array([], dtype=float), dt_day)
        # Empty validation metrics are not meaningful; keep full-data fit only.
        full_data[model_name] = {
            "parameters": result["parameters"],
            "optimizer": result["optimizer"],
            "descriptive": result["training"],
            "prediction": prediction.tolist(),
        }

    return {
        "primary_split_day": split_day,
        "primary": primary,
        "rolling_origin": rolling,
        "rolling_aggregate": aggregate,
        "full_data_descriptive": full_data,
    }, primary_fits, primary_predictions, prediction_rows


def fixed_alpha_profile(field_t, field_q, protocol):
    split = float(protocol["data"]["primary_split_day"])
    mask = field_t <= split
    dt_day = float(protocol["reduced_model"]["time_step_day"])
    profile = []
    for alpha in np.linspace(0.2, 1.0, 17):
        fit, result, _, validation_prediction = fit_and_score(
            "single_caputo", field_t[mask], field_q[mask],
            field_t[~mask], field_q[~mask], dt_day,
            fixed_alpha=float(alpha), max_nfev=300)
        profile.append({
            "alpha_ke": float(alpha),
            "parameters": result["parameters"],
            "training": result["training"],
            "validation": result["validation"],
            "optimizer_success": fit.success,
        })
    minimum = min(profile, key=lambda item: item["training"]["log_sse"])
    return {
        "grid": profile,
        "grid_minimum_alpha": minimum["alpha_ke"],
        "grid_minimum_training_log_sse": minimum["training"]["log_sse"],
        "interpretation": (
            "A broad or boundary-touching profile indicates weak order "
            "identifiability; a sharp interior minimum supports estimability."
        ),
    }


def circular_block_residuals(residuals, rng, block_length):
    residuals = np.asarray(residuals, dtype=float)
    output = []
    while len(output) < residuals.size:
        start = int(rng.integers(0, residuals.size))
        output.extend(residuals[(start + np.arange(block_length))
                                % residuals.size].tolist())
    return np.asarray(output[:residuals.size])


def bootstrap_alpha(field_t, field_q, protocol, primary_caputo_fit):
    split = float(protocol["data"]["primary_split_day"])
    mask = field_t <= split
    times = field_t[mask]
    observed = field_q[mask]
    dt_day = float(protocol["reduced_model"]["time_step_day"])
    replicates = int(protocol["reduced_model"]["bootstrap_replicates"])
    seed = int(protocol["reduced_model"]["random_seed"])
    rng = np.random.default_rng(seed)
    fitted = predict_reduced(
        "single_caputo", primary_caputo_fit.raw_parameters, times, dt_day)
    log_residual = np.log(observed) - np.log(fitted)
    starts = [
        primary_caputo_fit.raw_parameters,
        primary_caputo_fit.raw_parameters + np.array([0.03, -0.05, 0.05]),
    ]
    records = []
    for replicate in range(1, replicates + 1):
        sampled = circular_block_residuals(log_residual, rng, 3)
        synthetic = fitted * np.exp(sampled)
        try:
            fit = fit_reduced_model(
                "single_caputo", times, synthetic, dt_day=dt_day,
                custom_starts=starts, max_nfev=220)
            records.append({
                "replicate": replicate,
                "success": bool(fit.success),
                "alpha_ke": float(fit.physical_parameters["alpha_ke"]),
                "amplitude": float(fit.physical_parameters["amplitude"]),
                "tau_day": float(fit.physical_parameters["tau_day"]),
            })
        except (RuntimeError, ValueError, FloatingPointError) as exc:
            records.append({"replicate": replicate, "success": False,
                            "error": str(exc)})
        if replicate % 20 == 0:
            print(f"[bootstrap] {replicate}/{replicates}", flush=True)
    alpha = np.array([record["alpha_ke"] for record in records
                      if record["success"]], dtype=float)
    return {
        "method": "circular residual block bootstrap on log-rate, block length 3",
        "development_only": True,
        "requested_replicates": replicates,
        "successful_replicates": int(alpha.size),
        "failure_count": int(replicates - alpha.size),
        "alpha_quantiles": {
            "q025": float(np.quantile(alpha, 0.025)),
            "q50": float(np.quantile(alpha, 0.5)),
            "q975": float(np.quantile(alpha, 0.975)),
        },
        "fraction_alpha_below_0_95": float(np.mean(alpha < 0.95)),
        "records": records,
    }


def synthetic_controls(field_t, protocol):
    dt_day = float(protocol["reduced_model"]["time_step_day"])
    replicates = int(protocol["reduced_model"]["synthetic_replicates"])
    seed = int(protocol["reduced_model"]["random_seed"]) + 1
    rng = np.random.default_rng(seed)
    noise_levels = [float(value) for value in
                    protocol["reduced_model"]["synthetic_noise_sigma_log"]]
    primary_noise = float(
        protocol["reduced_model"]["synthetic_primary_noise_sigma_log"])
    scenarios = {
        "positive_fractional": {
            "raw": np.array([np.log(3.0), np.log(90.0), 0.65]),
            "alpha_true": 0.65,
        },
        "negative_integer": {
            "raw": np.array([np.log(3.0), np.log(90.0), 1.0]),
            "alpha_true": 1.0,
        },
    }
    output = {}
    for scenario_name, setup in scenarios.items():
        truth = predict_reduced(
            "single_caputo", setup["raw"], field_t, dt_day)
        level_results = {}
        for sigma_log in noise_levels:
            records = []
            for replicate in range(1, replicates + 1):
                observed = truth * np.exp(rng.normal(
                    0.0, sigma_log, size=field_t.size))
                integer_start = [np.array([np.log(3.0), np.log(90.0)])]
                caputo_starts = [
                    setup["raw"],
                    np.array([np.log(2.8), np.log(120.0), 0.9]),
                ]
                integer_fit = fit_reduced_model(
                    "single_integer", field_t, observed, dt_day=dt_day,
                    custom_starts=integer_start, max_nfev=180)
                caputo_fit = fit_reduced_model(
                    "single_caputo", field_t, observed, dt_day=dt_day,
                    custom_starts=caputo_starts, max_nfev=220)
                integer_prediction = predict_reduced(
                    "single_integer", integer_fit.raw_parameters,
                    field_t, dt_day)
                caputo_prediction = predict_reduced(
                    "single_caputo", caputo_fit.raw_parameters,
                    field_t, dt_day)
                integer_metrics = evaluate_prediction(
                    observed, integer_prediction, 2)
                caputo_metrics = evaluate_prediction(
                    observed, caputo_prediction, 3)
                delta_aicc = caputo_metrics["aicc"] - integer_metrics["aicc"]
                records.append({
                    "replicate": replicate,
                    "integer_success": bool(integer_fit.success),
                    "caputo_success": bool(caputo_fit.success),
                    "alpha_hat": float(
                        caputo_fit.physical_parameters["alpha_ke"]),
                    "alpha_abs_error": float(abs(
                        caputo_fit.physical_parameters["alpha_ke"]
                        - setup["alpha_true"])),
                    "caputo_minus_integer_aicc": float(delta_aicc),
                    "fractional_selected_delta_aicc_le_minus_2": bool(
                        delta_aicc <= -2.0),
                })
            selected = np.array([
                record["fractional_selected_delta_aicc_le_minus_2"]
                for record in records], dtype=bool)
            alpha_error = np.array([record["alpha_abs_error"]
                                    for record in records])
            alpha_hat = np.array([record["alpha_hat"]
                                  for record in records])
            result = {
                "sigma_log": sigma_log,
                "noise_model": (
                    f"multiplicative log-normal sigma={sigma_log}"),
                "replicates": replicates,
                "fit_failure_count": int(sum(
                    not (record["integer_success"]
                         and record["caputo_success"])
                    for record in records)),
                "fractional_selection_rate": float(np.mean(selected)),
                "median_alpha_abs_error": float(np.median(alpha_error)),
                "alpha_hat_quantiles": {
                    "q025": float(np.quantile(alpha_hat, 0.025)),
                    "q50": float(np.quantile(alpha_hat, 0.5)),
                    "q975": float(np.quantile(alpha_hat, 0.975)),
                },
                "records": records,
            }
            level_results[f"sigma_{sigma_log:.2f}"] = result
            print(f"[synthetic] {scenario_name}, sigma={sigma_log:.2f}: "
                  f"selection={np.mean(selected):.3f}, "
                  f"median alpha error={np.median(alpha_error):.3f}",
                  flush=True)
        primary = level_results[f"sigma_{primary_noise:.2f}"]
        output[scenario_name] = {
            "alpha_true": setup["alpha_true"],
            "primary_noise_sigma_log": primary_noise,
            "primary_result": primary,
            "noise_levels": level_results,
        }
    return output


def numerical_convergence(field_t, field_q, protocol):
    split = float(protocol["data"]["primary_split_day"])
    train = field_t <= split
    records = []
    for dt_day in (2.0, 1.0, 0.5):
        fit, result, _, _ = fit_and_score(
            "single_caputo", field_t[train], field_q[train],
            field_t[~train], field_q[~train], dt_day)
        records.append({"dt_day": dt_day, "parameters": result["parameters"],
                        "training": result["training"],
                        "validation": result["validation"],
                        "optimizer_success": fit.success})
    reference = records[-1]
    for record in records:
        record["alpha_difference_from_dt_0_5"] = float(
            record["parameters"]["alpha_ke"]
            - reference["parameters"]["alpha_ke"])
        record["validation_log_rmse_relative_difference_from_dt_0_5"] = float(
            record["validation"]["log_rmse"]
            / reference["validation"]["log_rmse"] - 1.0)
    return records


def pde_predict(solver, parameters, requested_times, *, nf_fractional):
    solve_times = np.unique(np.r_[0.0, requested_times])
    model = solver.FourEquationModel(
        parameters, fractional_pressure=False, fractional_diffusion=False,
        fractional_nf_pressure=nf_fractional)
    _, rate = model.solve(solve_times, max_step=20.0)
    return np.interp(requested_times, solve_times, rate)


def pde_evidence(field_t, field_q, protocol):
    solver = _module_baseline
    prior = json.loads(PDE_RESULT_FILE.read_text(encoding="utf-8"))
    common = solver.Parameters(**prior["integer_parameters"])
    split = float(protocol["data"]["primary_split_day"])
    train = field_t <= split
    baseline = pde_predict(
        solver, replace(common, s_ke=2.0, s_ma=2.0, s_nf=2.0),
        field_t, nf_fractional=False)
    baseline_result = {
        "parameters": asdict(common),
        "training": evaluate_prediction(field_q[train], baseline[train], 3),
        "validation": evaluate_prediction(field_q[~train], baseline[~train]),
        "prediction": baseline.tolist(),
    }

    profile = []
    for order in protocol["pde_nf_profile"]["orders"]:
        parameters = replace(common, s_ke=2.0, s_ma=2.0,
                             s_nf=float(order))
        try:
            prediction = pde_predict(
                solver, parameters, field_t,
                nf_fractional=abs(float(order) - 2.0) > 1.0e-12)
            result = {
                "s_nf": float(order),
                "success": True,
                "training": evaluate_prediction(
                    field_q[train], prediction[train], 4),
                "validation": evaluate_prediction(
                    field_q[~train], prediction[~train]),
                "prediction": prediction.tolist(),
            }
        except (RuntimeError, ValueError, FloatingPointError,
                np.linalg.LinAlgError) as exc:
            result = {"s_nf": float(order), "success": False,
                      "error": str(exc)}
        profile.append(result)
        print(f"[PDE NF profile] s_nf={order}: "
              f"success={result['success']}", flush=True)
    successful = [item for item in profile if item["success"]]
    best = min(successful, key=lambda item: item["training"]["linear_sse"])

    names = ["log10_k_nf0", "log10_phi_nf0",
             "log10_well_index_multiplier"]
    fields = ["k_nf0", "phi_nf0", "well_index_multiplier"]
    base_values = np.array([getattr(common, field) for field in fields])
    relative_step_log10 = 0.03
    sensitivity = np.empty((int(train.sum()), len(fields)), dtype=float)
    for column, field in enumerate(fields):
        plus = replace(common, **{
            field: base_values[column] * 10.0 ** relative_step_log10})
        minus = replace(common, **{
            field: base_values[column] / 10.0 ** relative_step_log10})
        plus_prediction = pde_predict(
            solver, plus, field_t[train], nf_fractional=False)
        minus_prediction = pde_predict(
            solver, minus, field_t[train], nf_fractional=False)
        sensitivity[:, column] = (
            np.log(np.maximum(plus_prediction, 1.0e-12))
            - np.log(np.maximum(minus_prediction, 1.0e-12))
        ) / (2.0 * relative_step_log10)
        print(f"[PDE sensitivity] {field}", flush=True)
    u_matrix, singular_values, vt_matrix = np.linalg.svd(
        sensitivity, full_matrices=False)
    threshold = singular_values[0] * 1.0e-3
    effective_rank = int(np.sum(singular_values > threshold))
    relative_thresholds = (0.001, 0.01, 0.02, 0.05)
    rank_by_threshold = {
        f"relative_{value:g}": int(np.sum(
            singular_values > singular_values[0] * value))
        for value in relative_thresholds
    }
    condition_number = float(
        singular_values[0] / singular_values[-1])
    return {
        "common_parameter_policy": (
            "Frozen at corrected integer calibration; no fractional model "
            "is allowed to recalibrate common parameters."
        ),
        "baseline_integer": baseline_result,
        "nf_only_profile": profile,
        "best_nf_order_by_training_linear_sse": best["s_nf"],
        "sensitivity": {
            "definition": "central derivative of log predicted rate with respect to log10 parameter",
            "parameter_names": names,
            "step_log10": relative_step_log10,
            "matrix": sensitivity.tolist(),
            "singular_values": singular_values.tolist(),
            "singular_values_relative_to_largest": (
                singular_values / singular_values[0]).tolist(),
            "right_singular_vectors": vt_matrix.tolist(),
            "effective_rank_threshold": float(threshold),
            "effective_rank": effective_rank,
            "effective_rank_by_relative_threshold": rank_by_threshold,
            "condition_number": condition_number,
        },
    }


def value_decision(reduced, bootstrap, synthetic, pde):
    aggregate = reduced["rolling_aggregate"]
    caputo_log = aggregate["single_caputo"]["log_rmse"]
    single_log = aggregate["single_integer"]["log_rmse"]
    biexp_log = aggregate["biexponential_integer"]["log_rmse"]
    primary = reduced["primary"]
    caputo_aicc = primary["single_caputo"]["training"]["aicc"]
    biexp_aicc = primary["biexponential_integer"]["training"]["aicc"]
    field_gate = bool(
        caputo_log < single_log and caputo_log < biexp_log
        and caputo_aicc <= biexp_aicc + 2.0)
    positive = synthetic["positive_fractional"]["primary_result"]
    negative = synthetic["negative_integer"]["primary_result"]
    positive_gate = bool(
        positive["fractional_selection_rate"] >= 0.8
        and positive["median_alpha_abs_error"] <= 0.1)
    negative_gate = bool(
        negative["fractional_selection_rate"] <= 0.1)
    pde_best = min(
        (item for item in pde["nf_only_profile"] if item["success"]),
        key=lambda item: item["training"]["linear_sse"])
    pde_integer = pde["baseline_integer"]
    pde_gain = (
        pde_integer["validation"]["linear_rmse"]
        - pde_best["validation"]["linear_rmse"]
    ) / pde_integer["validation"]["linear_rmse"]
    pde_aicc_gain = (
        pde_integer["training"]["aicc"]
        - pde_best["training"]["aicc"])
    pde_gate = bool(pde_gain >= 0.05 and pde_aicc_gain >= 2.0
                    and pde_best["s_nf"] < 1.95)
    all_development_gates = bool(field_gate and positive_gate and negative_gate)
    return {
        "field_reduced_model_gate": field_gate,
        "field_rolling_log_rmse": {
            "single_integer": single_log,
            "biexponential_integer": biexp_log,
            "single_caputo": caputo_log,
        },
        "primary_caputo_minus_biexponential_aicc": float(
            caputo_aicc - biexp_aicc),
        "bootstrap_fraction_alpha_below_0_95": bootstrap[
            "fraction_alpha_below_0_95"],
        "synthetic_positive_gate": positive_gate,
        "synthetic_negative_gate": negative_gate,
        "pde_nf_only_gate": pde_gate,
        "pde_nf_only_validation_relative_gain": float(pde_gain),
        "pde_integer_minus_nf_best_aicc": float(pde_aicc_gain),
        "development_evidence_gate": all_development_gates,
        "judgement": (
            "fractional_time_memory_has_development-stage predictive and "
            "parsimonious value" if all_development_gates else
            "fractional value is not robustly supported under all "
            "development gates"
        ),
        "physical_confirmation": (
            "not established; requires a new well, a genuinely future time "
            "window, pressure/transient data, or independent pore-scale evidence"
        ),
    }


def write_csv(path, rows, fieldnames):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def make_plots(field_t, field_q, reduced, primary_predictions,
               profile, synthetic, out):
    split = reduced["primary_split_day"]
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    train = field_t <= split
    ax.scatter(field_t[train], field_q[train], color="#202020", s=38,
               label="Development fit observations", zorder=3)
    ax.scatter(field_t[~train], field_q[~train], facecolors="white",
               edgecolors="#202020", s=46,
               label="Post-800 development check", zorder=3)
    colors = {"single_integer": "#4878A8",
              "biexponential_integer": "#D65F5F",
              "single_caputo": "#2A9D6F"}
    labels = {"single_integer": "Single exponential (k=2)",
              "biexponential_integer": "Bi-exponential (k=4)",
              "single_caputo": "Single Caputo (k=3)"}
    for model_name, prediction in primary_predictions.items():
        ax.plot(field_t, prediction, marker="o", markersize=3,
                color=colors[model_name], label=labels[model_name])
    ax.axvline(split, color="#777777", linestyle="--", linewidth=1)
    ax.set(xlabel="Time (day)", ylabel="Gas rate (1e5 m3/day)",
           title="Primary split: reduced-model comparison")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "reduced_primary_comparison.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    alpha = [item["alpha_ke"] for item in profile["grid"]]
    sse = [item["training"]["log_sse"] for item in profile["grid"]]
    ax.plot(alpha, sse, marker="o", color="#2A9D6F")
    ax.axvline(1.0, color="#777777", linestyle="--", label="Integer limit")
    ax.set(xlabel="Fixed Caputo order alpha", ylabel="Training log-SSE",
           title="Order profile on observations through day 800")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "alpha_profile.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    positive = [item["alpha_hat"] for item in
                synthetic["positive_fractional"]["primary_result"]["records"]]
    negative = [item["alpha_hat"] for item in
                synthetic["negative_integer"]["primary_result"]["records"]]
    bins = np.linspace(0.2, 1.0, 21)
    ax.hist(positive, bins=bins, alpha=0.65, color="#2A9D6F",
            label="True alpha=0.65")
    ax.hist(negative, bins=bins, alpha=0.55, color="#4878A8",
            label="True alpha=1.00")
    ax.set(xlabel="Estimated alpha", ylabel="Replicates",
           title="Synthetic positive and negative controls")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "synthetic_alpha_recovery.png", dpi=180)
    plt.close(fig)


def main():
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(PROTOCOL_FILE.read_text(encoding="utf-8"))
    registry = json.loads(REGISTRY_FILE.read_text(encoding="utf-8"))
    field_t, field_q = load_field_data()

    reduced, primary_fits, primary_predictions, rolling_rows = (
        fit_reduced_evidence(protocol, field_t, field_q))
    profile = fixed_alpha_profile(field_t, field_q, protocol)
    bootstrap = bootstrap_alpha(
        field_t, field_q, protocol, primary_fits["single_caputo"])
    synthetic = synthetic_controls(field_t, protocol)
    convergence = numerical_convergence(field_t, field_q, protocol)
    pde = pde_evidence(field_t, field_q, protocol)
    decision = value_decision(reduced, bootstrap, synthetic, pde)

    results = {
        "status": "complete_development_validation",
        "protocol": protocol,
        "parameter_registry": registry,
        "data_audit": {
            "observation_count": int(field_t.size),
            "primary_training_count": int(np.sum(
                field_t <= protocol["data"]["primary_split_day"])),
            "primary_post_split_count": int(np.sum(
                field_t > protocol["data"]["primary_split_day"])),
            "source_note": (
                "Digitized approximate Barnett Fig. 4.9(b) series; all 25 "
                "points have informed development and are not confirmatory data."
            ),
        },
        "reduced_model_evidence": reduced,
        "alpha_profile": profile,
        "bootstrap": bootstrap,
        "synthetic_controls": synthetic,
        "numerical_convergence": convergence,
        "pde_evidence": pde,
        "value_decision": decision,
        "provenance": {
            "created_local": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_seconds": float(time.perf_counter() - started),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "files_sha256": {
                path.name: sha256(path) for path in (
                    FIELD_FILE, PROTOCOL_FILE, REGISTRY_FILE,
                    PDE_SOLVER_FILE, PDE_RESULT_FILE,
                    Path(__file__).resolve(),
                    SOURCE_ROOT / 'fractional_reduced_model.py')
            },
        },
    }
    (OUT / "validation_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(
        OUT / "rolling_predictions.csv", rolling_rows,
        ["fold", "train_end_day", "validation_end_day", "model",
         "time_day", "observed", "predicted"])
    profile_rows = []
    for item in profile["grid"]:
        profile_rows.append({
            "alpha_ke": item["alpha_ke"],
            "amplitude": item["parameters"]["amplitude"],
            "tau_day": item["parameters"]["tau_day"],
            "training_log_sse": item["training"]["log_sse"],
            "training_log_rmse": item["training"]["log_rmse"],
            "training_aicc_k2_fixed_alpha": item["training"]["aicc"],
            "validation_log_rmse": item["validation"]["log_rmse"],
        })
    write_csv(
        OUT / "alpha_profile.csv", profile_rows,
        list(profile_rows[0].keys()))
    pde_rows = []
    for item in pde["nf_only_profile"]:
        row = {"s_nf": item["s_nf"], "success": item["success"]}
        if item["success"]:
            row.update({
                "training_linear_rmse": item["training"]["linear_rmse"],
                "training_log_rmse": item["training"]["log_rmse"],
                "training_aicc_k4": item["training"]["aicc"],
                "validation_linear_rmse": item["validation"]["linear_rmse"],
                "validation_log_rmse": item["validation"]["log_rmse"],
            })
        pde_rows.append(row)
    write_csv(OUT / "pde_nf_profile.csv", pde_rows,
              sorted({key for row in pde_rows for key in row}))
    sensitivity_rows = []
    for time_day, row in zip(
            field_t[field_t <= protocol["data"]["primary_split_day"]],
            pde["sensitivity"]["matrix"]):
        sensitivity_rows.append({
            "time_day": float(time_day),
            **dict(zip(pde["sensitivity"]["parameter_names"], row)),
        })
    write_csv(OUT / "pde_common_sensitivity.csv", sensitivity_rows,
              list(sensitivity_rows[0].keys()))
    make_plots(field_t, field_q, reduced, primary_predictions,
               profile, synthetic, OUT)
    print(json.dumps(decision, ensure_ascii=False, indent=2), flush=True)
    print(f"Wrote validation package to {OUT}", flush=True)


if __name__ == "__main__":
    from argparse import ArgumentParser
    ArgumentParser(description=__doc__).parse_args()
    main()
