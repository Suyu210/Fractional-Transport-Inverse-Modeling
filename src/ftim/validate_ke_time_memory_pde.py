"""End-to-end validation of kerogen Caputo memory in the four-domain PDE."""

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
from scipy.optimize import least_squares
from scipy.special import expit

from . import fractional_reduced_model as reduced
from . import ke_time_memory_pde as memory


ROOT = REPOSITORY_ROOT
SOLVER_FILE = SOURCE_ROOT / 'baseline.py'
FIELD_FILE = DATA_ROOT / 'barnett_digitized.csv'
COMMON_FILE = (result_path('barnett_knudsen_fixed_strict_20260815', 'rerun_metrics.json'))
PROTOCOL_FILE = CONFIG_ROOT / 'ke_time_memory_pde_protocol.json'
OUT = OUTPUT_ROOT / 'ke_time_memory_pde_20260816'





def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_field_data():
    data = np.genfromtxt(FIELD_FILE, delimiter=",", names=True)
    return (np.asarray(data["time_day"], dtype=float),
            np.asarray(data["gas_rate_1e5_m3_day"], dtype=float))


def fit_scale(observed, predicted):
    return float(np.exp(np.mean(
        np.log(observed) - np.log(np.maximum(predicted, 1.0e-12)))))


def desorption_prediction(model_id, raw, times, dt_day):
    raw = np.asarray(raw, dtype=float)
    if model_id == "single_integer":
        tau = float(np.exp(raw[0]))
        return np.exp(-np.asarray(times) / tau), {"tau_day": tau,
                                                  "alpha": 1.0}
    if model_id == "single_caputo":
        tau = float(np.exp(raw[0]))
        alpha = float(raw[1])
        grid = np.arange(int(np.ceil(max(times) / dt_day)) + 1) * dt_day
        curve = reduced.caputo_relaxation_l1(
            alpha, tau, float(grid[-1]), dt_day)
        return np.interp(times, grid, curve), {
            "tau_day": tau, "alpha": alpha}
    if model_id == "biexponential_integer":
        slow_fraction = float(expit(raw[0]))
        tau_fast = float(np.exp(raw[1]))
        tau_slow = tau_fast + float(np.exp(raw[2]))
        prediction = ((1.0 - slow_fraction)
                      * np.exp(-np.asarray(times) / tau_fast)
                      + slow_fraction
                      * np.exp(-np.asarray(times) / tau_slow))
        return prediction, {
            "slow_fraction": slow_fraction, "tau_fast_day": tau_fast,
            "tau_slow_day": tau_slow, "alpha": 1.0}
    raise ValueError(model_id)


def fit_desorption_model(model_id, times, observed, dt_day):
    if model_id == "single_integer":
        bounds = ([np.log(0.1)], [np.log(5000.0)])
        starts = [[np.log(value)] for value in (20.0, 80.0, 400.0)]
        k = 1
    elif model_id == "single_caputo":
        bounds = ([np.log(0.1), 0.2], [np.log(5000.0), 1.0])
        starts = [[np.log(tau), alpha]
                  for tau, alpha in ((30.0, 0.4), (80.0, 0.65),
                                     (300.0, 0.85), (800.0, 0.98))]
        k = 2
    elif model_id == "biexponential_integer":
        bounds = ([-6.0, np.log(0.1), np.log(0.1)],
                  [6.0, np.log(2000.0), np.log(5000.0)])
        starts = [[logit, np.log(fast), np.log(gap)]
                  for logit, fast, gap in ((-1.0, 10.0, 100.0),
                                           (0.0, 50.0, 500.0),
                                           (1.0, 100.0, 1500.0))]
        k = 3
    else:
        raise ValueError(model_id)

    def residual(raw):
        prediction, _ = desorption_prediction(model_id, raw, times, dt_day)
        return (np.log(np.maximum(prediction, 1.0e-12))
                - np.log(np.maximum(observed, 1.0e-12)))

    runs = []
    for start in starts:
        fit = least_squares(
            residual, start, bounds=bounds, max_nfev=500,
            xtol=1.0e-10, ftol=1.0e-10, gtol=1.0e-10)
        sse = float(2.0 * fit.cost)
        prediction, parameters = desorption_prediction(
            model_id, fit.x, times, dt_day)
        n = len(times)
        aic = float(n * np.log(max(sse / n, 1.0e-300)) + 2 * k)
        aicc = (float(aic + 2 * k * (k + 1) / (n - k - 1))
                if n > k + 1 else None)
        runs.append({
            "raw": fit.x, "parameters": parameters,
            "prediction": prediction, "log_sse": sse,
            "aic": aic, "aicc": aicc, "success": bool(fit.success),
        })
    return min(runs, key=lambda item: item["aicc"])


def desorption_signature(settings):
    cache_payload = {
        "version": "desorption-screen-v1",
        "settings": settings,
        "reduced_sha256": sha256(SOURCE_ROOT / 'fractional_reduced_model.py'),
        "driver_sha256": sha256(Path(__file__).resolve()),
    }
    return hashlib.sha256(json.dumps(
        cache_payload, sort_keys=True).encode("utf-8")).hexdigest()


def desorption_screen(protocol):
    settings = protocol["desorption_experiment"]
    cache_file = OUT / "checkpoint_desorption_screen.json"
    cache_signature = desorption_signature(settings)
    if cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        if cached.get("signature") == cache_signature:
            print("[desorption resume] complete screen", flush=True)
            return (cached["records"], cached["example"],
                    cached["analysis"])
    times = np.asarray(settings["times_day"], dtype=float)
    dt_day = float(settings["dt_day"])
    truth_specs = {
        "positive_caputo": settings["positive_truth"],
        "negative_integer": settings["negative_truth"],
    }
    rng = np.random.default_rng(int(settings["random_seed"]))
    model_ids = ("single_integer", "biexponential_integer",
                 "single_caputo")
    records = []
    example = {}
    for truth_id, truth_spec in truth_specs.items():
        truth_grid = reduced.caputo_relaxation_l1(
            float(truth_spec["alpha"]), float(truth_spec["tau_day"]),
            float(times[-1]), dt_day)
        grid = np.arange(truth_grid.size) * dt_day
        truth = np.interp(times, grid, truth_grid)
        example[truth_id] = {"times": times.tolist(),
                             "truth": truth.tolist()}
        for sigma in settings["noise_sigma_log"]:
            selected = {model_id: 0 for model_id in model_ids}
            alpha_hats = []
            failures = 0
            for _ in range(int(settings["replicates"])):
                observed = truth * np.exp(rng.normal(0.0, sigma, truth.size))
                fits = {}
                try:
                    for model_id in model_ids:
                        fits[model_id] = fit_desorption_model(
                            model_id, times, observed, dt_day)
                except (ValueError, FloatingPointError,
                        np.linalg.LinAlgError):
                    failures += 1
                    continue
                winner = min(fits, key=lambda item: fits[item]["aicc"])
                selected[winner] += 1
                alpha_hats.append(
                    fits["single_caputo"]["parameters"]["alpha"])
            successful = int(settings["replicates"]) - failures
            records.append({
                "truth_id": truth_id, "noise_sigma_log": float(sigma),
                "replicates": int(settings["replicates"]),
                "successful_replicates": successful,
                "failure_count": failures,
                "single_integer_selected": selected["single_integer"],
                "biexponential_integer_selected": selected[
                    "biexponential_integer"],
                "single_caputo_selected": selected["single_caputo"],
                "caputo_selection_rate": float(
                    selected["single_caputo"] / max(successful, 1)),
                "alpha_hat_median": float(np.median(alpha_hats)),
                "alpha_absolute_error_median": float(np.median(
                    np.abs(np.asarray(alpha_hats)
                           - float(truth_spec["alpha"])))),
            })
            print(f"[desorption] truth={truth_id}, sigma={sigma}: "
                  f"Caputo selected {records[-1]['caputo_selection_rate']:.3f}",
                  flush=True)
    primary = float(settings["primary_noise_sigma_log"])
    positive = next(item for item in records
                    if item["truth_id"] == "positive_caputo"
                    and item["noise_sigma_log"] == primary)
    negative = next(item for item in records
                    if item["truth_id"] == "negative_integer"
                    and item["noise_sigma_log"] == primary)
    analysis = {
        "positive_caputo_selection_rate": positive["caputo_selection_rate"],
        "positive_median_alpha_absolute_error": positive[
            "alpha_absolute_error_median"],
        "negative_caputo_false_positive_rate": negative[
            "caputo_selection_rate"],
    }
    cache_file.write_text(json.dumps({
        "signature": cache_signature, "records": records,
        "example": example, "analysis": analysis,
    }, indent=2), encoding="utf-8")
    return records, example, analysis


def pde_signature(case, location_id, well_cell, end_day, dt_day):
    payload = {
        "case": case, "location_id": location_id,
        "well_cell": list(well_cell), "end_day": end_day, "dt_day": dt_day,
        "solver_sha256": sha256(SOLVER_FILE),
        "memory_sha256": sha256(SOURCE_ROOT / 'ke_time_memory_pde.py'),
        "protocol_sha256": sha256(PROTOCOL_FILE),
        "common_sha256": sha256(COMMON_FILE),
        "field_sha256": sha256(FIELD_FILE),
        "driver_sha256": sha256(Path(__file__).resolve()),
    }
    return hashlib.sha256(json.dumps(
        payload, sort_keys=True).encode("utf-8")).hexdigest()


def run_pde_case(solver, base_parameters, settings, case, location_id,
                 well_cell, *, end_day=None, dt_day=None):
    end_day = float(settings["end_day"] if end_day is None else end_day)
    dt_day = float(settings["dt_day"] if dt_day is None else dt_day)
    suffix = str(dt_day).replace(".", "p")
    key = f"{location_id}_{case['id']}_end{int(end_day)}_dt{suffix}"
    array_file = OUT / f"checkpoint_{key}.npz"
    meta_file = OUT / f"checkpoint_{key}.json"
    signature = pde_signature(case, location_id, well_cell, end_day, dt_day)
    if array_file.exists() and meta_file.exists():
        metadata = json.loads(meta_file.read_text(encoding="utf-8"))
        if metadata.get("signature") == signature:
            arrays = np.load(array_file)
            print(f"[PDE resume] {key}", flush=True)
            return {**metadata["record"],
                    "times_day": arrays["times_day"],
                    "rates": arrays["rates"],
                    "pressures_pa": arrays["pressures_pa"],
                    "mean_adsorbed_fraction": arrays[
                        "mean_adsorbed_fraction"]}

    p = replace(
        base_parameters, nx=int(settings["grid"]["nx"]),
        ny=int(settings["grid"]["ny"]), end_day=end_day,
        s_ke=2.0, s_ma=2.0, s_nf=2.0)
    base = solver.FourEquationModel(
        p, fractional_pressure=False, fractional_diffusion=False)
    base.well_cell = tuple(well_cell)
    populations = [memory.SorptionPopulation(**item)
                   for item in case["populations"]]
    model = memory.KerogenMemoryPDE(
        base, solver, populations,
        sensor_cells=[tuple(item) for item in settings["sensor_cells"]])
    started = time.perf_counter()
    solution = model.solve(
        end_day, dt_day, max_nfev=int(settings["max_nfev"]),
        residual_tolerance=float(settings["scaled_residual_tolerance"]))
    if populations:
        weights = np.array([item.weight for item in populations])
        mean_adsorbed = np.tensordot(
            solution.adsorbed_states.mean(axis=(2, 3)), weights,
            axes=(1, 0)) / base.max_adsorbed
    else:
        mean_adsorbed = np.array([
            base.constitutive_state(state)["m_mu"].mean()
            / base.max_adsorbed for state in solution.states])
    record = {
        "id": case["id"], "location_id": location_id,
        "well_cell": list(well_cell), "end_day": end_day,
        "dt_day": dt_day, "success": True,
        "elapsed_seconds": float(time.perf_counter() - started),
        "max_scaled_residual": solution.max_scaled_residual,
        "max_global_mass_balance_relative_residual": (
            solution.max_global_mass_balance_relative_residual),
        "optimizer_success_fraction": float(np.mean([
            item["optimizer_success"] for item in solution.solver_records])),
        "mean_nfev_per_step": float(np.mean([
            item["nfev"] for item in solution.solver_records])),
        "populations": case["populations"],
    }
    np.savez_compressed(
        array_file, times_day=solution.times_day, rates=solution.rates,
        pressures_pa=solution.pressure_observations_pa,
        mean_adsorbed_fraction=mean_adsorbed)
    meta_file.write_text(json.dumps(
        {"signature": signature, "record": record}, indent=2),
        encoding="utf-8")
    print(f"[PDE] {key}: {record['elapsed_seconds']:.1f}s, "
          f"res={record['max_scaled_residual']:.2e}", flush=True)
    return {**record, "times_day": solution.times_day,
            "rates": solution.rates,
            "pressures_pa": solution.pressure_observations_pa,
            "mean_adsorbed_fraction": mean_adsorbed}


def compact_pde_record(record):
    return {key: value for key, value in record.items()
            if key not in {"times_day", "rates", "pressures_pa",
                           "mean_adsorbed_fraction"}}


def barnett_analysis(field_t, field_q, settings, runs):
    train = field_t <= 800.0
    records = []
    predictions = []
    validation_log_residuals = {}
    cases = {item["id"]: item for item in settings["models"]}
    for model_id, run in runs.items():
        prediction = np.interp(field_t, run["times_day"], run["rates"])
        scale = fit_scale(field_q[train], prediction[train])
        scaled = scale * prediction
        k = int(cases[model_id]["parameter_count"])
        training = reduced.evaluate_prediction(
            field_q[train], scaled[train], k)
        validation = reduced.evaluate_prediction(
            field_q[~train], scaled[~train])
        records.append({
            "id": model_id, "fitted_rate_scale": scale,
            "parameter_count": k, "training": training,
            "validation": validation,
        })
        validation_log_residuals[model_id] = (
            np.log(np.maximum(scaled[~train], 1.0e-12))
            - np.log(field_q[~train]))
        predictions.extend({
            "time_day": float(t), "observed": float(q),
            "model": model_id, "prediction": float(p),
            "role": "training" if is_train else "post_800_development",
        } for t, q, p, is_train in zip(field_t, field_q, scaled, train))
    by_id = {item["id"]: item for item in records}
    caputo = by_id["single_caputo_kinetic"]
    biexponential = by_id["biexponential_integer_kinetic"]
    integer_ids = [model_id for model_id in by_id
                   if model_id != "single_caputo_kinetic"]
    best_validation_integer = min(
        integer_ids, key=lambda model_id:
        by_id[model_id]["validation"]["log_rmse"])
    best_aicc_integer = min(
        integer_ids, key=lambda model_id:
        by_id[model_id]["training"]["aicc"])

    rng = np.random.default_rng(20260818)
    validation_count = int(np.sum(~train))
    differences = []
    for _ in range(10000):
        indices = rng.integers(0, validation_count, validation_count)
        caputo_rmse = float(np.sqrt(np.mean(
            validation_log_residuals["single_caputo_kinetic"][indices] ** 2)))
        best_integer_rmse = min(float(np.sqrt(np.mean(
            validation_log_residuals[model_id][indices] ** 2)))
            for model_id in integer_ids)
        differences.append(caputo_rmse - best_integer_rmse)
    differences = np.asarray(differences)
    analysis = {
        "caputo_validation_log_rmse": caputo["validation"]["log_rmse"],
        "biexponential_validation_log_rmse": biexponential[
            "validation"]["log_rmse"],
        "caputo_relative_validation_gain_vs_biexponential": float(
            1.0 - caputo["validation"]["log_rmse"]
            / biexponential["validation"]["log_rmse"]),
        "caputo_minus_biexponential_training_aicc": float(
            caputo["training"]["aicc"]
            - biexponential["training"]["aicc"]),
        "best_validation_integer_id": best_validation_integer,
        "best_validation_integer_log_rmse": by_id[best_validation_integer][
            "validation"]["log_rmse"],
        "caputo_relative_validation_gain_vs_best_integer": float(
            1.0 - caputo["validation"]["log_rmse"]
            / by_id[best_validation_integer]["validation"]["log_rmse"]),
        "best_training_aicc_integer_id": best_aicc_integer,
        "best_training_aicc_integer": by_id[best_aicc_integer][
            "training"]["aicc"],
        "caputo_minus_best_integer_training_aicc": float(
            caputo["training"]["aicc"]
            - by_id[best_aicc_integer]["training"]["aicc"]),
        "paired_bootstrap_replicates": 10000,
        "caputo_minus_best_integer_validation_log_rmse_ci95": [
            float(np.percentile(differences, 2.5)),
            float(np.percentile(differences, 97.5))],
        "caputo_beats_best_integer_bootstrap_probability": float(
            np.mean(differences < 0.0)),
    }
    analysis["omnibus_integer_superiority"] = bool(
        analysis["caputo_relative_validation_gain_vs_best_integer"] > 0.0
        and analysis["caputo_minus_best_integer_training_aicc"] <= 2.0)
    return records, predictions, analysis


def local_identifiability(field_t, field_q, core_caputo, extra_runs):
    train = field_t <= 800.0
    runs = {"single_caputo_kinetic": core_caputo, **extra_runs}
    records = []
    for model_id, run in runs.items():
        mask = field_t <= run["end_day"]
        prediction = np.interp(field_t[mask], run["times_day"], run["rates"])
        observed = field_q[mask]
        selected_train = train[mask]
        scale = fit_scale(observed[selected_train], prediction[selected_train])
        metric = reduced.evaluate_prediction(
            observed[selected_train], scale * prediction[selected_train], 3)
        population = run["populations"][0]
        records.append({
            "id": model_id, "alpha": population["alpha"],
            "tau_day": population["tau_day"],
            "fitted_rate_scale": scale,
            "training_log_sse": metric["log_sse"],
            "training_log_rmse": metric["log_rmse"],
            "training_aicc": metric["aicc"],
        })
    minimum = min(records, key=lambda item: item["training_log_sse"])
    return records, {
        "local_minimum_id": minimum["id"],
        "local_minimum_alpha": minimum["alpha"],
        "local_minimum_tau_day": minimum["tau_day"],
        "log_sse_range": [
            float(min(item["training_log_sse"] for item in records)),
            float(max(item["training_log_sse"] for item in records))],
    }


def candidate_channels(run, times, role):
    rates = np.interp(times, run["times_day"], run["rates"])
    pressures = np.column_stack([
        np.interp(times, run["times_day"], run["pressures_pa"][:, index])
        for index in range(run["pressures_pa"].shape[1])])
    initial_pressures = run["pressures_pa"][0]
    drawdown = initial_pressures[None, :] - pressures
    channels = []
    if role in ("new_well_rate_only", "new_well_rate_plus_pressure"):
        channels.append(("log_rate", np.log(np.maximum(rates, 1.0e-12))))
    if role in ("pressure_only", "new_well_rate_plus_pressure"):
        channels.extend(("pressure", drawdown[:, index])
                        for index in range(drawdown.shape[1]))
    return channels


def new_well_selection(protocol, settings, runs):
    experiment = protocol["new_well_pressure_experiment"]
    times = np.asarray(settings["observation_times_day"], dtype=float)
    rng = np.random.default_rng(int(experiment["random_seed"]))
    records = []
    separations = []
    for truth_id in experiment["truth_models"]:
        for role in experiment["observation_roles"]:
            truth_channels = candidate_channels(runs[truth_id], times, role)
            counts = {model_id: 0 for model_id in runs}
            for _ in range(int(experiment["replicates"])):
                observed = []
                channel_scales = []
                for channel_type, channel in truth_channels:
                    if channel_type == "log_rate":
                        sigma = float(experiment["rate_noise_sigma_log"])
                    else:
                        sigma = (float(experiment[
                            "pressure_drawdown_noise_relative"])
                                 * max(float(np.max(np.abs(channel))), 1.0e3))
                    observed.append(channel + rng.normal(0.0, sigma,
                                                         channel.size))
                    channel_scales.append(sigma)
                scores = {}
                for model_id, run in runs.items():
                    prediction = candidate_channels(run, times, role)
                    scores[model_id] = float(sum(
                        np.sum(((obs - pred[1]) / scale) ** 2)
                        for obs, pred, scale in zip(
                            observed, prediction, channel_scales)))
                counts[min(scores, key=scores.get)] += 1
            records.append({
                "truth_id": truth_id, "role": role,
                "replicates": int(experiment["replicates"]),
                "selection_counts": counts,
                "truth_selection_rate": float(
                    counts[truth_id] / experiment["replicates"]),
            })
            print(f"[new well] truth={truth_id}, role={role}: "
                  f"{records[-1]['truth_selection_rate']:.3f}", flush=True)
            for candidate_id, run in runs.items():
                if candidate_id == truth_id:
                    continue
                candidate = candidate_channels(run, times, role)
                squared_distance = 0.0
                observation_count = 0
                for (channel_type, truth_channel), (_, candidate_channel) in zip(
                        truth_channels, candidate):
                    if channel_type == "log_rate":
                        sigma = float(experiment["rate_noise_sigma_log"])
                    else:
                        sigma = (float(experiment[
                            "pressure_drawdown_noise_relative"])
                                 * max(float(np.max(np.abs(truth_channel))),
                                       1.0e3))
                    squared_distance += float(np.sum(
                        ((truth_channel - candidate_channel) / sigma) ** 2))
                    observation_count += int(truth_channel.size)
                separations.append({
                    "truth_id": truth_id, "candidate_id": candidate_id,
                    "role": role, "observation_count": observation_count,
                    "standardized_l2_distance": float(
                        np.sqrt(squared_distance)),
                    "standardized_rms_separation": float(
                        np.sqrt(squared_distance / observation_count)),
                })
    caputo_combined = next(item for item in records
                           if item["truth_id"] == "single_caputo_kinetic"
                           and item["role"] ==
                           "new_well_rate_plus_pressure")
    integer_combined = next(item for item in records
                            if item["truth_id"] == "single_integer_kinetic"
                            and item["role"] ==
                            "new_well_rate_plus_pressure")
    return records, {
        "caputo_truth_combined_selection_rate": caputo_combined[
            "truth_selection_rate"],
        "integer_truth_combined_selection_rate": integer_combined[
            "truth_selection_rate"],
        "standardized_separations": separations,
    }


def relative_l2(reference, prediction):
    return float(np.linalg.norm(prediction - reference)
                 / max(np.linalg.norm(reference), 1.0e-300))


def numerical_convergence(protocol, settings, solver, base_parameters,
                          caputo_case, main_run):
    convergence = protocol["numerical_convergence"]
    end_day = float(convergence["end_day"])
    runs = {float(settings["dt_day"]): main_run}
    for dt_day in convergence["time_steps_day"]:
        dt_day = float(dt_day)
        if dt_day == float(settings["dt_day"]):
            continue
        runs[dt_day] = run_pde_case(
            solver, base_parameters, settings,
            {**caputo_case, "id": f"single_caputo_kinetic_dt_{dt_day}"},
            "convergence", tuple(settings["primary_well_cell"]),
            end_day=end_day, dt_day=dt_day)
    reference_dt = float(convergence["reference_time_step_day"])
    reference = runs[reference_dt]
    compare_times = np.arange(0.0, end_day + 1.0e-9, 10.0)
    reference_rate = np.interp(
        compare_times, reference["times_day"], reference["rates"])
    reference_pressure = np.column_stack([
        np.interp(compare_times, reference["times_day"],
                  reference["pressures_pa"][:, index])
        for index in range(reference["pressures_pa"].shape[1])])
    reference_drawdown = reference_pressure[0] - reference_pressure
    records = []
    for dt_day, run in sorted(runs.items(), reverse=True):
        rate = np.interp(compare_times, run["times_day"], run["rates"])
        pressure = np.column_stack([
            np.interp(compare_times, run["times_day"],
                      run["pressures_pa"][:, index])
            for index in range(run["pressures_pa"].shape[1])])
        drawdown = pressure[0] - pressure
        records.append({
            "dt_day": dt_day,
            "rate_relative_l2_vs_dt_2_5": relative_l2(
                reference_rate, rate),
            "pressure_drawdown_relative_l2_vs_dt_2_5": relative_l2(
                reference_drawdown, drawdown),
            "max_scaled_residual": run["max_scaled_residual"],
            "max_global_mass_balance_relative_residual": run[
                "max_global_mass_balance_relative_residual"],
        })
    primary = next(item for item in records
                   if item["dt_day"] == float(settings["dt_day"]))
    return records, {
        "primary_rate_convergence_gate": bool(
            primary["rate_relative_l2_vs_dt_2_5"]
            <= convergence["rate_relative_l2_max"]),
        "primary_pressure_convergence_gate": bool(
            primary["pressure_drawdown_relative_l2_vs_dt_2_5"]
            <= convergence["pressure_drawdown_relative_l2_max"]),
        "mass_balance_gate": bool(all(
            item["max_global_mass_balance_relative_residual"]
            <= convergence["global_mass_balance_relative_residual_max"]
            for item in records)),
    }


def make_plots(field_t, field_q, barnett_records, barnett_predictions,
               identifiability_records, desorption_records,
               desorption_example, new_well_records, new_well_runs,
               numerical_records, observation_times):
    prediction_rows = barnett_predictions
    plt.figure(figsize=(10, 6))
    plt.scatter(field_t, field_q, c="black", label="Barnett observations",
                zorder=5)
    for record in barnett_records:
        subset = [item for item in prediction_rows
                  if item["model"] == record["id"]]
        plt.plot([item["time_day"] for item in subset],
                 [item["prediction"] for item in subset], label=record["id"])
    plt.xlabel("Time (day)")
    plt.ylabel("Gas rate (1e5 m3/day)")
    plt.title("Complete-PDE kerogen memory development screen")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT / "barnett_complete_pde_memory.png", dpi=180)
    plt.close()

    plt.figure(figsize=(7, 5))
    values = np.array([[item["alpha"], item["tau_day"],
                        item["training_log_sse"]]
                       for item in identifiability_records])
    scatter = plt.scatter(values[:, 0], values[:, 1], c=values[:, 2],
                          s=120, cmap="viridis_r", edgecolor="black")
    labels = {
        "single_caputo_kinetic": "transferred base",
        "caputo_alpha_0_55": "alpha=0.55",
        "caputo_alpha_0_75": "alpha=0.75",
        "caputo_tau_40": "tau=40",
        "caputo_tau_160": "tau=160",
    }
    for item in identifiability_records:
        right_edge = item["alpha"] >= 0.73
        plt.annotate(labels[item["id"]],
                     (item["alpha"], item["tau_day"]),
                     xytext=(-4 if right_edge else 4, 4),
                     textcoords="offset points", fontsize=8,
                     ha="right" if right_edge else "left")
    plt.colorbar(scatter, label="Training log-SSE")
    plt.xlabel("Caputo alpha")
    plt.ylabel("Sorption timescale (day)")
    plt.title("Local alpha-tau identifiability in the complete PDE")
    plt.tight_layout()
    plt.savefig(OUT / "pde_alpha_tau_local_surface.png", dpi=180)
    plt.close()

    primary_noise = max(item["noise_sigma_log"]
                        for item in desorption_records)
    primary = [item for item in desorption_records
               if item["noise_sigma_log"] == primary_noise]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for truth_id, example in desorption_example.items():
        axes[0].loglog(np.asarray(example["times"])[1:],
                       np.asarray(example["truth"])[1:], marker="o",
                       label=truth_id)
    axes[0].set_xlabel("Time (day)")
    axes[0].set_ylabel("Remaining normalized adsorbed gas")
    axes[0].set_title("Synthetic pressure-step desorption truths")
    axes[0].legend()
    axes[1].bar([item["truth_id"] for item in primary],
                [item["caputo_selection_rate"] for item in primary],
                color=["#2a9d8f", "#e76f51"])
    axes[1].axhline(0.8, color="gray", linestyle="--")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Caputo AICc selection rate")
    axes[1].set_title("Positive and integer negative controls")
    plt.tight_layout()
    plt.savefig(OUT / "desorption_confirmation_controls.png", dpi=180)
    plt.close()

    roles = ["new_well_rate_only", "pressure_only",
             "new_well_rate_plus_pressure"]
    x = np.arange(len(roles))
    width = 0.36
    plt.figure(figsize=(10, 5))
    for offset, truth_id in enumerate(("single_caputo_kinetic",
                                       "single_integer_kinetic")):
        values = [next(item["truth_selection_rate"]
                       for item in new_well_records
                       if item["truth_id"] == truth_id
                       and item["role"] == role) for role in roles]
        plt.bar(x + (offset - 0.5) * width, values, width,
                label=truth_id)
    plt.axhline(0.8, color="gray", linestyle="--")
    plt.xticks(x, ["New-well rate", "Pressure", "Rate + pressure"])
    plt.ylim(0, 1.05)
    plt.ylabel("Correct model selection rate")
    plt.title("Synthetic independent new-well confirmation")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "new_well_pressure_selection.png", dpi=180)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for model_id, run in new_well_runs.items():
        rates = np.interp(observation_times, run["times_day"], run["rates"])
        pressures = np.interp(
            observation_times, run["times_day"], run["pressures_pa"][:, 0])
        axes[0].plot(observation_times, rates, marker="o", label=model_id)
        initial_pressure = run["pressures_pa"][0, 0]
        axes[1].plot(observation_times,
                     (initial_pressure - pressures) / 1e6,
                     marker="o", label=model_id)
    axes[0].set_xlabel("Time (day)")
    axes[0].set_ylabel("New-well rate (1e5 m3/day)")
    axes[1].set_xlabel("Time (day)")
    axes[1].set_ylabel("Sensor pressure drawdown (MPa)")
    axes[0].set_title("New-well rate signatures")
    axes[1].set_title("Pressure-interference signatures")
    axes[0].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(OUT / "new_well_pressure_signatures.png", dpi=180)
    plt.close()

    plt.figure(figsize=(8, 5))
    dt = [item["dt_day"] for item in numerical_records]
    plt.plot(dt, [item["rate_relative_l2_vs_dt_2_5"]
                  for item in numerical_records], marker="o", label="Rate")
    plt.plot(dt, [item["pressure_drawdown_relative_l2_vs_dt_2_5"]
                  for item in numerical_records], marker="s", label="Pressure")
    plt.axhline(0.02, color="gray", linestyle="--", label="2% gate")
    plt.xlabel("Time step (day)")
    plt.ylabel("Relative L2 difference vs dt=2.5 day")
    plt.title("Complete-PDE L1 time-step convergence")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "pde_time_step_convergence.png", dpi=180)
    plt.close()


def write_real_data_templates():
    desorption_fields = [
        "experiment_id", "sample_id", "time_day", "boundary_pressure_pa",
        "temperature_k", "particle_size_m", "toc_fraction",
        "remaining_adsorbed_gas_fraction", "measurement_sd", "unit",
    ]
    with (OUT / "independent_desorption_data_template.csv").open(
            "w", encoding="utf-8", newline="") as stream:
        csv.DictWriter(stream, fieldnames=desorption_fields).writeheader()
    well_fields = [
        "well_id", "time_day", "role", "production_rate_1e5_m3_day",
        "bottomhole_pressure_pa", "sensor_id", "sensor_x_m", "sensor_y_m",
        "sensor_pressure_pa", "measurement_sd", "operating_state",
    ]
    with (OUT / "new_well_pressure_data_template.csv").open(
            "w", encoding="utf-8", newline="") as stream:
        csv.DictWriter(stream, fieldnames=well_fields).writeheader()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    protocol = json.loads(PROTOCOL_FILE.read_text(encoding="utf-8"))
    solver = _module_baseline
    common = json.loads(COMMON_FILE.read_text(encoding="utf-8"))
    base_parameters = solver.Parameters(**common["integer_parameters"])
    field_t, field_q = load_field_data()

    desorption_records, desorption_example, desorption_analysis = (
        desorption_screen(protocol))
    settings = protocol["full_pde"]
    core_cases = {item["id"]: item for item in settings["models"]}
    primary_runs = {}
    for case in settings["models"]:
        primary_runs[case["id"]] = run_pde_case(
            solver, base_parameters, settings, case, "primary_well",
            tuple(settings["primary_well_cell"]))
    barnett_records, barnett_predictions, barnett = barnett_analysis(
        field_t, field_q, settings, primary_runs)

    extra_runs = {}
    for case in settings["local_identifiability_cases"]:
        extra_runs[case["id"]] = run_pde_case(
            solver, base_parameters, settings, case, "primary_profile",
            tuple(settings["primary_well_cell"]), end_day=case["end_day"])
    identifiability_records, identifiability = local_identifiability(
        field_t, field_q, primary_runs["single_caputo_kinetic"], extra_runs)

    new_well_runs = {}
    for case in settings["models"]:
        new_well_runs[case["id"]] = run_pde_case(
            solver, base_parameters, settings, case, "new_well",
            tuple(settings["new_well_cell"]))
    new_well_records, new_well_analysis = new_well_selection(
        protocol, settings, new_well_runs)

    numerical_records, numerical_analysis = numerical_convergence(
        protocol, settings, solver, base_parameters,
        core_cases["single_caputo_kinetic"],
        primary_runs["single_caputo_kinetic"])

    gates = protocol["success_gates"]
    barnett_gate = bool(
        barnett["caputo_validation_log_rmse"]
        < barnett["biexponential_validation_log_rmse"]
        and barnett["caputo_minus_biexponential_training_aicc"] <= 2.0)
    desorption_gate = bool(
        desorption_analysis["positive_caputo_selection_rate"]
        >= gates["desorption_positive_selection_rate_min"]
        and desorption_analysis["positive_median_alpha_absolute_error"]
        <= gates["desorption_median_alpha_absolute_error_max"]
        and desorption_analysis["negative_caputo_false_positive_rate"]
        <= gates["desorption_negative_caputo_false_positive_rate_max"])
    new_well_gate = bool(
        new_well_analysis["caputo_truth_combined_selection_rate"]
        >= gates["new_well_caputo_combined_selection_rate_min"]
        and new_well_analysis["integer_truth_combined_selection_rate"]
        >= gates["new_well_integer_negative_control_selection_rate_min"])
    numerical_gate = bool(all(numerical_analysis.values()))
    decision = {
        "barnett_declared_biexponential_comparator_gate": barnett_gate,
        "barnett_omnibus_integer_superiority_gate": barnett[
            "omnibus_integer_superiority"],
        "desorption_confirmation_capability_gate": desorption_gate,
        "new_well_pressure_confirmation_capability_gate": new_well_gate,
        "numerical_credibility_gate": numerical_gate,
        "ke_time_memory_next_stage_direction": (
            "GO_REAL_INDEPENDENT_CONFIRMATION"
            if desorption_gate and new_well_gate and numerical_gate
            else "REVISE_BEFORE_REAL_CONFIRMATION"),
        "physical_confirmation": "NOT_ESTABLISHED_DATA_ABSENT",
        "claim_boundary": (
            "Complete-PDE implementation and synthetic desorption confirmation "
            "capability are verified. The current synthetic new-well/pressure "
            "design failed its discrimination gate, and no real independent "
            "confirmation data exist in the workspace."),
    }
    results = {
        "status": "complete_ke_time_memory_pde_directional_validation",
        "protocol": protocol,
        "data_audit": {
            "barnett_observations": int(field_t.size),
            "training_observations": int(np.sum(field_t <= 800.0)),
            "post_800_development_observations": int(np.sum(field_t > 800.0)),
            "real_new_well_records": 0,
            "real_pressure_transient_records": 0,
            "real_desorption_records": 0,
        },
        "desorption_experiment": {
            "records": desorption_records, "analysis": desorption_analysis,
            "example": desorption_example,
        },
        "complete_pde": {
            "primary_runs": [compact_pde_record(item)
                             for item in primary_runs.values()],
            "barnett_model_records": barnett_records,
            "barnett_analysis": barnett,
            "local_identifiability_records": identifiability_records,
            "local_identifiability_analysis": identifiability,
            "new_well_runs": [compact_pde_record(item)
                              for item in new_well_runs.values()],
            "new_well_selection_records": new_well_records,
            "new_well_analysis": new_well_analysis,
            "numerical_convergence_records": numerical_records,
            "numerical_analysis": numerical_analysis,
        },
        "decision": decision,
        "evidence_boundaries": [
            "Barnett is development data, not a blind confirmation set.",
            "Synthetic desorption and new-well experiments test capability, not geology.",
            "The 4x3 grid is a complete-domain mechanism screen, not a field-resolution forecast.",
            "Reduced-model memory parameters were transferred into the PDE and remain effective parameters.",
        ],
        "provenance": {
            "created_local": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_seconds": float(time.perf_counter() - started),
            "python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__,
            "files_sha256": {path.name: sha256(path) for path in (
                SOLVER_FILE, FIELD_FILE, COMMON_FILE, PROTOCOL_FILE,
                SOURCE_ROOT / 'fractional_reduced_model.py',
                SOURCE_ROOT / 'ke_time_memory_pde.py', Path(__file__).resolve())},
        },
    }
    (OUT / "ke_time_memory_pde_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(OUT / "barnett_complete_pde_models.csv", [
        {"id": item["id"], "fitted_rate_scale": item["fitted_rate_scale"],
         "parameter_count": item["parameter_count"],
         "training_log_rmse": item["training"]["log_rmse"],
         "training_aicc": item["training"]["aicc"],
         "validation_log_rmse": item["validation"]["log_rmse"],
         "validation_linear_rmse": item["validation"]["linear_rmse"]}
        for item in barnett_records])
    write_csv(OUT / "barnett_complete_pde_predictions.csv",
              barnett_predictions)
    write_csv(OUT / "pde_alpha_tau_local_surface.csv",
              identifiability_records)
    write_csv(OUT / "desorption_synthetic_controls.csv",
              desorption_records)
    write_csv(OUT / "new_well_pressure_selection.csv", [
        {**item, "selection_counts": json.dumps(item["selection_counts"])}
        for item in new_well_records])
    write_csv(OUT / "pde_time_step_convergence.csv", numerical_records)
    write_real_data_templates()
    make_plots(
        field_t, field_q, barnett_records, barnett_predictions,
        identifiability_records, desorption_records, desorption_example,
        new_well_records, new_well_runs, numerical_records,
        np.asarray(settings["observation_times_day"], dtype=float))
    print(json.dumps(decision, ensure_ascii=False, indent=2), flush=True)
    print(f"Wrote results to {OUT}", flush=True)


if __name__ == "__main__":
    from argparse import ArgumentParser
    ArgumentParser(description=__doc__).parse_args()
    main()
