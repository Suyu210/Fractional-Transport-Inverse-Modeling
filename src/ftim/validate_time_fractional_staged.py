"""Staged, fixed-spatial validation of incremental kerogen time memory."""

from __future__ import annotations

from .paths import REPOSITORY_ROOT, SOURCE_ROOT, DATA_ROOT, CONFIG_ROOT, OUTPUT_ROOT, result_path
from . import baseline as _module_baseline
from . import ke_time_memory_pde as _module_ke_time_memory_pde
from . import fractional_reduced_model as _module_fractional_reduced_model

from dataclasses import replace
import csv
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = REPOSITORY_ROOT
OUT = OUTPUT_ROOT / 'time_fractional_staged_20260818'
SOLVER_FILE = SOURCE_ROOT / 'baseline.py'
MEMORY_FILE = SOURCE_ROOT / 'ke_time_memory_pde.py'
REDUCED_FILE = SOURCE_ROOT / 'fractional_reduced_model.py'
FIELD_FILE = DATA_ROOT / 'barnett_digitized.csv'
COMMON_FILE = result_path('barnett_knudsen_fixed_strict_20260815', 'rerun_metrics.json')
PROTOCOL_FILE = CONFIG_ROOT / 'time_fractional_staged_protocol.json'
V1_RESULTS_FILE = result_path('ke_time_memory_pde_20260816', 'ke_time_memory_pde_results.json')





solver = _module_baseline
memory = _module_ke_time_memory_pde
reduced = _module_fractional_reduced_model


def sha256(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_field_data():
    data = np.genfromtxt(FIELD_FILE, delimiter=",", names=True)
    return (np.asarray(data["time_day"], dtype=float),
            np.asarray(data["gas_rate_1e5_m3_day"], dtype=float))


def fit_scale(observed, predicted):
    denominator = float(np.asarray(predicted) @ np.asarray(predicted))
    if denominator <= 0.0:
        raise ValueError("prediction scale is not identifiable")
    return max(float(np.asarray(observed) @ np.asarray(predicted)
                     / denominator), 1.0e-12)


def write_csv(path: Path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f"no rows for {path.name}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_time_cases(settings):
    cases = []
    for item in settings["integer_models"]:
        cases.append({**item, "family": "integer"})
    tau = float(settings["integer_models"][1]["populations"][0]["tau_day"])
    for alpha in settings["alpha_grid"]:
        alpha_text = str(alpha).replace(".", "p")
        cases.append({
            "id": f"single_caputo_alpha_{alpha_text}",
            "family": "caputo",
            "parameter_count": 3,
            "populations": [{"weight": 1.0, "alpha": float(alpha),
                             "tau_day": tau}],
        })
    return cases


def run_signature(profile, case, settings):
    payload = {
        "profile": profile, "case": case,
        "grid": settings["grid"], "end_day": settings["end_day"],
        "dt_day": settings["dt_day"], "well_cell": settings["well_cell"],
        "solver_sha256": sha256(SOLVER_FILE),
        "memory_sha256": sha256(MEMORY_FILE),
        "common_sha256": sha256(COMMON_FILE),
        "protocol_sha256": sha256(PROTOCOL_FILE),
        "field_sha256": sha256(FIELD_FILE),
        "driver_sha256": sha256(Path(__file__).resolve()),
    }
    return hashlib.sha256(json.dumps(
        payload, sort_keys=True).encode("utf-8")).hexdigest()


def run_pde_case(base_parameters, settings, profile, case):
    key = f"{profile['id']}__{case['id']}"
    array_file = OUT / f"checkpoint_{key}.npz"
    meta_file = OUT / f"checkpoint_{key}.json"
    signature = run_signature(profile, case, settings)
    if array_file.exists() and meta_file.exists():
        metadata = json.loads(meta_file.read_text(encoding="utf-8"))
        if metadata.get("signature") == signature:
            arrays = np.load(array_file)
            print(f"[resume] {key}", flush=True)
            return {**metadata["record"], "times_day": arrays["times_day"],
                    "rates": arrays["rates"],
                    "pressures_pa": arrays["pressures_pa"]}

    p = replace(
        base_parameters, nx=int(settings["grid"]["nx"]),
        ny=int(settings["grid"]["ny"]), end_day=float(settings["end_day"]),
        s_ke=2.0, s_ma=2.0, s_nf=float(profile["s_nf"]))
    base = solver.FourEquationModel(
        p, fractional_pressure=False, fractional_diffusion=False,
        fractional_nf_pressure=bool(profile["fractional_nf_pressure"]))
    base.well_cell = tuple(settings["well_cell"])
    populations = [memory.SorptionPopulation(**item)
                   for item in case["populations"]]
    model = memory.KerogenMemoryPDE(
        base, solver, populations,
        sensor_cells=[tuple(item) for item in settings["sensor_cells"]])
    started = time.perf_counter()
    solution = model.solve(
        float(settings["end_day"]), float(settings["dt_day"]),
        max_nfev=int(settings["max_nfev"]),
        residual_tolerance=float(settings["scaled_residual_tolerance"]))
    record = {
        "spatial_profile_id": profile["id"],
        "spatial_label": profile["label"],
        "s_ke": 2.0, "s_ma": 2.0, "s_nf": float(profile["s_nf"]),
        "fractional_nf_pressure": bool(profile["fractional_nf_pressure"]),
        "time_model_id": case["id"], "family": case["family"],
        "parameter_count": int(case["parameter_count"]),
        "populations": case["populations"],
        "elapsed_seconds": float(time.perf_counter() - started),
        "max_scaled_residual": solution.max_scaled_residual,
        "max_global_mass_balance_relative_residual": (
            solution.max_global_mass_balance_relative_residual),
        "optimizer_success_fraction": float(np.mean([
            item["optimizer_success"] for item in solution.solver_records])),
        "mean_nfev_per_step": float(np.mean([
            item["nfev"] for item in solution.solver_records])),
    }
    np.savez_compressed(
        array_file, times_day=solution.times_day, rates=solution.rates,
        pressures_pa=solution.pressure_observations_pa)
    meta_file.write_text(json.dumps(
        {"signature": signature, "record": record}, indent=2),
        encoding="utf-8")
    print(f"[PDE] {key}: {record['elapsed_seconds']:.1f}s, "
          f"res={record['max_scaled_residual']:.2e}", flush=True)
    return {**record, "times_day": solution.times_day,
            "rates": solution.rates,
            "pressures_pa": solution.pressure_observations_pa}


def score_run(run, field_t, field_q, split_day):
    training = field_t <= split_day
    raw = np.interp(field_t, run["times_day"], run["rates"])
    scale = fit_scale(field_q[training], raw[training])
    prediction = scale * raw
    return {
        **{key: value for key, value in run.items()
           if key not in {"times_day", "rates", "pressures_pa"}},
        "fitted_rate_scale": scale,
        "training": reduced.evaluate_prediction(
            field_q[training], prediction[training], run["parameter_count"]),
        "post_800": reduced.evaluate_prediction(
            field_q[~training], prediction[~training]),
        "prediction": prediction,
    }


def paired_bootstrap(field_t, field_q, caputo, integer, split_day,
                     replicates=10000):
    validation = field_t > split_day
    caputo_residual = (np.log(np.maximum(caputo["prediction"][validation], 1e-12))
                       - np.log(field_q[validation]))
    integer_residual = (np.log(np.maximum(integer["prediction"][validation], 1e-12))
                        - np.log(field_q[validation]))
    rng = np.random.default_rng(20260818)
    differences = []
    count = int(validation.sum())
    for _ in range(replicates):
        indices = rng.integers(0, count, count)
        caputo_rmse = float(np.sqrt(np.mean(caputo_residual[indices] ** 2)))
        integer_rmse = float(np.sqrt(np.mean(integer_residual[indices] ** 2)))
        differences.append(caputo_rmse - integer_rmse)
    differences = np.asarray(differences)
    return {
        "replicates": replicates,
        "caputo_minus_integer_log_rmse_ci95": [
            float(np.percentile(differences, 2.5)),
            float(np.percentile(differences, 97.5))],
        "caputo_beats_integer_probability": float(np.mean(differences < 0.0)),
    }


def analyze_spatial_profile(records, field_t, field_q, protocol):
    fractional = [item for item in records if item["family"] == "caputo"]
    integers = [item for item in records if item["family"] == "integer"]
    best_caputo = min(fractional,
                      key=lambda item: item["training"]["log_sse"])
    best_integer = min(integers,
                       key=lambda item: item["training"]["aicc"])
    oracle_integer = min(integers,
                         key=lambda item: item["post_800"]["log_rmse"])
    same_tau = next(item for item in integers
                    if item["time_model_id"] == "single_integer_same_tau")
    alpha = float(best_caputo["populations"][0]["alpha"])
    overall_profile_best = min(
        [*fractional, same_tau],
        key=lambda item: item["training"]["log_sse"])
    overall_profile_alpha = (
        float(overall_profile_best["populations"][0]["alpha"])
        if overall_profile_best["populations"] else 1.0)
    alpha_grid = protocol["full_pde"]["alpha_grid"]
    gain = float(1.0 - best_caputo["post_800"]["log_rmse"]
                 / best_integer["post_800"]["log_rmse"])
    oracle_gain = float(1.0 - best_caputo["post_800"]["log_rmse"]
                        / oracle_integer["post_800"]["log_rmse"])
    aicc_delta = float(best_caputo["training"]["aicc"]
                       - best_integer["training"]["aicc"])
    nested_aicc_delta = float(best_caputo["training"]["aicc"]
                              - same_tau["training"]["aicc"])
    gates = protocol["success_gates"]
    noninteger = bool(
        alpha <= gates["selected_alpha_max_for_noninteger_signal"]
        and alpha < max(alpha_grid))
    development_gate = bool(
        gain >= gates["post_800_log_rmse_relative_gain_min"]
        and aicc_delta <= gates[
            "caputo_minus_training_selected_integer_aicc_max"]
        and noninteger)
    return {
        "spatial_profile_id": records[0]["spatial_profile_id"],
        "selected_caputo_id": best_caputo["time_model_id"],
        "best_constrained_fractional_alpha": alpha,
        "overall_profile_selected_alpha_including_integer": (
            overall_profile_alpha),
        "overall_profile_selected_id_including_integer": (
            overall_profile_best["time_model_id"]),
        "training_selected_integer_id": best_integer["time_model_id"],
        "validation_oracle_integer_id": oracle_integer["time_model_id"],
        "same_tau_integer_id": same_tau["time_model_id"],
        "caputo_post_800_log_rmse": best_caputo["post_800"]["log_rmse"],
        "training_selected_integer_post_800_log_rmse": best_integer[
            "post_800"]["log_rmse"],
        "validation_oracle_integer_post_800_log_rmse": oracle_integer[
            "post_800"]["log_rmse"],
        "relative_gain_vs_training_selected_integer": gain,
        "relative_gain_vs_validation_oracle_integer": oracle_gain,
        "caputo_minus_training_selected_integer_aicc": aicc_delta,
        "caputo_minus_same_tau_integer_aicc": nested_aicc_delta,
        "constrained_fractional_training_log_sse_improves_same_tau": bool(
            best_caputo["training"]["log_sse"]
            < same_tau["training"]["log_sse"]),
        "selected_alpha_is_interior_noninteger": noninteger,
        "paired_bootstrap_vs_training_selected_integer": paired_bootstrap(
            field_t, field_q, best_caputo, best_integer,
            float(protocol["data"]["training_end_day"])),
        "development_gate": development_gate,
    }, best_caputo, best_integer


def inherited_evidence():
    source = json.loads(V1_RESULTS_FILE.read_text(encoding="utf-8"))
    return {
        "source": str(V1_RESULTS_FILE),
        "source_sha256": sha256(V1_RESULTS_FILE),
        "numerical_credibility_gate": source["decision"][
            "numerical_credibility_gate"],
        "desorption_confirmation_capability_gate": source["decision"][
            "desorption_confirmation_capability_gate"],
        "desorption_analysis": source["desorption_experiment"]["analysis"],
        "physical_confirmation": source["decision"]["physical_confirmation"],
        "claim_boundary": source["decision"]["claim_boundary"],
    }


def compact_score(item):
    return {key: value for key, value in item.items()
            if key != "prediction"}


def make_plots(field_t, field_q, scores_by_profile, analyses, selected):
    colors = {"S0_integer_space": "#2A6F97",
              "S1_fixed_nf_space": "#C65D21"}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for profile_id, records in scores_by_profile.items():
        points = sorted(
            [(float(item["populations"][0]["alpha"]),
              item["training"]["log_sse"], item["post_800"]["log_rmse"])
             for item in records if item["family"] == "caputo"]
            + [(1.0,
                next(item for item in records if item["time_model_id"]
                     == "single_integer_same_tau")["training"]["log_sse"],
                next(item for item in records if item["time_model_id"]
                     == "single_integer_same_tau")["post_800"]["log_rmse"])])
        axes[0].plot([p[0] for p in points], [p[1] for p in points],
                     marker="o", color=colors[profile_id], label=profile_id)
        axes[1].plot([p[0] for p in points], [p[2] for p in points],
                     marker="o", color=colors[profile_id], label=profile_id)
    axes[0].set(xlabel="Fixed Caputo order alpha", ylabel="Training log-SSE",
                title="Training selection profile")
    axes[1].set(xlabel="Fixed Caputo order alpha", ylabel="Post-800 log-RMSE",
                title="Development holdout profile")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "alpha_profiles_by_fixed_space.png", dpi=180)
    plt.close(fig)

    model_matrix = {
        "M0 integer": selected["S0_integer_space"][1],
        "M-T time": selected["S0_integer_space"][0],
        "M-S NF space": selected["S1_fixed_nf_space"][1],
        "M-ST mixed": selected["S1_fixed_nf_space"][0],
    }
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.scatter(field_t, field_q, color="black", s=25, label="Barnett data",
               zorder=5)
    palette = ["#2A6F97", "#4C956C", "#C65D21", "#8E5EA2"]
    for (label, item), color in zip(model_matrix.items(), palette):
        ax.plot(field_t, item["prediction"], marker=".", linewidth=1.7,
                color=color, label=label)
    ax.axvline(800.0, color="#666666", linestyle="--", linewidth=1.0)
    ax.set(xlabel="Time (day)", ylabel="Rate (1e5 m3/day)",
           title="Staged time-fractional model matrix")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "staged_model_matrix_predictions.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    labels = list(analyses)
    x = np.arange(len(labels), dtype=float)
    width = 0.34
    training_selected_gain = [
        100.0 * analyses[label][
            "relative_gain_vs_training_selected_integer"] for label in labels]
    oracle_gain = [
        100.0 * analyses[label][
            "relative_gain_vs_validation_oracle_integer"] for label in labels]
    ax.bar(x - width / 2.0, training_selected_gain, width,
           color="#4C956C", label="vs training-selected integer")
    ax.bar(x + width / 2.0, oracle_gain, width,
           color="#8E5EA2", label="vs validation-oracle integer")
    ax.axhline(0.0, color="#555555", linewidth=1.0)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("Relative post-800 log-RMSE gain (%)")
    ax.set_title("Time-memory gain is below the frozen 5% gate")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "post800_time_increment_comparison.png", dpi=180)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    protocol = json.loads(PROTOCOL_FILE.read_text(encoding="utf-8"))
    settings = protocol["full_pde"]
    common = json.loads(COMMON_FILE.read_text(encoding="utf-8"))
    base_parameters = solver.Parameters(**common["integer_parameters"])
    field_t, field_q = load_field_data()
    training = field_t <= float(protocol["data"]["training_end_day"])
    if int(training.sum()) != protocol["data"]["expected_training_observations"]:
        raise RuntimeError("training observation count changed")
    if int((~training).sum()) != protocol["data"]["expected_post_800_observations"]:
        raise RuntimeError("post-800 observation count changed")

    cases = build_time_cases(settings)
    scores_by_profile = {}
    raw_runs = []
    for profile in settings["spatial_profiles"]:
        records = []
        for case in cases:
            run = run_pde_case(base_parameters, settings, profile, case)
            raw_runs.append(run)
            records.append(score_run(
                run, field_t, field_q,
                float(protocol["data"]["training_end_day"])))
        scores_by_profile[profile["id"]] = records

    analyses = {}
    selected = {}
    for profile_id, records in scores_by_profile.items():
        analysis, best_caputo, best_integer = analyze_spatial_profile(
            records, field_t, field_q, protocol)
        analyses[profile_id] = analysis
        selected[profile_id] = (best_caputo, best_integer)

    selected_alpha_difference = abs(
        analyses["S0_integer_space"][
            "overall_profile_selected_alpha_including_integer"]
        - analyses["S1_fixed_nf_space"][
            "overall_profile_selected_alpha_including_integer"])
    s0_caputo, s0_integer = selected["S0_integer_space"]
    s1_caputo, s1_integer = selected["S1_fixed_nf_space"]
    spatial_condition_effect = {
        "selected_integer_prediction_relative_l2": float(
            np.linalg.norm(s1_integer["prediction"] - s0_integer["prediction"])
            / np.linalg.norm(s0_integer["prediction"])),
        "selected_caputo_prediction_relative_l2": float(
            np.linalg.norm(s1_caputo["prediction"] - s0_caputo["prediction"])
            / np.linalg.norm(s0_caputo["prediction"])),
    }
    gates = protocol["success_gates"]
    numerical_gate = bool(all(
        run["max_scaled_residual"] <= gates["per_run_scaled_residual_max"]
        and run["max_global_mass_balance_relative_residual"]
        <= gates["per_run_mass_balance_relative_residual_max"]
        for run in raw_runs))
    alpha_stability_gate = bool(
        selected_alpha_difference
        <= gates["selected_alpha_cross_spatial_difference_max"])
    inherited = inherited_evidence()
    inherited_desorption = inherited["desorption_analysis"]
    inherited_capability_gate = bool(
        inherited_desorption["positive_caputo_selection_rate"]
        >= gates["inherited_desorption_positive_selection_rate_min"]
        and inherited_desorption["negative_caputo_false_positive_rate"]
        <= gates["inherited_desorption_negative_false_positive_rate_max"])
    numerical_summary = {
        "run_count": len(raw_runs),
        "max_scaled_residual": float(max(
            run["max_scaled_residual"] for run in raw_runs)),
        "max_mass_balance_relative_residual": float(max(
            run["max_global_mass_balance_relative_residual"]
            for run in raw_runs)),
        "candidate_elapsed_seconds_sum": float(sum(
            run["elapsed_seconds"] for run in raw_runs)),
    }
    decision = {
        "numerical_credibility_gate": numerical_gate,
        "time_only_development_gate": analyses[
            "S0_integer_space"]["development_gate"],
        "time_increment_on_fixed_nf_space_gate": analyses[
            "S1_fixed_nf_space"]["development_gate"],
        "selected_alpha_cross_spatial_stability_gate": alpha_stability_gate,
        "selected_alpha_cross_spatial_difference": selected_alpha_difference,
        "spatial_condition_effect": spatial_condition_effect,
        "inherited_desorption_algorithm_capability_gate": (
            inherited_capability_gate),
        "physical_confirmation": "NOT_ESTABLISHED_DATA_ABSENT",
    }
    if (numerical_gate and alpha_stability_gate
            and decision["time_only_development_gate"]
            and decision["time_increment_on_fixed_nf_space_gate"]):
        direction = "GO_INDEPENDENT_REAL_CONFIRMATION"
    elif numerical_gate and inherited_capability_gate:
        direction = "HOLD_FIELD_CLAIM_RETAIN_CONTROLLED_TIME_MEMORY_RESEARCH"
    else:
        direction = "REVISE_NUMERICS_OR_IDENTIFIABILITY_BEFORE_EXTENSION"
    decision["direction"] = direction
    decision["claim_boundary"] = (
        "The run isolates one time-order selection under two fixed spatial "
        "profiles. Barnett remains development data, inherited synthetic "
        "controls establish algorithm capability only, and no real "
        "independent physical confirmation data are present.")

    score_rows = []
    prediction_rows = []
    for profile_id, records in scores_by_profile.items():
        for item in records:
            alpha = (item["populations"][0]["alpha"]
                     if len(item["populations"]) == 1 else 1.0)
            score_rows.append({
                "spatial_profile_id": profile_id,
                "time_model_id": item["time_model_id"],
                "family": item["family"], "alpha": alpha,
                "parameter_count": item["parameter_count"],
                "training_log_sse": item["training"]["log_sse"],
                "training_log_rmse": item["training"]["log_rmse"],
                "training_aicc": item["training"]["aicc"],
                "post_800_log_rmse": item["post_800"]["log_rmse"],
                "post_800_linear_rmse": item["post_800"]["linear_rmse"],
                "max_scaled_residual": item["max_scaled_residual"],
                "mass_balance_relative_residual": item[
                    "max_global_mass_balance_relative_residual"],
            })
        best_caputo, best_integer = selected[profile_id]
        for role, item in (("selected_caputo", best_caputo),
                           ("training_selected_integer", best_integer)):
            prediction_rows.extend({
                "spatial_profile_id": profile_id, "role": role,
                "time_model_id": item["time_model_id"],
                "time_day": float(t), "observed": float(q),
                "prediction": float(p),
                "data_role": ("training" if is_training
                              else "post_800_development"),
            } for t, q, p, is_training in zip(
                field_t, field_q, item["prediction"], training))

    results = {
        "status": "complete_staged_fixed_spatial_time_fractional_validation",
        "protocol": protocol,
        "data_audit": {
            "observation_count": int(field_t.size),
            "training_count": int(training.sum()),
            "post_800_development_count": int((~training).sum()),
            "real_independent_records": 0,
        },
        "spatial_profile_analyses": analyses,
        "numerical_summary": numerical_summary,
        "model_scores": [compact_score(item) for records in
                         scores_by_profile.values() for item in records],
        "inherited_verified_evidence": inherited,
        "decision": decision,
        "provenance": {
            "created_local": time.strftime("%Y-%m-%d %H:%M:%S"),
            "cache_aware_orchestration_elapsed_seconds": float(
                time.perf_counter() - started),
            "python": platform.python_version(),
            "files_sha256": {path.name: sha256(path) for path in (
                SOLVER_FILE, MEMORY_FILE, REDUCED_FILE, FIELD_FILE,
                COMMON_FILE, PROTOCOL_FILE, V1_RESULTS_FILE,
                Path(__file__).resolve())},
        },
    }
    (OUT / "time_fractional_staged_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(OUT / "staged_model_scores.csv", score_rows)
    write_csv(OUT / "selected_model_predictions.csv", prediction_rows)
    write_csv(OUT / "stage_gates.csv", [
        {"gate": key, "value": value}
        for key, value in decision.items()
        if key not in {"claim_boundary", "direction"}])
    make_plots(field_t, field_q, scores_by_profile, analyses, selected)
    print(json.dumps(decision, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    from argparse import ArgumentParser
    ArgumentParser(description=__doc__).parse_args()
    main()
