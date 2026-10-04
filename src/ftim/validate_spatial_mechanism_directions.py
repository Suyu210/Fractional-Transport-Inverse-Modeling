"""Validate finite-horizon NF transport, local refinement, and spatial data value."""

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
from scipy import ndimage, sparse

from . import spatial_multiscale_models as sm


ROOT = REPOSITORY_ROOT
SOLVER_FILE = SOURCE_ROOT / 'baseline.py'
FIELD_FILE = DATA_ROOT / 'barnett_digitized.csv'
COMMON_RESULT_FILE = (
    result_path('barnett_knudsen_fixed_strict_20260815', 'rerun_metrics.json'))
PROTOCOL_FILE = (
    CONFIG_ROOT / 'spatial_mechanism_direction_protocol.json')
OUT = OUTPUT_ROOT / 'spatial_mechanism_direction_20260816'
PDE_CHECKPOINT = OUT / "full_pde_checkpoint.json"





def sha256(path):
    digest = hashlib.sha256()
    digest.update(Path(path).read_bytes())
    return digest.hexdigest()


def load_field_data():
    data = np.genfromtxt(FIELD_FILE, delimiter=",", names=True)
    return (np.asarray(data["time_day"], dtype=float),
            np.asarray(data["gas_rate_1e5_m3_day"], dtype=float))


def metrics(observed, predicted):
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    residual = predicted - observed
    log_residual = np.log(np.maximum(predicted, 1.0e-12)) - np.log(observed)
    return {
        "linear_rmse": float(np.sqrt(np.mean(residual ** 2))),
        "mae": float(np.mean(np.abs(residual))),
        "log_rmse": float(np.sqrt(np.mean(log_residual ** 2))),
    }


def checkpoint_hashes():
    return {
        "solver_sha256": sha256(SOLVER_FILE),
        "protocol_sha256": sha256(PROTOCOL_FILE),
        "common_sha256": sha256(COMMON_RESULT_FILE),
        "field_sha256": sha256(FIELD_FILE),
        "model_sha256": sha256(SOURCE_ROOT / 'spatial_multiscale_models.py'),
        "driver_sha256": sha256(Path(__file__).resolve()),
    }


def load_pde_checkpoint():
    if not PDE_CHECKPOINT.exists():
        return {}
    checkpoint = json.loads(PDE_CHECKPOINT.read_text(encoding="utf-8"))
    if any(checkpoint.get(key) != value
           for key, value in checkpoint_hashes().items()):
        return {}
    return checkpoint.get("records", {})


def write_pde_checkpoint(records):
    PDE_CHECKPOINT.write_text(json.dumps({
        **checkpoint_hashes(),
        "records": records,
    }, indent=2), encoding="utf-8")


def full_pde_screen(solver, base, field_t, field_q, protocol):
    settings = protocol["full_pde_screen"]
    model_class = sm.make_truncated_four_equation_model(solver)
    records = load_pde_checkpoint()
    train = field_t <= 800.0
    solve_times = np.unique(np.r_[0.0, field_t])
    for case in settings["cases"]:
        if case["id"] in records:
            print(f"[PDE resume] {case['id']}", flush=True)
            continue
        parameters = replace(
            base, nx=int(settings["grid"]["nx"]),
            ny=int(settings["grid"]["ny"]),
            s_ke=2.0, s_ma=2.0,
            s_nf=(2.0 if case["integer"] else float(settings["s_nf"])))
        started = time.perf_counter()
        try:
            if case["integer"]:
                model = solver.FourEquationModel(
                    parameters, fractional_pressure=False,
                    fractional_diffusion=False, fractional_nf_pressure=False)
            else:
                model = model_class(
                    parameters,
                    interaction_length_m=case["interaction_length_m"],
                    tempering_length_m=case["tempering_length_m"])
            _, rate = model.solve(
                solve_times, max_step=float(settings["max_step_day"]))
            prediction = np.interp(field_t, solve_times, rate)
            record = {
                **case,
                "success": True,
                "elapsed_seconds": float(time.perf_counter() - started),
                "training": metrics(field_q[train], prediction[train]),
                "validation": metrics(field_q[~train], prediction[~train]),
                "all_data": metrics(field_q, prediction),
                "prediction": prediction.tolist(),
            }
        except (RuntimeError, ValueError, FloatingPointError,
                np.linalg.LinAlgError) as exc:
            record = {**case, "success": False,
                      "elapsed_seconds": float(time.perf_counter() - started),
                      "error": str(exc)}
        records[case["id"]] = record
        write_pde_checkpoint(records)
        print(f"[PDE] {case['id']}: success={record['success']}, "
              f"seconds={record['elapsed_seconds']:.1f}", flush=True)
    successful = [records[case["id"]] for case in settings["cases"]
                  if records.get(case["id"], {}).get("success")]
    by_id = {item["id"]: item for item in successful}
    integer = np.asarray(by_id["integer"]["prediction"])
    global_riesz = np.asarray(by_id["global_riesz"]["prediction"])
    for record in successful:
        prediction = np.asarray(record["prediction"])
        record["relative_l2_contrast_from_integer"] = float(
            np.linalg.norm(prediction - integer)
            / max(np.linalg.norm(integer), 1.0e-300))
        record["relative_l2_contrast_from_global_riesz"] = float(
            np.linalg.norm(prediction - global_riesz)
            / max(np.linalg.norm(global_riesz), 1.0e-300))
    return successful


def nonlocal_laplacian(solver, parameters, interaction, tempering):
    flux = sm.TruncatedTemperedRieszFlux(
        parameters, solver, interaction_length_m=interaction,
        tempering_length_m=tempering)
    matrix_x, matrix_y = flux.matrices(parameters.s_nf)
    generator = (
        sparse.kron(sparse.csr_matrix(matrix_x),
                    sparse.eye(parameters.ny, format="csr"))
        + sparse.kron(sparse.eye(parameters.nx, format="csr"),
                      sparse.csr_matrix(matrix_y)))
    return (-generator).tocsr()


def simulate_candidate(solver, settings, candidate):
    grid = settings["grid"]
    nx, ny = int(grid["nx"]), int(grid["ny"])
    parameters = solver.Parameters(
        lx=float(grid["lx_m"]), ly=float(grid["ly_m"]),
        nx=nx, ny=ny, s_nf=float(settings["s_nf"]))
    laplacian = nonlocal_laplacian(
        solver, parameters, candidate["interaction_length_m"],
        candidate["tempering_length_m"])
    identity = sparse.eye(nx * ny, format="csr")
    mass = np.ones(nx * ny, dtype=float)
    well = 19 * ny + ny // 2
    injector = 3 * ny + ny // 2
    sensors = [5 * ny + 3, 9 * ny + 6,
               13 * ny + 8, 17 * ny + 6]
    times = np.asarray(settings["times"], dtype=float)
    pressure = sm.simulate_linear_transient(
        laplacian, mass, identity, initial_fine=np.ones(nx * ny),
        well_fine_index=well, sensor_fine_indices=sensors, times=times,
        dt=float(settings["dt"]),
        sink_strength=float(settings["sink_strength"]),
        diffusion_scale=float(settings["diffusion_scale"]))
    tracer_initial = np.zeros(nx * ny, dtype=float)
    tracer_initial[injector] = 1.0
    tracer = sm.simulate_linear_transient(
        laplacian, mass, identity, initial_fine=tracer_initial,
        well_fine_index=well, sensor_fine_indices=sensors, times=times,
        dt=float(settings["dt"]),
        sink_strength=float(settings["sink_strength"]),
        diffusion_scale=float(settings["diffusion_scale"]))
    return pressure, tracer


def candidate_channels(simulation, role):
    pressure, tracer = simulation
    channels = [pressure.well_rate[1:]]
    if role in ("pressure_interference", "pressure_plus_tracer"):
        channels.extend(1.0 - pressure.sensor_values[1:, column]
                        for column in range(pressure.sensor_values.shape[1]))
    if role == "pressure_plus_tracer":
        channels.append(tracer.well_rate[1:])
        channels.extend(tracer.sensor_values[1:, column]
                        for column in range(tracer.sensor_values.shape[1]))
    return [np.asarray(channel, dtype=float) for channel in channels]


def selection_experiment(simulations, truth_id, role, noise, replicates, rng):
    truth = candidate_channels(simulations[truth_id], role)
    scales = [max(float(np.max(np.abs(channel))), 1.0e-5)
              for channel in truth]
    counts = {candidate_id: 0 for candidate_id in simulations}
    margins = []
    for _ in range(replicates):
        observed = [
            channel + rng.normal(0.0, noise * scale, channel.size)
            for channel, scale in zip(truth, scales)]
        scores = {}
        for candidate_id, simulation in simulations.items():
            prediction = candidate_channels(simulation, role)
            scores[candidate_id] = float(sum(
                np.sum(((obs - pred) / scale) ** 2)
                for obs, pred, scale in zip(observed, prediction, scales)))
        ordered = sorted(scores.items(), key=lambda item: item[1])
        counts[ordered[0][0]] += 1
        margins.append(float(ordered[1][1] - ordered[0][1]))
    return {
        "truth_id": truth_id,
        "role": role,
        "noise_relative": float(noise),
        "replicates": int(replicates),
        "selection_counts": counts,
        "truth_selection_rate": float(counts[truth_id] / replicates),
        "median_best_to_second_sse_margin": float(np.median(margins)),
    }


def synthetic_spatial_screen(solver, protocol):
    settings = protocol["synthetic_spatial_data"]
    simulations = {}
    for candidate in settings["candidates"]:
        simulations[candidate["id"]] = simulate_candidate(
            solver, settings, candidate)
        print(f"[spatial candidate] {candidate['id']}", flush=True)
    rng = np.random.default_rng(int(settings["random_seed"]))
    roles = ("well_rate_only", "pressure_interference",
             "pressure_plus_tracer")
    records = []
    for truth_id in (settings["finite_truth_id"],
                     settings["global_truth_id"]):
        for noise in settings["noise_relative"]:
            for role in roles:
                result = selection_experiment(
                    simulations, truth_id, role, float(noise),
                    int(settings["replicates"]), rng)
                records.append(result)
                print(f"[selection] truth={truth_id}, noise={noise}, "
                      f"role={role}: {result['truth_selection_rate']:.3f}",
                      flush=True)
    primary_noise = float(settings["primary_noise_relative"])

    def get(truth, role):
        return next(item for item in records
                    if item["truth_id"] == truth
                    and item["role"] == role
                    and item["noise_relative"] == primary_noise)

    finite_well = get(settings["finite_truth_id"], "well_rate_only")
    finite_pressure = get(
        settings["finite_truth_id"], "pressure_interference")
    finite_combined = get(
        settings["finite_truth_id"], "pressure_plus_tracer")
    global_pressure = get(
        settings["global_truth_id"], "pressure_interference")
    gates = protocol["direction_gates"]
    analysis = {
        "finite_truth_well_only_selection_rate": finite_well[
            "truth_selection_rate"],
        "finite_truth_pressure_selection_rate": finite_pressure[
            "truth_selection_rate"],
        "finite_truth_combined_selection_rate": finite_combined[
            "truth_selection_rate"],
        "global_truth_pressure_selection_rate": global_pressure[
            "truth_selection_rate"],
        "pressure_selection_gain_over_well_only": float(
            finite_pressure["truth_selection_rate"]
            - finite_well["truth_selection_rate"]),
    }
    analysis["finite_truth_spatial_gate"] = bool(
        analysis["finite_truth_pressure_selection_rate"]
        >= gates["spatial_finite_truth_selection_rate_min"])
    analysis["global_truth_spatial_negative_control_gate"] = bool(
        analysis["global_truth_pressure_selection_rate"]
        >= gates["spatial_global_truth_selection_rate_min"])
    analysis["spatial_data_increment_gate"] = bool(
        analysis["pressure_selection_gain_over_well_only"]
        >= gates["spatial_selection_gain_over_well_only_min"])
    return records, analysis, simulations


def multiscale_one_realization(settings, seed):
    nx = int(settings["fine_grid"]["nx"])
    ny = int(settings["fine_grid"]["ny"])
    block_x = int(settings["block"]["nx"])
    block_y = int(settings["block"]["ny"])
    permeability = sm.fracture_permeability(nx, ny, seed)
    fine_laplacian = sm.graph_laplacian(permeability)
    fine_identity = sparse.eye(nx * ny, format="csr")
    fine_mass = np.ones(nx * ny, dtype=float)
    global_p, _ = sm.block_aggregation(nx, ny, block_x, block_y)
    closure_laplacian, closure_mass = sm.galerkin_system(
        fine_laplacian, global_p)
    naive_field = sm.block_average_field(permeability, block_x, block_y)
    naive_laplacian = sm.graph_laplacian(naive_field)
    naive_mass = np.full(naive_laplacian.shape[0], block_x * block_y,
                         dtype=float)
    well_point = (nx - 6, ny // 2)
    injector_point = (4, ny // 2)
    base_mask = sm.local_refinement_mask(
        permeability, [well_point, injector_point],
        radius_cells=int(settings["endpoint_radius_cells"]))
    fracture_mask = permeability >= float(
        settings["local_fracture_threshold"])
    local_mask = ndimage.binary_dilation(
        base_mask | fracture_mask,
        iterations=int(settings["local_dilation_layers"]))
    local_p, _ = sm.block_aggregation(
        nx, ny, block_x, block_y, local_mask)
    local_laplacian, local_mass = sm.galerkin_system(
        fine_laplacian, local_p)
    well = well_point[0] * ny + well_point[1]
    injector = injector_point[0] * ny + injector_point[1]
    sensors = [8 * ny + 4, 18 * ny + ny // 2,
               30 * ny + min(ny - 1, ny // 2 + 2),
               38 * ny + ny // 2]
    times = np.asarray(settings["times"], dtype=float)
    models = {
        "fine_reference": (fine_laplacian, fine_mass, fine_identity),
        "naive_block_average": (naive_laplacian, naive_mass, global_p),
        "global_flux_closure": (
            closure_laplacian, closure_mass, global_p),
        "nf_hf_local_refinement": (
            local_laplacian, local_mass, local_p),
    }
    pressure = {}
    tracer = {}
    tracer_initial = np.zeros(nx * ny, dtype=float)
    tracer_initial[injector] = 1.0
    for model_name, (laplacian, mass, prolongation) in models.items():
        pressure[model_name] = sm.simulate_linear_transient(
            laplacian, mass, prolongation,
            initial_fine=np.ones(nx * ny), well_fine_index=well,
            sensor_fine_indices=sensors, times=times,
            dt=float(settings["dt"]),
            sink_strength=float(settings["sink_strength"]),
            diffusion_scale=float(settings["pressure_diffusion_scale"]))
        tracer[model_name] = sm.simulate_linear_transient(
            laplacian, mass, prolongation,
            initial_fine=tracer_initial, well_fine_index=well,
            sensor_fine_indices=sensors, times=times,
            dt=float(settings["dt"]),
            sink_strength=float(settings["sink_strength"]),
            diffusion_scale=float(settings["tracer_diffusion_scale"]))
    reference_pressure = pressure["fine_reference"]
    reference_tracer = tracer["fine_reference"]
    records = []
    for model_name, (_, mass, _) in models.items():
        pressure_result = pressure[model_name]
        tracer_result = tracer[model_name]
        records.append({
            "seed": int(seed),
            "model": model_name,
            "dof": int(mass.size),
            "dof_fraction_of_fine": float(mass.size / (nx * ny)),
            "pressure_well_rate_relative_rmse": sm.relative_rmse(
                reference_pressure.well_rate, pressure_result.well_rate),
            "pressure_sensor_drawdown_relative_rmse": sm.relative_rmse(
                1.0 - reference_pressure.sensor_values,
                1.0 - pressure_result.sensor_values),
            "tracer_producer_rate_relative_rmse": sm.relative_rmse(
                reference_tracer.well_rate, tracer_result.well_rate),
            "tracer_sensor_relative_rmse": sm.relative_rmse(
                reference_tracer.sensor_values, tracer_result.sensor_values),
            "pressure_plus_tracer_elapsed_seconds": float(
                pressure_result.elapsed_seconds + tracer_result.elapsed_seconds),
        })
    example = {
        "seed": int(seed), "times": times.tolist(),
        "pressure": {name: {
            "well_rate": result.well_rate.tolist(),
            "sensor_values": result.sensor_values.tolist()}
            for name, result in pressure.items()},
        "tracer": {name: {
            "producer_rate": result.well_rate.tolist(),
            "sensor_values": result.sensor_values.tolist()}
            for name, result in tracer.items()},
        "permeability": permeability.tolist(),
        "local_refine_mask": local_mask.astype(int).tolist(),
    }
    return records, example


def multiscale_screen(protocol):
    settings = protocol["multiscale_screen"]
    records = []
    example = None
    for offset in range(int(settings["realizations"])):
        seed = int(settings["random_seed"]) + offset
        realization_records, realization_example = multiscale_one_realization(
            settings, seed)
        records.extend(realization_records)
        if example is None:
            example = realization_example
        print(f"[multiscale] {offset + 1}/{settings['realizations']}",
              flush=True)
    aggregate = {}
    for model_name in sorted({item["model"] for item in records}):
        subset = [item for item in records if item["model"] == model_name]
        aggregate[model_name] = {
            field: float(np.median([item[field] for item in subset]))
            for field in (
                "dof", "dof_fraction_of_fine",
                "pressure_well_rate_relative_rmse",
                "pressure_sensor_drawdown_relative_rmse",
                "tracer_producer_rate_relative_rmse",
                "tracer_sensor_relative_rmse",
                "pressure_plus_tracer_elapsed_seconds")
        }
    local = aggregate["nf_hf_local_refinement"]
    naive = aggregate["naive_block_average"]
    gates = protocol["direction_gates"]
    analysis = {
        "local_pressure_sensor_error_fraction_of_naive": float(
            local["pressure_sensor_drawdown_relative_rmse"]
            / naive["pressure_sensor_drawdown_relative_rmse"]),
        "local_tracer_sensor_error_fraction_of_naive": float(
            local["tracer_sensor_relative_rmse"]
            / naive["tracer_sensor_relative_rmse"]),
        "local_median_dof_fraction_of_fine": local["dof_fraction_of_fine"],
        "local_median_runtime_fraction_of_fine": float(
            local["pressure_plus_tracer_elapsed_seconds"]
            / aggregate["fine_reference"][
                "pressure_plus_tracer_elapsed_seconds"]),
    }
    local_records = {
        item["seed"]: item for item in records
        if item["model"] == "nf_hf_local_refinement"}
    naive_records = {
        item["seed"]: item for item in records
        if item["model"] == "naive_block_average"}

    def pairwise_win_rate(field):
        seeds = sorted(set(local_records) & set(naive_records))
        return float(np.mean([
            local_records[seed][field] < naive_records[seed][field]
            for seed in seeds]))

    analysis.update({
        "local_pressure_sensor_pairwise_win_rate": pairwise_win_rate(
            "pressure_sensor_drawdown_relative_rmse"),
        "local_tracer_sensor_pairwise_win_rate": pairwise_win_rate(
            "tracer_sensor_relative_rmse"),
        "local_tracer_producer_pairwise_win_rate": pairwise_win_rate(
            "tracer_producer_rate_relative_rmse"),
        "local_tracer_sensor_relative_rmse_max": float(max(
            item["tracer_sensor_relative_rmse"]
            for item in local_records.values())),
        "local_tracer_producer_relative_rmse_max": float(max(
            item["tracer_producer_rate_relative_rmse"]
            for item in local_records.values())),
    })
    analysis["local_pressure_gate"] = bool(
        analysis["local_pressure_sensor_error_fraction_of_naive"]
        <= gates["local_pressure_sensor_error_fraction_of_naive_max"])
    analysis["local_tracer_gate"] = bool(
        analysis["local_tracer_sensor_error_fraction_of_naive"]
        <= gates["local_tracer_sensor_error_fraction_of_naive_max"])
    analysis["local_dof_gate"] = bool(
        analysis["local_median_dof_fraction_of_fine"]
        <= gates["local_dof_fraction_of_fine_max"])
    analysis["local_refinement_value_gate"] = bool(
        analysis["local_pressure_gate"]
        and analysis["local_tracer_gate"]
        and analysis["local_dof_gate"])
    return records, aggregate, analysis, example


def direction_decision(spatial_analysis, multiscale_analysis, aggregate,
                       pde_records):
    finite_horizon = bool(
        spatial_analysis["finite_truth_spatial_gate"]
        and spatial_analysis["global_truth_spatial_negative_control_gate"])
    spatial_data = bool(spatial_analysis["spatial_data_increment_gate"])
    local_refinement = bool(
        multiscale_analysis["local_refinement_value_gate"])
    closure = aggregate["global_flux_closure"]
    naive = aggregate["naive_block_average"]
    closure_better = bool(
        closure["pressure_sensor_drawdown_relative_rmse"]
        < naive["pressure_sensor_drawdown_relative_rmse"]
        and closure["tracer_sensor_relative_rmse"]
        < naive["tracer_sensor_relative_rmse"])
    max_field_contrast = max(
        item["relative_l2_contrast_from_integer"] for item in pde_records)
    return {
        "finite_horizon_operator_direction": (
            "GO_PROTOTYPE" if finite_horizon else "NO_GO"),
        "nf_hf_local_refinement_direction": (
            "GO_PROTOTYPE" if local_refinement else "NO_GO"),
        "global_piecewise_constant_flux_closure_direction": (
            "GO" if closure_better else "NO_GO_AS_STANDALONE"),
        "spatial_pressure_tracer_data_direction": (
            "REQUIRED_AND_HIGH_VALUE" if spatial_data else "NO_INCREMENT"),
        "barnett_max_relative_curve_contrast": float(max_field_contrast),
        "physical_confirmation": (
            "not established; Barnett still lacks pressure interference, "
            "tracer, second-well, and independently measured interaction length"),
    }


def write_csv(path, rows):
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def make_plots(field_t, field_q, pde_records, selection_records,
               aggregate, example):
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    ax.scatter(field_t, field_q, color="#202020", s=32,
               label="Digitized Barnett observations", zorder=3)
    colors = {"integer": "#4878A8", "global_riesz": "#D65F5F",
              "truncated_61m": "#2A9D6F",
              "truncated_tempered_61m": "#8C6BB1"}
    for item in pde_records:
        if item["id"] in colors:
            ax.plot(field_t, item["prediction"], color=colors[item["id"]],
                    label=item["id"])
    ax.set(xlabel="Time (day)", ylabel="Gas rate (1e5 m3/day)",
           title="Barnett directional screen of finite-horizon NF operators")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "barnett_finite_horizon_screen.png", dpi=180)
    plt.close(fig)

    primary = [item for item in selection_records
               if item["noise_relative"] == 0.02]
    finite_truth = next(item["truth_id"] for item in primary
                        if item["truth_id"] != "global")
    roles = ["well_rate_only", "pressure_interference",
             "pressure_plus_tracer"]
    x = np.arange(len(roles))
    finite = [next(item["truth_selection_rate"] for item in primary
                   if item["truth_id"] == finite_truth
                   and item["role"] == role) for role in roles]
    global_rate = [next(item["truth_selection_rate"] for item in primary
                        if item["truth_id"] == "global"
                        and item["role"] == role) for role in roles]
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    ax.bar(x - 0.18, finite, width=0.36, color="#2A9D6F",
           label="Finite-horizon truth")
    ax.bar(x + 0.18, global_rate, width=0.36, color="#4878A8",
           label="Global truth negative control")
    ax.axhline(0.9, color="#777777", linestyle="--", linewidth=1)
    ax.set_xticks(x, ["Well rate", "Pressure array", "Pressure + tracer"])
    ax.set_ylim(0.0, 1.05)
    ax.set(ylabel="Correct model selection rate",
           title="Incremental information from spatial observations")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "spatial_data_selection_rates.png", dpi=180)
    plt.close(fig)

    models = ["naive_block_average", "global_flux_closure",
              "nf_hf_local_refinement"]
    pressure_error = [aggregate[name][
        "pressure_sensor_drawdown_relative_rmse"] for name in models]
    tracer_error = [aggregate[name]["tracer_sensor_relative_rmse"]
                    for name in models]
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    x = np.arange(len(models))
    ax.bar(x - 0.18, pressure_error, width=0.36, color="#4878A8",
           label="Pressure interference")
    ax.bar(x + 0.18, tracer_error, width=0.36, color="#D65F5F",
           label="Tracer")
    ax.set_xticks(x, ["Naive coarse", "P^T A P closure", "NF/HF local"])
    ax.set(ylabel="Median relative RMSE",
           title="Twelve fracture-network realizations")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "multiscale_model_errors.png", dpi=180)
    plt.close(fig)

    times = np.asarray(example["times"])
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2))
    for model_name, color in (("fine_reference", "#202020"),
                              ("naive_block_average", "#D65F5F"),
                              ("global_flux_closure", "#8C6BB1"),
                              ("nf_hf_local_refinement", "#2A9D6F")):
        axes[0].plot(times, example["pressure"][model_name]["well_rate"],
                     color=color, label=model_name)
        axes[1].plot(times, example["tracer"][model_name]["producer_rate"],
                     color=color, label=model_name)
    axes[0].set(xlabel="Time", ylabel="Producer pressure-rate proxy",
                title="Pressure transient")
    axes[1].set(xlabel="Time", ylabel="Tracer producer flux",
                title="Tracer breakthrough")
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "multiscale_example_transients.png", dpi=180)
    plt.close(fig)


def main():
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(PROTOCOL_FILE.read_text(encoding="utf-8"))
    solver = _module_baseline
    prior = json.loads(COMMON_RESULT_FILE.read_text(encoding="utf-8"))
    base = solver.Parameters(**prior["integer_parameters"])
    field_t, field_q = load_field_data()

    pde_records = full_pde_screen(
        solver, base, field_t, field_q, protocol)
    selection_records, spatial_analysis, simulations = (
        synthetic_spatial_screen(solver, protocol))
    multiscale_records, aggregate, multiscale_analysis, example = (
        multiscale_screen(protocol))
    decision = direction_decision(
        spatial_analysis, multiscale_analysis, aggregate, pde_records)
    results = {
        "status": "complete_directional_spatial_mechanism_validation",
        "protocol": protocol,
        "full_pde_barnett_screen": pde_records,
        "synthetic_spatial_data": {
            "selection_records": selection_records,
            "analysis": spatial_analysis,
        },
        "multiscale_screen": {
            "records": multiscale_records,
            "aggregate_medians": aggregate,
            "analysis": multiscale_analysis,
            "example": example,
        },
        "direction_decision": decision,
        "evidence_boundaries": [
            "Finite-horizon identification is verified on synthetic data only.",
            "The local-refinement prototype is a linear graph-flow surrogate, not the nonlinear four-continuum solver.",
            "The P^T A P closure uses piecewise-constant aggregates and is a deliberately minimal closure baseline.",
            "Barnett has one digitized rate series and cannot confirm spatial mechanism claims."
        ],
        "provenance": {
            "created_local": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_seconds": float(time.perf_counter() - started),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "files_sha256": {path.name: sha256(path) for path in (
                SOLVER_FILE, FIELD_FILE, COMMON_RESULT_FILE, PROTOCOL_FILE,
                SOURCE_ROOT / 'spatial_multiscale_models.py', Path(__file__).resolve())},
        },
    }
    (OUT / "spatial_mechanism_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(OUT / "barnett_finite_horizon_runs.csv", pde_records)
    write_csv(OUT / "spatial_selection_experiments.csv", selection_records)
    write_csv(OUT / "multiscale_realizations.csv", multiscale_records)
    make_plots(field_t, field_q, pde_records, selection_records,
               aggregate, example)
    print(json.dumps(decision, ensure_ascii=False, indent=2), flush=True)
    print(f"Wrote results to {OUT}", flush=True)


if __name__ == "__main__":
    from argparse import ArgumentParser
    ArgumentParser(description=__doc__).parse_args()
    main()
