"""Unified validation of physical horizon, local refinement, and grid stability."""

from __future__ import annotations

from .paths import REPOSITORY_ROOT, SOURCE_ROOT, DATA_ROOT, CONFIG_ROOT, OUTPUT_ROOT, result_path
from . import baseline as _module_baseline
from . import spatial_multiscale_models as _module_spatial_multiscale_models

import ast
from collections import Counter
import csv
import hashlib
import json
import platform
from pathlib import Path
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy import ndimage, sparse


ROOT = REPOSITORY_ROOT
PROTOCOL_FILE = CONFIG_ROOT / 'spatial_scale_stability_protocol.json'
SOLVER_FILE = SOURCE_ROOT / 'baseline.py'
MODEL_FILE = SOURCE_ROOT / 'spatial_multiscale_models.py'
GRID_RESULT_FILE = result_path('spatial_grid_direction_20260816', 'production_grid_runs.csv')
OUT = OUTPUT_ROOT / 'spatial_scale_stability_20260817'





def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cell_centers(nx, ny, lx, ly):
    x = (np.arange(nx) + 0.5) * lx / nx
    y = (np.arange(ny) + 0.5) * ly / ny
    return np.meshgrid(x, y, indexing="ij")


def physical_fracture_field(nx, ny, lx, ly):
    """Grid-independent NF/HF geometry sampled at cell centers."""
    xx, yy = cell_centers(nx, ny, lx, ly)
    dx, dy = lx / nx, ly / ny
    field = np.ones((nx, ny), dtype=float)
    hf_width = max(4.0, 0.65 * dy)
    hf = (xx >= 0.42 * lx) & (np.abs(yy - 0.50 * ly) <= hf_width)
    nf_width = max(3.0, 0.55 * max(dx, dy))
    nf_center = 0.48 * ly + 0.16 * ly * np.sin(2.0 * np.pi * xx / lx)
    nf_main = (xx <= 0.72 * lx) & (np.abs(yy - nf_center) <= nf_width)
    branch_center = 0.18 * ly + 0.42 * ly * xx / lx
    nf_branch = ((xx >= 0.18 * lx) & (xx <= 0.70 * lx)
                 & (np.abs(yy - branch_center) <= 0.75 * nf_width))
    field[nf_main | nf_branch] = 25.0
    field[hf] = 160.0
    field[hf & (nf_main | nf_branch)] = 220.0
    return field


def physical_index(nx, ny, lx, ly, xy_fraction):
    i = min(nx - 1, max(0, int(float(xy_fraction[0]) * nx)))
    j = min(ny - 1, max(0, int(float(xy_fraction[1]) * ny)))
    return i * ny + j


def pressure_pulse(nx, ny, lx, ly, settings):
    xx, yy = cell_centers(nx, ny, lx, ly)
    center = settings["center_xy_fraction"]
    x0, y0 = float(center[0]) * lx, float(center[1]) * ly
    sigma = float(settings["sigma_m"])
    return np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2)
                  / (2.0 * sigma ** 2)).ravel()


def candidates(protocol):
    output = [{"id": "integer", "family": "integer", "order": 2.0,
               "interaction_length_m": None, "tempering_length_m": None}]
    for order in protocol["candidate_orders"]:
        output.append({
            "id": f"global_s{order:.2f}", "family": "global",
            "order": float(order), "interaction_length_m": None,
            "tempering_length_m": None,
        })
        for length in protocol["candidate_interaction_lengths_m"]:
            output.append({
                "id": f"finite_s{order:.2f}_l{length:.0f}m",
                "family": "finite", "order": float(order),
                "interaction_length_m": float(length),
                "tempering_length_m": float(length),
            })
    return output


def make_resolution_specs(protocol, permeability_fine):
    domain = protocol["physical_domain"]
    specs = []
    for item in domain["uniform_inference_grids"]:
        specs.append({"id": item["id"], "kind": "uniform",
                      "nx": int(item["nx"]), "ny": int(item["ny"])})

    local = domain["local_refinement"]
    nx, ny = int(local["fine_nx"]), int(local["fine_ny"])
    points = [physical_index(
        nx, ny, float(domain["lx_m"]), float(domain["ly_m"]),
        protocol["producer_xy_fraction"])]
    points.extend(physical_index(
        nx, ny, float(domain["lx_m"]), float(domain["ly_m"]), xy)
                  for xy in protocol["sensor_xy_fractions"])
    point_pairs = [(point // ny, point % ny) for point in points]
    mask = permeability_fine >= float(local["fracture_threshold"])
    ii, jj = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    radius = int(local["endpoint_radius_cells"])
    for i, j in point_pairs:
        mask |= (ii - i) ** 2 + (jj - j) ** 2 <= radius ** 2
    mask = ndimage.binary_dilation(
        mask, iterations=int(local["dilation_layers"]))
    prolongation, _ = MULTISCALE.block_aggregation(
        nx, ny, int(local["block_nx"]), int(local["block_ny"]), mask)
    specs.append({"id": local["id"], "kind": "local", "nx": nx,
                  "ny": ny, "prolongation": prolongation,
                  "refine_mask": mask})
    return specs


def simulate_spec(protocol, spec, candidate):
    domain = protocol["physical_domain"]
    lx, ly = float(domain["lx_m"]), float(domain["ly_m"])
    nx, ny = int(spec["nx"]), int(spec["ny"])
    permeability = physical_fracture_field(nx, ny, lx, ly)
    laplacian = MULTISCALE.weighted_finite_horizon_laplacian(
        permeability, lx, ly, float(candidate["order"]), SOLVER,
        interaction_length_m=candidate["interaction_length_m"],
        tempering_length_m=candidate["tempering_length_m"])
    if spec["kind"] == "uniform":
        prolongation = sparse.eye(nx * ny, format="csr")
        mass = np.ones(nx * ny, dtype=float)
    else:
        prolongation = spec["prolongation"]
        laplacian, mass = MULTISCALE.galerkin_system(
            laplacian, prolongation)
    producer = physical_index(
        nx, ny, lx, ly, protocol["producer_xy_fraction"])
    sensor_indices = [producer]
    sensor_indices.extend(physical_index(nx, ny, lx, ly, xy)
                          for xy in protocol["sensor_xy_fractions"])
    initial = pressure_pulse(nx, ny, lx, ly, protocol["pressure_pulse"])
    result = MULTISCALE.simulate_linear_transient(
        laplacian, mass, prolongation, initial_fine=initial,
        well_fine_index=producer, sensor_fine_indices=sensor_indices,
        times=np.asarray(protocol["times"], dtype=float),
        dt=float(protocol["dt"]),
        sink_strength=float(protocol["sink_strength"]),
        diffusion_scale=float(protocol["diffusion_scale"]))
    return {
        "values": result.sensor_values,
        "elapsed_seconds": result.elapsed_seconds,
        "dof": int(laplacian.shape[0]),
        "nnz": int(laplacian.nnz),
    }


def truth_prediction(protocol, truth):
    domain = protocol["physical_domain"]
    grid = domain["truth_grid"]
    spec = {"id": "truth", "kind": "uniform",
            "nx": int(grid["nx"]), "ny": int(grid["ny"])}
    candidate = {
        "id": "truth", "family": "truth",
        "order": float(truth["order"]),
        "interaction_length_m": truth["interaction_length_m"],
        "tempering_length_m": truth["tempering_length_m"],
    }
    return simulate_spec(protocol, spec, candidate)


def vector_masks(protocol):
    times = np.asarray(protocol["times"], dtype=float)
    train_time = (times > 0.0) & (times <= float(protocol["train_time_max"]))
    late_time = times > float(protocol["train_time_max"])
    train_channels = [0] + [1 + int(i) for i in protocol["train_sensor_indices"]]
    holdout_channels = [1 + int(i) for i in protocol["holdout_sensor_indices"]]
    train_pairs = [(t, c) for t in np.flatnonzero(train_time)
                   for c in train_channels]
    holdout_pairs = [(t, c) for t in np.flatnonzero(times > 0.0)
                     for c in holdout_channels]
    holdout_pairs.extend((t, c) for t in np.flatnonzero(late_time)
                         for c in train_channels)
    return train_pairs, holdout_pairs


def normalized_vectors(truth_values, prediction_values, pairs, scales):
    truth = np.array([truth_values[t, c] / scales[c] for t, c in pairs])
    prediction = np.array([
        prediction_values[t, c] / scales[c] for t, c in pairs])
    return truth, prediction


def summarize_replicates(protocol, truth_values, predictions, seed):
    train_pairs, holdout_pairs = vector_masks(protocol)
    scales = np.maximum(np.max(np.abs(truth_values), axis=0), 1.0e-10)
    truth_train, _ = normalized_vectors(
        truth_values, truth_values, train_pairs, scales)
    truth_holdout, _ = normalized_vectors(
        truth_values, truth_values, holdout_pairs, scales)
    candidate_data = {}
    for candidate_id, item in predictions.items():
        _, train = normalized_vectors(
            truth_values, item["values"], train_pairs, scales)
        _, holdout = normalized_vectors(
            truth_values, item["values"], holdout_pairs, scales)
        candidate_data[candidate_id] = {
            "candidate": item["candidate"], "train": train,
            "holdout": holdout,
            "noise_free_train_rmse": float(np.sqrt(np.mean(
                (train - truth_train) ** 2))),
            "holdout_rmse": float(np.sqrt(np.mean(
                (holdout - truth_holdout) ** 2))),
        }
    rng = np.random.default_rng(seed)
    records = []
    noise = float(protocol["noise_relative"])
    for replicate in range(int(protocol["replicates"])):
        noisy = truth_train + rng.normal(0.0, noise, truth_train.size)
        by_family = {}
        for candidate_id, item in candidate_data.items():
            sse = float(np.sum((item["train"] - noisy) ** 2))
            family = item["candidate"]["family"]
            current = by_family.get(family)
            if current is None or sse < current[1]:
                by_family[family] = (candidate_id, sse)
        overall = min(by_family.values(), key=lambda value: value[1])[0]
        selected = candidate_data[overall]
        record = {
            "replicate": replicate,
            "selected_id": overall,
            "selected_family": selected["candidate"]["family"],
        }
        for family, (candidate_id, family_sse) in by_family.items():
            item = candidate_data[candidate_id]
            record[f"{family}_selected_id"] = candidate_id
            record[f"{family}_train_sse"] = family_sse
            record[f"{family}_holdout_rmse"] = item["holdout_rmse"]
        records.append(record)

    family_counts = Counter(item["selected_family"] for item in records)
    finite_ids = [item["finite_selected_id"] for item in records]
    finite_mode = Counter(finite_ids).most_common(1)[0][0]
    finite_candidate = candidate_data[finite_mode]["candidate"]
    global_ids = [item["global_selected_id"] for item in records]
    global_mode = Counter(global_ids).most_common(1)[0][0]
    summary = {
        "family_selection_rates": {
            family: family_counts.get(family, 0) / len(records)
            for family in ("integer", "global", "finite")
        },
        "modal_finite_candidate": finite_mode,
        "modal_finite_order": finite_candidate["order"],
        "modal_finite_interaction_length_m": finite_candidate[
            "interaction_length_m"],
        "modal_global_candidate": global_mode,
        "median_holdout_rmse_by_family": {
            family: float(np.median([
                item[f"{family}_holdout_rmse"] for item in records]))
            for family in ("integer", "global", "finite")
        },
        "noise_free_top_candidates": [
            {
                "id": candidate_id,
                "family": item["candidate"]["family"],
                "order": item["candidate"]["order"],
                "interaction_length_m": item["candidate"][
                    "interaction_length_m"],
                "train_rmse": item["noise_free_train_rmse"],
                "holdout_rmse": item["holdout_rmse"],
            }
            for candidate_id, item in sorted(
                candidate_data.items(),
                key=lambda pair: pair[1]["noise_free_train_rmse"])[:8]
        ],
    }
    errors = summary["median_holdout_rmse_by_family"]
    summary["finite_holdout_improvement_over_integer"] = float(
        1.0 - errors["finite"] / max(errors["integer"], 1.0e-300))
    summary["finite_holdout_improvement_over_global"] = float(
        1.0 - errors["finite"] / max(errors["global"], 1.0e-300))
    return records, summary


def run_synthetic(protocol):
    domain = protocol["physical_domain"]
    lx, ly = float(domain["lx_m"]), float(domain["ly_m"])
    local = domain["local_refinement"]
    permeability_fine = physical_fracture_field(
        int(local["fine_nx"]), int(local["fine_ny"]), lx, ly)
    specs = make_resolution_specs(protocol, permeability_fine)
    truth_grid = domain["truth_grid"]
    specs.append({
        "id": "uniform_64x32_self_check", "kind": "uniform",
        "nx": int(truth_grid["nx"]), "ny": int(truth_grid["ny"]),
    })
    candidate_list = candidates(protocol)
    predictions = {}
    resolution_meta = {}
    for spec in specs:
        predictions[spec["id"]] = {}
        started = time.perf_counter()
        for candidate in candidate_list:
            result = simulate_spec(protocol, spec, candidate)
            result["candidate"] = candidate
            predictions[spec["id"]][candidate["id"]] = result
        example = next(iter(predictions[spec["id"]].values()))
        resolution_meta[spec["id"]] = {
            "kind": spec["kind"], "nx": spec["nx"], "ny": spec["ny"],
            "dof": example["dof"], "nnz": example["nnz"],
            "candidate_runtime_seconds": float(time.perf_counter() - started),
        }
        print(f"[resolution] {spec['id']} complete", flush=True)

    truth_cases = {
        "finite_truth": protocol["finite_truth"],
        "global_truth": protocol["global_negative_truth"],
    }
    output = {"resolution_meta": resolution_meta, "truth_cases": {}}
    all_records = []
    for truth_offset, (truth_id, truth) in enumerate(truth_cases.items()):
        truth_result = truth_prediction(protocol, truth)
        summaries = {}
        for resolution_offset, spec in enumerate(specs):
            records, summary = summarize_replicates(
                protocol, truth_result["values"], predictions[spec["id"]],
                int(protocol["random_seed"]) + 1000 * truth_offset
                + resolution_offset)
            summaries[spec["id"]] = summary
            for item in records:
                all_records.append({"truth": truth_id,
                                    "resolution": spec["id"], **item})
        output["truth_cases"][truth_id] = {
            "truth": truth, "summaries": summaries,
        }
    return output, all_records


def gate_synthetic(protocol, synthetic):
    gates = protocol["gates"]
    finite = synthetic["truth_cases"]["finite_truth"]["summaries"]
    global_truth = synthetic["truth_cases"]["global_truth"]["summaries"]
    strict_ids = ("uniform_24x12", "uniform_48x24",
                  "local_12x6_on_48x24")
    truth_order = float(protocol["finite_truth"]["order"])
    truth_length = float(protocol["finite_truth"]["interaction_length_m"])
    orders = [float(finite[item]["modal_finite_order"]) for item in strict_ids]
    lengths = [float(finite[item]["modal_finite_interaction_length_m"])
               for item in strict_ids]
    meta = synthetic["resolution_meta"]
    local_dof_fraction = float(
        meta["local_12x6_on_48x24"]["dof"]
        / meta["uniform_48x24"]["dof"])
    local_error = finite["local_12x6_on_48x24"][
        "median_holdout_rmse_by_family"]["finite"]
    fine_error = finite["uniform_48x24"][
        "median_holdout_rmse_by_family"]["finite"]
    checks = {
        "finite_family_selection_gate": all(
            finite[item]["family_selection_rates"]["finite"]
            >= gates["finite_family_selection_rate_min"]
            for item in strict_ids),
        "global_negative_control_gate": all(
            global_truth[item]["family_selection_rates"]["global"]
            >= gates["global_truth_global_family_selection_rate_min"]
            for item in strict_ids),
        "order_accuracy_gate": all(
            abs(value - truth_order)
            <= gates["medium_fine_local_order_absolute_error_max"]
            for value in orders),
        "length_accuracy_gate": all(
            abs(value - truth_length)
            <= gates["medium_fine_local_length_absolute_error_m_max"]
            for value in lengths),
        "order_cross_grid_stability_gate": (
            max(orders) - min(orders)
            <= gates["medium_fine_local_order_range_max"]),
        "length_cross_grid_stability_gate": (
            max(lengths) - min(lengths)
            <= gates["medium_fine_local_length_range_m_max"]),
        "holdout_vs_integer_gate": all(
            finite[item]["finite_holdout_improvement_over_integer"]
            >= gates["finite_holdout_improvement_over_integer_min"]
            for item in strict_ids),
        "holdout_vs_global_gate": all(
            finite[item]["finite_holdout_improvement_over_global"]
            >= gates["finite_holdout_improvement_over_global_min"]
            for item in strict_ids),
        "local_accuracy_gate": (
            local_error / max(fine_error, 1.0e-300)
            <= gates["local_holdout_error_fraction_of_fine_max"]),
        "local_dof_gate": (
            local_dof_fraction <= gates["local_dof_fraction_of_fine_max"]),
    }
    return {
        "strict_resolution_ids": list(strict_ids),
        "modal_orders": orders,
        "modal_lengths_m": lengths,
        "order_range": float(max(orders) - min(orders)),
        "length_range_m": float(max(lengths) - min(lengths)),
        "local_dof_fraction_of_fine": local_dof_fraction,
        "local_holdout_error_fraction_of_fine": float(
            local_error / max(fine_error, 1.0e-300)),
        "checks": checks,
        "all_synthetic_gates_pass": bool(all(checks.values())),
    }


def barnett_existing_grid_audit():
    rows = []
    with GRID_RESULT_FILE.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            row["training"] = ast.literal_eval(row["training"])
            row["validation"] = ast.literal_eval(row["validation"])
            rows.append(row)
    grids = sorted({(int(row["nx"]), int(row["ny"])) for row in rows})
    records = []
    for nx, ny in grids:
        available = [row for row in rows
                     if int(row["nx"]) == nx and int(row["ny"]) == ny]
        selected = min(available, key=lambda row: row["training"]["linear_rmse"])
        integer = next(row for row in available if float(row["s_nf"]) == 2.0)
        records.append({
            "nx": nx, "ny": ny,
            "available_orders": [float(row["s_nf"]) for row in available],
            "selected_order_by_training": float(selected["s_nf"]),
            "selected_training_rmse": selected["training"]["linear_rmse"],
            "selected_blind_rmse": selected["validation"]["linear_rmse"],
            "integer_blind_rmse": integer["validation"]["linear_rmse"],
            "blind_improvement_over_integer": float(
                1.0 - selected["validation"]["linear_rmse"]
                / integer["validation"]["linear_rmse"]),
        })
    selected_orders = [item["selected_order_by_training"] for item in records]
    improvements = [item["blind_improvement_over_integer"] for item in records]
    flips = sum(left != right for left, right in zip(
        selected_orders[:-1], selected_orders[1:]))
    return {
        "records": records,
        "selected_order_range": float(max(selected_orders) - min(selected_orders)),
        "adjacent_grid_selection_flips": int(flips),
        "maximum_blind_improvement_over_integer": float(max(improvements)),
        "order_stability_gate": bool(
            max(selected_orders) - min(selected_orders) <= 0.20),
        "predictive_gain_gate": bool(
            min(improvements) >= 0.02),
        "interaction_length_stability": "not_testable_from_single_well_grid_screen",
        "field_confirmation": False,
    }


def write_csv(path, rows):
    if not rows:
        return
    keys = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def make_plots(protocol, synthetic, gate_analysis, barnett):
    finite = synthetic["truth_cases"]["finite_truth"]["summaries"]
    ids = list(finite)
    labels = [item.replace("uniform_", "").replace(
        "local_12x6_on_48x24", "local") for item in ids]
    x = np.arange(len(ids))
    orders = [finite[item]["modal_finite_order"] for item in ids]
    lengths = [finite[item]["modal_finite_interaction_length_m"] for item in ids]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
    axes[0].plot(x, orders, "o-", color="#2468A2")
    axes[0].axhline(protocol["finite_truth"]["order"], color="#B33A3A",
                    linestyle="--", label="truth")
    axes[0].set(xticks=x, xticklabels=labels, ylabel="Selected order",
                title="Order stability across resolutions")
    axes[0].legend(frameon=False)
    axes[1].plot(x, lengths, "s-", color="#2A8B57")
    axes[1].axhline(protocol["finite_truth"]["interaction_length_m"],
                    color="#B33A3A", linestyle="--", label="truth")
    axes[1].set(xticks=x, xticklabels=labels,
                ylabel="Interaction length (m)",
                title="Physical-length stability")
    axes[1].legend(frameon=False)
    for axis in axes:
        axis.grid(True, color="#DDDDDD", linewidth=0.7)
        axis.tick_params(axis="x", rotation=18)
    fig.savefig(OUT / "synthetic_parameter_grid_stability.png", dpi=190)
    plt.close(fig)

    families = ("integer", "global", "finite")
    width = 0.24
    fig, ax = plt.subplots(figsize=(8.8, 4.8), constrained_layout=True)
    for offset, family in enumerate(families):
        values = [finite[item]["median_holdout_rmse_by_family"][family]
                  for item in ids]
        ax.bar(x + (offset - 1) * width, values, width=width, label=family)
    ax.set(xticks=x, xticklabels=labels, ylabel="Normalized holdout RMSE",
           title="Unseen sensors and late-time prediction")
    ax.set_yscale("symlog", linthresh=1.0e-2)
    ax.tick_params(axis="x", rotation=18)
    ax.grid(True, axis="y", color="#DDDDDD", linewidth=0.7)
    ax.legend(frameon=False)
    fig.savefig(OUT / "synthetic_holdout_by_resolution.png", dpi=190)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.8, 4.5), constrained_layout=True)
    bx = np.arange(len(barnett["records"]))
    selected = [item["selected_order_by_training"]
                for item in barnett["records"]]
    ax.plot(bx, selected, "o-", color="#8D4E85")
    ax.set(xticks=bx, xticklabels=[
        f"{item['nx']}x{item['ny']}" for item in barnett["records"]],
        ylim=(1.1, 2.1), ylabel="Training-selected NF order",
        xlabel="Barnett grid", title="Barnett order selection is grid-unstable")
    ax.grid(True, color="#DDDDDD", linewidth=0.7)
    fig.savefig(OUT / "barnett_selected_order_by_grid.png", dpi=190)
    plt.close(fig)


def main():
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(PROTOCOL_FILE.read_text(encoding="utf-8"))
    synthetic, replicate_records = run_synthetic(protocol)
    gate_analysis = gate_synthetic(protocol, synthetic)
    barnett = barnett_existing_grid_audit()
    decision = {
        "synthetic_finite_horizon_grid_stability": (
            "PASS" if gate_analysis["all_synthetic_gates_pass"] else "FAIL"),
        "nf_hf_local_refinement": (
            "PASS" if gate_analysis["checks"]["local_accuracy_gate"]
            and gate_analysis["checks"]["local_dof_gate"] else "FAIL"),
        "barnett_field_confirmation": "FAIL",
        "overall": (
            "DIRECTIONAL_SYNTHETIC_SUPPORT_FIELD_NOT_CONFIRMED"
            if gate_analysis["all_synthetic_gates_pass"]
            else "DIRECTION_NOT_YET_STABLE_FIELD_NOT_CONFIRMED"),
    }
    results = {
        "status": "complete_spatial_scale_stability_validation",
        "protocol": protocol,
        "synthetic": synthetic,
        "synthetic_gate_analysis": gate_analysis,
        "barnett_existing_grid_evidence": barnett,
        "decision": decision,
        "evidence_boundaries": [
            "Parameter recovery uses synthetic pressure-pulse observations.",
            "Local refinement is a conservative linear NF/HF surrogate, not the full nonlinear four-continuum PDE.",
            "Barnett has no pressure-interference, tracer, or second-well observations; its spatial mechanism gate remains failed.",
            "The finite-horizon operator is coordinate-separable and inherits the project reflected-boundary convention."
        ],
        "provenance": {
            "created_local": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_seconds": float(time.perf_counter() - started),
            "python": platform.python_version(),
            "numpy": np.__version__, "scipy": scipy.__version__,
            "files_sha256": {path.name: sha256(path) for path in (
                SOLVER_FILE, MODEL_FILE, PROTOCOL_FILE, GRID_RESULT_FILE,
                Path(__file__).resolve())},
        },
    }
    (OUT / "spatial_scale_stability_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(OUT / "selection_replicates.csv", replicate_records)
    summary_rows = []
    for truth_id, truth_item in synthetic["truth_cases"].items():
        for resolution, summary in truth_item["summaries"].items():
            summary_rows.append({"truth": truth_id, "resolution": resolution,
                                 **summary["family_selection_rates"],
                                 "modal_finite_order": summary["modal_finite_order"],
                                 "modal_finite_length_m": summary[
                                     "modal_finite_interaction_length_m"],
                                 "finite_holdout_improvement_over_integer": summary[
                                     "finite_holdout_improvement_over_integer"],
                                 "finite_holdout_improvement_over_global": summary[
                                     "finite_holdout_improvement_over_global"]})
    write_csv(OUT / "resolution_summary.csv", summary_rows)
    make_plots(protocol, synthetic, gate_analysis, barnett)
    print(json.dumps(decision, ensure_ascii=False, indent=2), flush=True)
    print(f"Wrote results to {OUT}", flush=True)


SOLVER = _module_baseline
MULTISCALE = _module_spatial_multiscale_models


if __name__ == "__main__":
    from argparse import ArgumentParser
    ArgumentParser(description=__doc__).parse_args()
    main()
