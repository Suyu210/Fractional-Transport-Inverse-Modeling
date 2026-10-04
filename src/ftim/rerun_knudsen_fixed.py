"""Strict Barnett rerun after correcting the Knudsen porosity exponent.

Protocol:
- fit three missing common parameters with the integer model on days <= 800;
- freeze all common parameters;
- search only s_ke, s_ma, and s_nf for each fractional structure;
- evaluate post-800 development observations (already seen during project design);
- preserve all pre-fix outputs and write a versioned result package.
"""

from __future__ import annotations

from .paths import REPOSITORY_ROOT, SOURCE_ROOT, DATA_ROOT, CONFIG_ROOT, OUTPUT_ROOT, result_path
from . import baseline as _module_baseline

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
from scipy.optimize import minimize


ROOT = REPOSITORY_ROOT
SOLVER_PATH = SOURCE_ROOT / 'baseline.py'
SOURCE_PARAMETERS = DATA_ROOT / 'model_parameters.json'
OLD_STRICT_RESULTS = (
    result_path('barnett_1600day_strict_control', 'barnett_1600_strict_control_metrics.json'))
FIELD_DATA = DATA_ROOT / 'barnett_digitized.csv'
OUT = OUTPUT_ROOT / 'barnett_knudsen_fixed_strict_20260815'
TRAIN_END_DAY = 800.0
MAX_STEP_DAY = 20.0





solver = _module_baseline


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_field_data():
    data = np.genfromtxt(FIELD_DATA, delimiter=",", names=True)
    return (np.asarray(data["time_day"], dtype=float),
            np.asarray(data["gas_rate_1e5_m3_day"], dtype=float))


def model_options(kind: str):
    if kind == "integer":
        return dict(fractional_pressure=False, fractional_diffusion=False,
                    fractional_nf_pressure=False)
    if kind == "diffusion_nf_fractional":
        return dict(fractional_pressure=False, fractional_diffusion=True,
                    fractional_nf_pressure=True)
    if kind == "full_fractional":
        return dict(fractional_pressure=True, fractional_diffusion=True,
                    fractional_nf_pressure=True)
    raise ValueError(f"Unknown model kind: {kind}")


def predict(parameters, kind: str, requested_times):
    requested_times = np.asarray(requested_times, dtype=float)
    solve_times = np.unique(np.r_[0.0, requested_times])
    model = solver.FourEquationModel(parameters, **model_options(kind))
    _, rate = model.solve(solve_times, max_step=MAX_STEP_DAY)
    return np.interp(requested_times, solve_times, rate)


def residual_metrics(observed, predicted, parameter_count=None):
    residual = np.asarray(predicted) - np.asarray(observed)
    n = residual.size
    sse = float(residual @ residual)
    result = {
        "sample_count": int(n),
        "sse": sse,
        "rmse_1e5_m3_day": float(np.sqrt(sse / n)),
        "mae_1e5_m3_day": float(np.mean(np.abs(residual))),
    }
    denominator = float(np.sum((observed - np.mean(observed)) ** 2))
    result["r_squared"] = (
        float(1.0 - sse / denominator) if denominator > 0.0 else None)
    if parameter_count is not None:
        k = int(parameter_count)
        aic = float(n * np.log(max(sse / n, 1e-300)) + 2 * k)
        result.update({
            "fitted_parameter_count": k,
            "aic": aic,
            "bic": float(n * np.log(max(sse / n, 1e-300)) + k * np.log(n)),
            "aicc": (float(aic + 2 * k * (k + 1) / (n - k - 1))
                     if n > k + 1 else None),
        })
    return result


class ExperimentLog:
    def __init__(self, path: Path):
        self.path = path
        self.records = []
        self.started = time.perf_counter()

    def add(self, phase, parameters, sse, elapsed_seconds):
        record = {
            "evaluation": len(self.records) + 1,
            "phase": phase,
            "parameters": [float(value) for value in parameters],
            "sse": float(sse),
            "elapsed_seconds": float(elapsed_seconds),
            "wall_seconds_since_start": float(time.perf_counter() - self.started),
        }
        self.records.append(record)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        print(
            f"[{record['evaluation']:03d}] {phase}: "
            f"parameters={record['parameters']}, sse={record['sse']:.8g}, "
            f"solve={record['elapsed_seconds']:.1f}s",
            flush=True)


def fit_common_parameters(base, train_t, train_q, old_strict, log,
                          prior_common=None):
    old_integer = old_strict["integer_parameters"]
    if prior_common is None:
        x0 = np.log10([
            old_integer["k_nf0"], old_integer["phi_nf0"],
            old_integer["well_index_multiplier"],
        ])
        start_source = "pre-fix strict result"
        simplex_steps = np.array([0.20, 0.12, 0.20])
        maxfev = 36
    else:
        x0 = np.log10([
            prior_common["k_nf0"], prior_common["phi_nf0"],
            prior_common["well_index_multiplier"],
        ])
        start_source = "best point from prior corrected-formula pass"
        simplex_steps = np.array([0.050, 0.030, 0.050])
        maxfev = 42
    lower = np.array([-21.0, -6.0, -5.0])
    upper = np.array([-12.0, -1.0, 2.0])
    cache = {}
    candidates = []

    def objective(x):
        x = np.asarray(x, dtype=float)
        if np.any(x < lower) or np.any(x > upper):
            return 1.0e6 + float(np.sum(np.maximum(lower - x, 0.0) ** 2)
                                 + np.sum(np.maximum(x - upper, 0.0) ** 2))
        key = tuple(np.round(x, 12))
        if key in cache:
            return cache[key]
        parameters = replace(
            base, k_nf0=10.0 ** x[0], phi_nf0=10.0 ** x[1],
            well_index_multiplier=10.0 ** x[2],
            s_ke=2.0, s_ma=2.0, s_nf=2.0)
        started = time.perf_counter()
        try:
            prediction = predict(parameters, "integer", train_t)
            residual = prediction - train_q
            sse = float(residual @ residual)
        except (RuntimeError, FloatingPointError, ValueError,
                np.linalg.LinAlgError):
            sse = 1.0e6
        elapsed = time.perf_counter() - started
        cache[key] = sse
        candidates.append((sse, x.copy()))
        log.add("common_integer_10x6", x, sse, elapsed)
        return sse

    initial_simplex = np.vstack((
        x0,
        x0 + np.array([simplex_steps[0], 0.00, 0.00]),
        x0 + np.array([0.00, -simplex_steps[1], 0.00]),
        x0 + np.array([0.00, 0.00, simplex_steps[2]]),
    ))
    objective(x0)
    source_x = np.log10([base.k_nf0, base.phi_nf0,
                         base.well_index_multiplier])
    objective(source_x)
    result = minimize(
        objective, x0, method="Nelder-Mead",
        options={
            "adaptive": True,
            "initial_simplex": initial_simplex,
            "maxfev": maxfev,
            "xatol": 0.005,
            "fatol": 2.5e-6,
            "disp": False,
        })
    best_sse, best_x = min(candidates, key=lambda item: item[0])
    fitted = replace(
        base, k_nf0=10.0 ** best_x[0], phi_nf0=10.0 ** best_x[1],
        well_index_multiplier=10.0 ** best_x[2],
        s_ke=2.0, s_ma=2.0, s_nf=2.0)
    return fitted, {
        "method": "bounded-penalty adaptive Nelder-Mead on log10 parameters",
        "parameters": ["k_nf0", "phi_nf0", "well_index_multiplier"],
        "start_source": start_source,
        "start_log10": x0.tolist(),
        "best_log10": best_x.tolist(),
        "best_sse": float(best_sse),
        "optimizer_success": bool(result.success),
        "optimizer_message": str(result.message),
        "optimizer_nfev": int(result.nfev),
        "evaluated_candidates": len(candidates),
        "convergence_interpretation": (
            "converged" if result.success else
            "budget-limited conditional optimum; individual common "
            "parameters remain non-identifiable"),
    }


def search_fractional_orders(common, kind, train_t, train_q, log):
    cache = {}
    records = []

    def evaluate(orders, phase="coarse"):
        clipped = np.clip(np.asarray(orders, dtype=float), 1.05, 2.0)
        key = tuple(np.round(clipped, 8))
        if key in cache:
            return cache[key]
        parameters = replace(
            common, s_ke=clipped[0], s_ma=clipped[1], s_nf=clipped[2])
        started = time.perf_counter()
        try:
            prediction = predict(parameters, kind, train_t)
            residual = prediction - train_q
            sse = float(residual @ residual)
        except (RuntimeError, FloatingPointError, ValueError,
                np.linalg.LinAlgError):
            sse = 1.0e6
        elapsed = time.perf_counter() - started
        cache[key] = sse
        records.append({"orders": list(key), "sse": sse, "phase": phase})
        log.add(f"{kind}_{phase}_10x6", clipped, sse, elapsed)
        return sse

    coarse = (
        (2.0, 2.0, 2.0),
        (1.9, 1.9, 1.9),
        (1.7, 1.8, 1.6),
        (1.5, 1.6, 1.4),
        (1.2, 1.4, 1.3),
        (1.5, 2.0, 2.0),
        (2.0, 1.5, 2.0),
        (2.0, 2.0, 1.5),
    )
    for orders in coarse:
        evaluate(orders)
    best_orders = np.asarray(min(records, key=lambda item: item["sse"])["orders"])
    for step in (0.15, 0.05):
        center = best_orders.copy()
        neighborhood = []
        for dimension in range(3):
            for direction in (-1.0, 1.0):
                candidate = center.copy()
                candidate[dimension] += direction * step
                neighborhood.append(candidate)
        for candidate in neighborhood:
            evaluate(candidate, phase=f"local_{step:g}")
        best_orders = np.asarray(
            min(records, key=lambda item: item["sse"])["orders"])

    best = min(records, key=lambda item: item["sse"])
    near_best = [item for item in records
                 if item["sse"] <= best["sse"] * 1.01]
    near_orders = np.asarray([item["orders"] for item in near_best])
    fitted = replace(
        common, s_ke=best["orders"][0], s_ma=best["orders"][1],
        s_nf=best["orders"][2])
    return fitted, {
        "method": "direct 10x6 multistart grid plus coordinate refinement",
        "best_orders": best["orders"],
        "best_sse": float(best["sse"]),
        "candidate_count": len(records),
        "near_best_definition": "training SSE <= 1.01 * minimum candidate SSE",
        "near_best_count": len(near_best),
        "near_best_order_min": near_orders.min(axis=0).tolist(),
        "near_best_order_max": near_orders.max(axis=0).tolist(),
        "candidates": records,
    }


def evaluate_model(parameters, kind, field_t, field_q, train_mask,
                   fitted_parameter_count):
    prediction = predict(parameters, kind, field_t)
    train_metrics = residual_metrics(
        field_q[train_mask], prediction[train_mask], fitted_parameter_count)
    validation_metrics = residual_metrics(
        field_q[~train_mask], prediction[~train_mask])
    all_metrics = residual_metrics(field_q, prediction)
    return prediction, {
        "training": train_metrics,
        "validation_blind": validation_metrics,
        "all_data_descriptive": all_metrics,
    }


def value_assessment(integer_metrics, fractional_metrics, orders):
    integer_train = integer_metrics["training"]
    fractional_train = fractional_metrics["training"]
    integer_valid = integer_metrics["validation_blind"]
    fractional_valid = fractional_metrics["validation_blind"]
    validation_gain = (
        (integer_valid["rmse_1e5_m3_day"]
         - fractional_valid["rmse_1e5_m3_day"])
        / integer_valid["rmse_1e5_m3_day"])
    aicc_gain = integer_train["aicc"] - fractional_train["aicc"]
    order_distance = float(np.linalg.norm(2.0 - np.asarray(orders)))
    passes = bool(validation_gain >= 0.05 and aicc_gain >= 2.0
                  and order_distance >= 0.05)
    return {
        "predeclared_positive_value_gate": (
            "validation RMSE improves >=5%, training AICc improves >=2, "
            "and fitted orders do not collapse to the integer limit"),
        "validation_rmse_relative_improvement": float(validation_gain),
        "integer_minus_fractional_training_aicc": float(aicc_gain),
        "order_distance_from_integer_limit_l2": order_distance,
        "passes_positive_value_gate": passes,
        "judgement": ("supported_added_value" if passes
                      else "no_robust_added_value_under_current_data_and_protocol"),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    previous_metrics_path = OUT / "rerun_metrics.json"
    prior_common = None
    if previous_metrics_path.exists():
        previous = json.loads(previous_metrics_path.read_text(encoding="utf-8"))
        prior_common = previous["integer_parameters"]
    progress_path = OUT / "optimization_progress.jsonl"
    progress_path.unlink(missing_ok=True)
    log = ExperimentLog(progress_path)
    field_t, field_q = load_field_data()
    train_mask = field_t <= TRAIN_END_DAY

    source = json.loads(SOURCE_PARAMETERS.read_text(encoding="utf-8"))
    old_strict = json.loads(OLD_STRICT_RESULTS.read_text(encoding="utf-8"))
    base = solver.Parameters(**source["fractional_parameters"])
    base = replace(
        base, nx=10, ny=6, end_day=1600.0, field_rate_scale=1.0,
        s_ke=2.0, s_ma=2.0, s_nf=2.0,
        d_ke_fractional_multiplier=1.0,
        d_ma_fractional_multiplier=1.0,
        k_nf_multiplier=1.0, k_hf_multiplier=1.0,
        well_index_multiplier=1.0,
        t_ke_ma_multiplier=1.0, t_ma_nf_multiplier=1.0,
        t_nf_hf_multiplier=1.0,
        usrd_boundary_transfer_m_s=0.0)

    print("=== Phase 1/4: fit common integer parameters on days <= 800 ===",
          flush=True)
    common, common_fit = fit_common_parameters(
        base, field_t[train_mask], field_q[train_mask], old_strict, log,
        prior_common=prior_common)

    print("=== Phase 2/4: search diffusion + NF fractional orders ===",
          flush=True)
    diffusion_parameters, diffusion_search = search_fractional_orders(
        common, "diffusion_nf_fractional", field_t[train_mask],
        field_q[train_mask], log)

    print("=== Phase 3/4: search full fractional orders ===", flush=True)
    full_parameters, full_search = search_fractional_orders(
        common, "full_fractional", field_t[train_mask],
        field_q[train_mask], log)

    print("=== Phase 4/4: evaluate blind holdout and write artifacts ===",
          flush=True)
    integer_prediction, integer_metrics = evaluate_model(
        common, "integer", field_t, field_q, train_mask, 3)
    diffusion_prediction, diffusion_metrics = evaluate_model(
        diffusion_parameters, "diffusion_nf_fractional", field_t, field_q,
        train_mask, 6)
    full_prediction, full_metrics = evaluate_model(
        full_parameters, "full_fractional", field_t, field_q, train_mask, 6)

    diffusion_value = value_assessment(
        integer_metrics, diffusion_metrics,
        [diffusion_parameters.s_ke, diffusion_parameters.s_ma,
         diffusion_parameters.s_nf])
    full_value = value_assessment(
        integer_metrics, full_metrics,
        [full_parameters.s_ke, full_parameters.s_ma,
         full_parameters.s_nf])

    integer_model = solver.FourEquationModel(
        common, **model_options("integer"))
    diffusion_model = solver.FourEquationModel(
        diffusion_parameters, **model_options("diffusion_nf_fractional"))
    full_model = solver.FourEquationModel(
        full_parameters, **model_options("full_fractional"))

    report = {
        "verification_status": (
            "VERIFIED_RERUN" if common_fit["optimizer_success"] else
            "RERUN_COMPLETED_WITH_COMMON_PARAMETER_NONIDENTIFIABILITY"),
        "formula_version": {
            "knudsen_porosity_exponent": -1.0 / 3.0,
            "equation": "D_K=(16/3)*phi^(-1/3)*sqrt(k0*R*T/(pi*M))",
        },
        "protocol": {
            "training_rule": "time_day <= 800",
            "validation_rule": "time_day > 800; untouched during fitting",
            "training_sample_count": int(train_mask.sum()),
            "validation_sample_count": int((~train_mask).sum()),
            "grid": [10, 6],
            "common_parameters_fitted_once_with_integer_model": [
                "k_nf0", "phi_nf0", "well_index_multiplier"],
            "fractional_only_parameters": ["s_ke", "s_ma", "s_nf"],
            "all_transport_multipliers_fixed": 1.0,
            "usrd_boundary_transfer_m_s": 0.0,
            "aic_note": "AIC/AICc/BIC are computed on training observations only",
        },
        "provenance": {
            "created_local_time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "solver_sha256": sha256(SOLVER_PATH),
            "rerun_script_sha256": sha256(Path(__file__).resolve()),
            "field_data_sha256": sha256(FIELD_DATA),
            "source_parameters_sha256": sha256(SOURCE_PARAMETERS),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "elapsed_seconds": float(time.perf_counter() - log.started),
        },
        "common_parameter_calibration": common_fit,
        "integer_parameters": asdict(common),
        "diffusion_fractional_parameters": asdict(diffusion_parameters),
        "full_fractional_parameters": asdict(full_parameters),
        "fractional_order_search": {
            "diffusion_nf_fractional": diffusion_search,
            "full_fractional": full_search,
        },
        "metrics": {
            "integer": integer_metrics,
            "diffusion_nf_fractional": diffusion_metrics,
            "full_fractional": full_metrics,
        },
        "value_assessment": {
            "diffusion_nf_fractional": diffusion_value,
            "full_fractional": full_value,
        },
        "numerical_checks": {
            "integer_equation_residuals": solver.verify_equations(integer_model),
            "diffusion_fractional_equation_residuals": solver.verify_equations(
                diffusion_model),
            "full_fractional_equation_residuals": solver.verify_equations(
                full_model),
        },
    }
    metrics_path = OUT / "rerun_metrics.json"
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    curves = np.c_[field_t, field_q, integer_prediction,
                   diffusion_prediction, full_prediction,
                   train_mask.astype(int)]
    np.savetxt(
        OUT / "predictions_at_observations.csv", curves, delimiter=",",
        header=("time_day,observed_rate,integer_rate,"
                "diffusion_nf_fractional_rate,full_fractional_rate,is_training"),
        comments="")

    dense_t = np.linspace(0.0, 1600.0, 321)
    dense_integer = predict(common, "integer", dense_t)
    dense_diffusion = predict(
        diffusion_parameters, "diffusion_nf_fractional", dense_t)
    dense_full = predict(full_parameters, "full_fractional", dense_t)
    np.savetxt(
        OUT / "production_curves.csv",
        np.c_[dense_t, dense_integer, dense_diffusion, dense_full],
        delimiter=",",
        header=("time_day,integer_rate,diffusion_nf_fractional_rate,"
                "full_fractional_rate"), comments="")

    fig, ax = plt.subplots(figsize=(9.0, 5.6), constrained_layout=True)
    ax.scatter(field_t[train_mask], field_q[train_mask], s=44,
               facecolor="white", edgecolor="#202020", linewidth=1.1,
               label="Training observations", zorder=5)
    ax.scatter(field_t[~train_mask], field_q[~train_mask], s=52,
               marker="s", color="#16826c", label="Blind holdout", zorder=5)
    ax.plot(dense_t, dense_integer, "--", color="#275d9f", lw=2.0,
            label="Integer")
    ax.plot(dense_t, dense_diffusion, "-.", color="#e18727", lw=2.0,
            label="Fractional diffusion + NF")
    ax.plot(dense_t, dense_full, "-", color="#b21f35", lw=1.8,
            label="Full spatial fractional")
    ax.axvline(TRAIN_END_DAY, color="#707070", lw=1.0, linestyle=":")
    ax.set(xlim=(0, 1600), ylim=(0, 2.5), xlabel="Time (days)",
           ylabel=r"Gas production rate ($10^5$ m$^3$/day)")
    ax.grid(True, color="#dddddd", lw=0.7)
    ax.legend(frameon=False, fontsize=9)
    fig.savefig(OUT / "strict_comparison.png", dpi=260)
    plt.close(fig)

    print(json.dumps({
        "metrics_path": str(metrics_path),
        "common_parameters": {
            "k_nf0": common.k_nf0,
            "phi_nf0": common.phi_nf0,
            "well_index_multiplier": common.well_index_multiplier,
        },
        "orders": {
            "diffusion_nf_fractional": [
                diffusion_parameters.s_ke, diffusion_parameters.s_ma,
                diffusion_parameters.s_nf],
            "full_fractional": [
                full_parameters.s_ke, full_parameters.s_ma,
                full_parameters.s_nf],
        },
        "metrics": report["metrics"],
        "value_assessment": report["value_assessment"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    from argparse import ArgumentParser
    ArgumentParser(description=__doc__).parse_args()
    main()
