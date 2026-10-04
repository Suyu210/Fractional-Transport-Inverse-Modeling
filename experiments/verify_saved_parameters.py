"""Recompute three strict-control forward predictions without recalibration.

The archived corrected strict result supplies the saved integer, diffusion/NF,
and full-spatial parameters. The public solver uses the original observation
times and BDF settings, then compares its predictions with the archived table.
"""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import platform
import time

import numpy as np
import scipy

from ftim import baseline
from ftim import rerun_knudsen_fixed as strict
from ftim.paths import ARCHIVE_ROOT, DATA_ROOT, OUTPUT_ROOT, SOURCE_ROOT


def fingerprint(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def run():
    started = time.perf_counter()
    archive = ARCHIVE_ROOT / "barnett_knudsen_fixed_strict_20260815"
    parameter_path = archive / "rerun_metrics.json"
    prediction_path = archive / "predictions_at_observations.csv"
    data_path = DATA_ROOT / "barnett_digitized.csv"
    saved = json.loads(parameter_path.read_text(encoding="utf-8"))
    reference = np.genfromtxt(prediction_path, delimiter=",", names=True)
    field = np.genfromtxt(data_path, delimiter=",", names=True)
    requested_times = field["time_day"]
    observed = field["gas_rate_1e5_m3_day"]
    np.testing.assert_array_equal(requested_times, reference["time_day"])
    np.testing.assert_array_equal(observed, reference["observed_rate"])
    train_mask = requested_times <= strict.TRAIN_END_DAY
    np.testing.assert_array_equal(train_mask.astype(int), reference["is_training"])
    solve_times = np.unique(np.r_[0.0, requested_times])
    absolute_tolerance = 1e-8
    relative_tolerance = 1e-7
    cases = (
        ("integer", "integer_parameters", "integer_rate", 3),
        ("diffusion_nf_fractional", "diffusion_fractional_parameters", "diffusion_nf_fractional_rate", 6),
        ("full_fractional", "full_fractional_parameters", "full_fractional_rate", 6),
    )
    records = {}
    columns = [requested_times, observed]
    for kind, parameter_key, column, parameter_count in cases:
        print(f"Solving saved-parameter forward model: {kind}", flush=True)
        model_started = time.perf_counter()
        parameter_values = saved[parameter_key]
        parameters = baseline.Parameters(**parameter_values)
        model = baseline.FourEquationModel(parameters, **strict.model_options(kind))
        states, rates = model.solve(solve_times, max_step=strict.MAX_STEP_DAY)
        predicted = np.interp(requested_times, solve_times, rates)
        archived = reference[column]
        differences = predicted - archived
        metrics = {
            "training": strict.residual_metrics(observed[train_mask], predicted[train_mask], parameter_count),
            "post_800_development": strict.residual_metrics(observed[~train_mask], predicted[~train_mask]),
            "all_data_descriptive": strict.residual_metrics(observed, predicted),
        }
        historical = saved["metrics"][kind]
        metrics_differences = {
            "training_rmse": metrics["training"]["rmse_1e5_m3_day"] - historical["training"]["rmse_1e5_m3_day"],
            "post_800_rmse": metrics["post_800_development"]["rmse_1e5_m3_day"] - historical["validation_blind"]["rmse_1e5_m3_day"],
            "all_data_rmse": metrics["all_data_descriptive"]["rmse_1e5_m3_day"] - historical["all_data_descriptive"]["rmse_1e5_m3_day"],
        }
        passed = bool(np.allclose(predicted, archived, atol=absolute_tolerance, rtol=relative_tolerance))
        records[kind] = {
            "passed_prediction_agreement": passed,
            "finite_states": bool(np.isfinite(states).all()),
            "nonnegative_rates": bool((rates >= 0.0).all()),
            "elapsed_seconds": time.perf_counter() - model_started,
            "prediction_max_absolute_error_1e5_m3_day": float(np.abs(differences).max()),
            "prediction_difference_rmse_1e5_m3_day": float(np.sqrt(np.mean(differences ** 2))),
            "metrics": metrics,
            "fresh_minus_archived_rmse_1e5_m3_day": metrics_differences,
            "parameter_set_sha256": sha256(json.dumps(parameter_values, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest(),
        }
        columns.append(predicted)
        print(f"{kind}: max absolute prediction difference {records[kind]['prediction_max_absolute_error_1e5_m3_day']:.3g}; elapsed {records[kind]['elapsed_seconds']:.2f}s", flush=True)

    destination = OUTPUT_ROOT / "saved_parameter_check"
    destination.mkdir(parents=True, exist_ok=True)
    columns.append(train_mask.astype(int))
    np.savetxt(destination / "predictions_at_observations.csv", np.column_stack(columns), delimiter=",",
               header="time_day,observed_rate,integer_rate,diffusion_nf_fractional_rate,full_fractional_rate,is_training", comments="")
    result = {
        "kind": "fresh_public_solver_saved_parameter_forward_check",
        "passed": all(r["passed_prediction_agreement"] and r["finite_states"] and r["nonnegative_rates"] for r in records.values()),
        "scope": "Three BDF forward solves using archived fitted parameters; no calibration or fractional-order search was repeated.",
        "evidence_boundary": "The 25 observations remain development data. Agreement verifies the code migration, not parameter identifiability or physical confirmation.",
        "solver_settings": {
            "method": "BDF", "rtol": 3e-5, "atol": 1e-7, "max_step_day": strict.MAX_STEP_DAY,
            "solve_times_day": solve_times.tolist(), "initialization": "Uniform m0 in all four continua, solved in log state",
            "agreement_absolute_tolerance": absolute_tolerance, "agreement_relative_tolerance": relative_tolerance,
        },
        "models": records,
        "provenance": {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": time.perf_counter() - started,
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "input_sha256": {"archived_rerun_metrics.json": fingerprint(parameter_path),
                             "archived_predictions_at_observations.csv": fingerprint(prediction_path),
                             "barnett_digitized.csv": fingerprint(data_path)},
            "source_sha256": {"baseline.py": fingerprint(SOURCE_ROOT / "baseline.py"),
                              "rerun_knudsen_fixed.py": fingerprint(SOURCE_ROOT / "rerun_knudsen_fixed.py"),
                              "verify_saved_parameters.py": fingerprint(__file__)},
        },
    }
    (destination / "verification_results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": result["passed"], "elapsed_seconds": result["provenance"]["elapsed_seconds"]}, indent=2))
    return result


if __name__ == "__main__":
    ArgumentParser(description=__doc__).parse_args()
    if not run()["passed"]:
        raise SystemExit(1)
