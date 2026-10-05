"""Recompute the paper's three Figure 2 curves from rounded Table 2 values.

The default maximum BDF step is the paper's 2 days. Use --max-step 5 to replay
the archived figure-generation calculation. Both retain the paper's reported
Table 3 metrics separately from the metrics of these new forward solves.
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

from ftim.paper_model import load_paper_cases
from ftim.paths import ARCHIVE_ROOT, DATA_ROOT, OUTPUT_ROOT, SOURCE_ROOT


def fingerprint(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def run(max_step):
    started = time.perf_counter()
    config, models = load_paper_cases()
    archive = ARCHIVE_ROOT / "historical_figure2"
    curve_path = archive / "figure2_reproduced_curves.csv"
    reference = np.genfromtxt(curve_path, delimiter=",", names=True, encoding="utf-8-sig")
    field_path = DATA_ROOT / "barnett_digitized.csv"
    field = np.genfromtxt(field_path, delimiter=",", names=True, encoding="utf-8-sig")
    mask = field["time_day"] <= config["solver"]["end_day"]
    field_t, observed = field["time_day"][mask], field["gas_rate_1e5_m3_day"][mask]
    settings = config["solver"]
    times = np.linspace(0.0, settings["end_day"], settings["output_time_count"])
    np.testing.assert_array_equal(times, reference["time_day"])
    records, rates, predictions = {}, {}, {}
    for name, model in models.items():
        print(f"Solving paper model {name}; maximum BDF step {max_step:g} days", flush=True)
        model_started = time.perf_counter()
        states, rate = model.solve(times, max_step=max_step)
        prediction = np.interp(field_t, times, rate)
        residual = prediction - observed
        sse = float(residual @ residual)
        metrics = {"sample_count": int(observed.size), "sse": sse,
                   "rmse": float(np.sqrt(sse / observed.size)),
                   "r_squared": float(1.0 - sse / np.sum((observed - observed.mean()) ** 2)),
                   "aic": float(observed.size * np.log(sse / observed.size)
                                + 2 * config["models"][name]["parameter_count"])}
        reference_rate = reference[f"{name}_rate_1e5_m3_day"]
        difference = rate - reference_rate
        record = {"finite_states": bool(np.isfinite(states).all()),
                  "nonnegative_rates": bool((rate >= 0.0).all()),
                  "elapsed_seconds": time.perf_counter() - model_started,
                  "recomputed_metrics": metrics,
                  "paper_table3_metrics": config["paper_table3_metrics"][name],
                  "recomputed_minus_paper_rmse": metrics["rmse"] - config["paper_table3_metrics"][name]["rmse"],
                  "archived_curve_max_absolute_difference": float(np.abs(difference).max()),
                  "archived_curve_difference_rmse": float(np.sqrt(np.mean(difference ** 2))),
                  "matches_archived_curves_at_tolerance": bool(np.allclose(rate, reference_rate, rtol=1e-7, atol=1e-8)),
                  "recomputed_minus_archived_rmse": metrics["rmse"] - config["archived_rounded_parameter_metrics"][name]["rmse"]}
        records[name], rates[name], predictions[name] = record, rate, prediction
        print(f"{name}: RMSE={metrics['rmse']:.12g}; max archive curve difference={record['archived_curve_max_absolute_difference']:.3g}", flush=True)

    destination = OUTPUT_ROOT / "paper_reproduction" / f"max_step_{max_step:g}d"
    destination.mkdir(parents=True, exist_ok=True)
    names = list(models)
    np.savetxt(destination / "production_curves.csv", np.column_stack([times] + [rates[n] for n in names]),
               delimiter=",", header="time_day," + ",".join(f"{n}_rate_1e5_m3_day" for n in names), comments="")
    np.savetxt(destination / "predictions_at_observations.csv",
               np.column_stack([field_t, observed] + [predictions[n] for n in names]),
               delimiter=",", header="time_day,observed_rate," + ",".join(f"{n}_rate_1e5_m3_day" for n in names), comments="")
    completed = all(r["finite_states"] and r["nonnegative_rates"] for r in records.values())
    result = {"kind": "paper_rounded_parameter_forward_reproduction",
              "completed": completed,
              "scope": "Three forward solves; no parameter re-estimation. Paper Table 3 values are retained separately.",
              "settings": settings | {"run_max_step_day": max_step,
                                       "curve_agreement_absolute_tolerance": 1e-8,
                                       "curve_agreement_relative_tolerance": 1e-7,
                                       "curve_agreement_scope": "Replay agreement is expected only at the archived 5-day setting; a 2-day run measures a changed integration setting."},
              "models": records,
              "archive_replay_passed": (all(r["matches_archived_curves_at_tolerance"] for r in records.values())
                                         if max_step == settings["archived_figure_max_step_day"] else None),
              "provenance": {"created_utc": datetime.now(timezone.utc).isoformat(),
                             "elapsed_seconds": time.perf_counter() - started,
                             "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                             "input_sha256": {"paper_parameters.json": fingerprint(DATA_ROOT / "paper_parameters.json"),
                                              "barnett_digitized.csv": fingerprint(field_path),
                                              "archived_figure2_curves.csv": fingerprint(curve_path)},
                             "source_sha256": {"baseline.py": fingerprint(SOURCE_ROOT / "baseline.py"),
                                               "paper_model.py": fingerprint(SOURCE_ROOT / "paper_model.py"),
                                               "reproduce_paper.py": fingerprint(__file__)}}}
    (destination / "reproduction_results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"completed": completed, "archive_replay_passed": result["archive_replay_passed"],
                      "elapsed_seconds": result["provenance"]["elapsed_seconds"]}, indent=2))
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--max-step", type=float, choices=(2.0, 5.0), default=2.0,
                        help="Maximum BDF step in days: 2 is the paper setting; 5 replays the figure archive.")
    result = run(parser.parse_args().max_step)
    if not result["completed"] or result["archive_replay_passed"] is False:
        raise SystemExit(1)
