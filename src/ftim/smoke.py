"""Run a small mathematical and coupled-PDE check, without parameter fitting."""

from dataclasses import replace
from hashlib import sha256
import json
import platform
import time

import numpy as np
import scipy

from . import baseline
from .fractional_reduced_model import caputo_relaxation_l1
from .ke_time_memory_pde import KerogenMemoryPDE, SorptionPopulation
from .paths import OUTPUT_ROOT, SOURCE_ROOT, result_path


def run():
    started = time.perf_counter()
    generator = baseline.reflecting_riesz_matrix(8, 120.0, 1.5)
    row_sum = float(np.abs(generator.sum(axis=1)).max())
    symmetry = float(np.abs(generator - generator.T).max())
    relaxation = caputo_relaxation_l1(1.0, 20.0, 10.0, 1.0)
    integer_error = float(np.abs(relaxation - (1 / 1.05) ** np.arange(11)).max())

    parameter_file = result_path("barnett_knudsen_fixed_strict_20260815", "rerun_metrics.json")
    parameters = json.loads(parameter_file.read_text(encoding="utf-8"))["integer_parameters"]
    parameters = replace(baseline.Parameters(**parameters), nx=2, ny=2,
                         s_ke=2.0, s_ma=2.0, s_nf=2.0)
    flow = baseline.FourEquationModel(parameters, fractional_pressure=False,
                                      fractional_diffusion=False)
    model = KerogenMemoryPDE(flow, baseline, (SorptionPopulation(1.0, 0.65, 80.0),))
    solved = model.solve(end_day=5.0, dt_day=5.0, max_nfev=250,
                         residual_tolerance=1e-4)
    checks = {
        "closed_operator_row_sum": row_sum < 1e-12,
        "symmetric_operator": symmetry < 1e-12,
        "caputo_integer_limit": integer_error < 1e-12,
        "coupled_pde_residual": solved.max_scaled_residual <= 1e-4,
        "coupled_pde_mass_balance": solved.max_global_mass_balance_relative_residual <= 1e-5,
        "finite_states": bool(np.isfinite(solved.states).all()),
        "nonnegative_rates": bool((solved.rates >= 0).all()),
    }
    return {
        "kind": "fresh_public_package_smoke_check",
        "scope": "Operator invariants, integer time limit, and one 5-day PDE step; no refitting or physical confirmation.",
        "passed": all(checks.values()),
        "checks": checks,
        "measurements": {
            "operator_row_sum_absolute_max": row_sum,
            "operator_symmetry_absolute_max": symmetry,
            "integer_limit_absolute_max_error": integer_error,
            "pde_scaled_residual_max": float(solved.max_scaled_residual),
            "pde_mass_balance_relative_residual_max": float(solved.max_global_mass_balance_relative_residual),
        },
        "parameter_input_role": "Previously calibrated integer parameters; this check does not repeat calibration.",
        "parameter_input_sha256": sha256(parameter_file.read_bytes()).hexdigest(),
        "elapsed_seconds": time.perf_counter() - started,
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "source_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in
                          (SOURCE_ROOT / "baseline.py", SOURCE_ROOT / "fractional_reduced_model.py",
                           SOURCE_ROOT / "ke_time_memory_pde.py", SOURCE_ROOT / "smoke.py")},
    }


def main():
    result = run()
    destination = OUTPUT_ROOT / "smoke" / "smoke_results.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    from argparse import ArgumentParser
    ArgumentParser(description=__doc__).parse_args()
    main()
