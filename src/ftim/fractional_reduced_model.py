"""Small-sample reduced models for testing fractional-memory value."""

from __future__ import annotations

from .paths import REPOSITORY_ROOT, SOURCE_ROOT, DATA_ROOT, CONFIG_ROOT, OUTPUT_ROOT, result_path

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit, gamma


MODEL_PARAMETER_COUNTS = {
    "single_integer": 2,
    "biexponential_integer": 4,
    "single_caputo": 3,
}


def caputo_relaxation_l1(alpha: float, tau_day: float, end_day: float,
                         dt_day: float = 1.0):
    """Solve C D_t^alpha y = -tau^(-alpha)y, y(0)=1 by the L1 scheme."""
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must satisfy 0 < alpha <= 1")
    if tau_day <= 0.0 or end_day < 0.0 or dt_day <= 0.0:
        raise ValueError("tau and dt must be positive and end_day non-negative")
    step_count = int(np.ceil(end_day / dt_day))
    values = np.empty(step_count + 1, dtype=float)
    values[0] = 1.0
    if step_count == 0:
        return values

    if abs(alpha - 1.0) < 1.0e-12:
        ratio = 1.0 / (1.0 + dt_day / tau_day)
        values[:] = ratio ** np.arange(step_count + 1)
        return values

    indices = np.arange(step_count + 1, dtype=float)
    weights = (indices[1:] ** (1.0 - alpha)
               - indices[:-1] ** (1.0 - alpha))
    scale = 1.0 / (gamma(2.0 - alpha) * dt_day ** alpha)
    relaxation = tau_day ** (-alpha)
    increments = np.empty(step_count, dtype=float)
    for step in range(1, step_count + 1):
        history = (np.dot(weights[1:step], increments[step - 2::-1])
                   if step > 1 else 0.0)
        values[step] = ((scale * values[step - 1] - scale * history)
                        / (scale + relaxation))
        increments[step - 1] = values[step] - values[step - 1]
    return values


def _time_grid(times, dt_day):
    end_day = max(float(np.max(times)), 0.0)
    count = int(np.ceil(end_day / dt_day))
    return np.arange(count + 1, dtype=float) * dt_day


def decode_parameters(model_name: str, raw_parameters,
                      fixed_alpha: float | None = None):
    raw = np.asarray(raw_parameters, dtype=float)
    if model_name == "single_integer":
        return {"amplitude": float(np.exp(raw[0])),
                "tau_day": float(np.exp(raw[1])), "alpha_ke": 1.0}
    if model_name == "single_caputo":
        alpha = float(fixed_alpha if fixed_alpha is not None else raw[2])
        return {"amplitude": float(np.exp(raw[0])),
                "tau_day": float(np.exp(raw[1])), "alpha_ke": alpha}
    if model_name == "biexponential_integer":
        tau_fast = float(np.exp(raw[2]))
        return {
            "amplitude": float(np.exp(raw[0])),
            "slow_fraction": float(expit(raw[1])),
            "tau_fast_day": tau_fast,
            "tau_slow_day": tau_fast + float(np.exp(raw[3])),
            "alpha_ke": 1.0,
        }
    raise ValueError(f"Unknown reduced model: {model_name}")


def predict_reduced(model_name: str, raw_parameters, times,
                    dt_day: float = 1.0, fixed_alpha: float | None = None):
    times = np.asarray(times, dtype=float)
    if np.any(times < 0.0):
        raise ValueError("times must be non-negative")
    physical = decode_parameters(model_name, raw_parameters, fixed_alpha)
    grid = _time_grid(times, dt_day)
    if model_name == "biexponential_integer":
        fast = np.exp(-times / physical["tau_fast_day"])
        slow = np.exp(-times / physical["tau_slow_day"])
        fraction = physical["slow_fraction"]
        return physical["amplitude"] * (
            (1.0 - fraction) * fast + fraction * slow)

    relaxation = caputo_relaxation_l1(
        physical["alpha_ke"], physical["tau_day"],
        float(grid[-1]), dt_day)
    return physical["amplitude"] * np.interp(times, grid, relaxation)


def _bounds(model_name: str, fixed_alpha: float | None):
    if model_name == "single_integer":
        return (np.array([np.log(0.2), np.log(0.1)]),
                np.array([np.log(20.0), np.log(10000.0)]))
    if model_name == "single_caputo":
        lower = [np.log(0.2), np.log(0.1)]
        upper = [np.log(20.0), np.log(10000.0)]
        if fixed_alpha is None:
            lower.append(0.2)
            upper.append(1.0)
        return np.asarray(lower), np.asarray(upper)
    if model_name == "biexponential_integer":
        return (np.array([np.log(0.2), -5.0, np.log(1.0), np.log(5.0)]),
                np.array([np.log(20.0), 5.0, np.log(1000.0),
                          np.log(10000.0)]))
    raise ValueError(f"Unknown reduced model: {model_name}")


def _starts(model_name: str, fixed_alpha: float | None):
    if model_name == "single_integer":
        return [np.array([np.log(a), np.log(tau)])
                for a, tau in ((2.0, 80.0), (3.0, 200.0),
                               (2.5, 500.0), (4.0, 1000.0))]
    if model_name == "single_caputo":
        base = [(2.5, 60.0), (3.0, 100.0), (2.0, 250.0),
                (4.0, 500.0)]
        if fixed_alpha is not None:
            return [np.array([np.log(a), np.log(tau)]) for a, tau in base]
        return [np.array([np.log(a), np.log(tau), alpha])
                for (a, tau), alpha in zip(
                    base + [(3.0, 100.0), (3.0, 300.0), (2.5, 800.0)],
                    (0.3, 0.5, 0.7, 0.9, 0.4, 0.8, 0.98))]
    if model_name == "biexponential_integer":
        return [
            np.array([np.log(2.5), logit_fraction, np.log(tau_fast),
                      np.log(tau_gap)])
            for logit_fraction, tau_fast, tau_gap in (
                (-1.5, 30.0, 300.0), (0.0, 80.0, 800.0),
                (1.5, 120.0, 2000.0), (-0.5, 200.0, 5000.0),
                (0.8, 20.0, 10000.0))
        ]
    raise ValueError(f"Unknown reduced model: {model_name}")


@dataclass
class ReducedFit:
    model_name: str
    raw_parameters: np.ndarray
    physical_parameters: dict
    log_sse: float
    success: bool
    nfev: int
    start_count: int
    all_runs: list
    fixed_alpha: float | None = None


def fit_reduced_model(model_name: str, times, observed,
                      dt_day: float = 1.0,
                      fixed_alpha: float | None = None,
                      custom_starts=None,
                      max_nfev: int = 500):
    times = np.asarray(times, dtype=float)
    observed = np.asarray(observed, dtype=float)
    if times.shape != observed.shape or np.any(observed <= 0.0):
        raise ValueError("times/observed must align and observed rates be positive")
    lower, upper = _bounds(model_name, fixed_alpha)
    starts = list(custom_starts) if custom_starts is not None else _starts(
        model_name, fixed_alpha)
    runs = []

    def residual(raw):
        prediction = predict_reduced(
            model_name, raw, times, dt_day, fixed_alpha)
        return np.log(np.maximum(prediction, 1.0e-12)) - np.log(observed)

    for start in starts:
        start = np.clip(np.asarray(start, dtype=float),
                        lower + 1.0e-10, upper - 1.0e-10)
        fit = least_squares(
            residual, start, bounds=(lower, upper), max_nfev=max_nfev,
            xtol=1.0e-10, ftol=1.0e-10, gtol=1.0e-10)
        log_sse = float(2.0 * fit.cost)
        runs.append({
            "raw_parameters": fit.x.tolist(),
            "physical_parameters": decode_parameters(
                model_name, fit.x, fixed_alpha),
            "log_sse": log_sse,
            "success": bool(fit.success),
            "nfev": int(fit.nfev),
            "optimality": float(fit.optimality),
        })
    best = min(runs, key=lambda item: item["log_sse"])
    return ReducedFit(
        model_name=model_name,
        raw_parameters=np.asarray(best["raw_parameters"]),
        physical_parameters=best["physical_parameters"],
        log_sse=float(best["log_sse"]),
        success=bool(best["success"]),
        nfev=int(best["nfev"]),
        start_count=len(starts),
        all_runs=runs,
        fixed_alpha=fixed_alpha,
    )


def evaluate_prediction(observed, predicted, fitted_parameter_count=None):
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    residual = predicted - observed
    log_residual = (np.log(np.maximum(predicted, 1.0e-12))
                    - np.log(observed))
    n = observed.size
    log_sse = float(log_residual @ log_residual)
    result = {
        "sample_count": int(n),
        "linear_sse": float(residual @ residual),
        "linear_rmse": float(np.sqrt(np.mean(residual ** 2))),
        "mae": float(np.mean(np.abs(residual))),
        "log_sse": log_sse,
        "log_rmse": float(np.sqrt(log_sse / n)),
    }
    if fitted_parameter_count is not None:
        k = int(fitted_parameter_count)
        aic = float(n * np.log(max(log_sse / n, 1.0e-300)) + 2 * k)
        result.update({
            "fitted_parameter_count": k,
            "aic": aic,
            "aicc": (float(aic + 2 * k * (k + 1) / (n - k - 1))
                     if n > k + 1 else None),
            "bic": float(n * np.log(max(log_sse / n, 1.0e-300))
                         + k * np.log(n)),
        })
    return result
