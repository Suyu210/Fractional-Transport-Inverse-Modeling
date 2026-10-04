"""Implicit four-continuum PDE with Caputo kerogen sorption memory.

The flow, transfer, and well terms are inherited from the corrected project
solver.  Memory is introduced only in the adsorbed-gas inventory.  Free and
adsorbed kerogen gas remain in one ordinary total-mass balance, while each
sorption population follows a Caputo relaxation to the Langmuir equilibrium.
"""

from __future__ import annotations

from .paths import REPOSITORY_ROOT, SOURCE_ROOT, DATA_ROOT, CONFIG_ROOT, OUTPUT_ROOT, result_path

from dataclasses import dataclass
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares, root
from scipy.special import gamma


@dataclass(frozen=True)
class SorptionPopulation:
    weight: float
    alpha: float
    tau_day: float


@dataclass
class MemoryPDESolution:
    times_day: np.ndarray
    states: np.ndarray
    adsorbed_states: np.ndarray
    rates: np.ndarray
    pressure_observations_pa: np.ndarray
    solver_records: list
    elapsed_seconds: float
    max_scaled_residual: float
    max_global_mass_balance_relative_residual: float


def caputo_l1_weights(alpha: float, step_count: int):
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must satisfy 0 < alpha <= 1")
    if step_count < 1:
        raise ValueError("step_count must be positive")
    if abs(alpha - 1.0) < 1.0e-12:
        return np.r_[1.0, np.zeros(step_count - 1)]
    indices = np.arange(step_count + 1, dtype=float)
    return (indices[1:] ** (1.0 - alpha)
            - indices[:-1] ** (1.0 - alpha))


class KerogenMemoryPDE:
    """Fixed-step nonlinear L1 solver for the complete four-domain PDE."""

    def __init__(self, base_model, solver_module, populations=(), *,
                 sensor_cells=()):
        self.base = base_model
        self.solver = solver_module
        self.p = base_model.p
        self.shape = base_model.shape
        self.ncell = base_model.ncell
        self.populations = tuple(populations)
        self.sensor_cells = tuple(sensor_cells)
        if self.populations:
            weights = np.array([item.weight for item in self.populations])
            if np.any(weights <= 0.0) or not np.isclose(weights.sum(), 1.0):
                raise ValueError("positive sorption weights must sum to one")
            for item in self.populations:
                if not 0.0 < item.alpha <= 1.0 or item.tau_day <= 0.0:
                    raise ValueError("invalid sorption alpha or tau")

    @property
    def model_id(self):
        if not self.populations:
            return "instantaneous_equilibrium"
        if len(self.populations) == 1:
            item = self.populations[0]
            return ("single_integer_kinetic" if abs(item.alpha - 1.0) < 1e-12
                    else "single_caputo_kinetic")
        if all(abs(item.alpha - 1.0) < 1e-12
               for item in self.populations):
            return "multirate_integer_kinetic"
        return "multicomponent_fractional_kinetic"

    def _adsorbed_total(self, adsorbed):
        if not self.populations:
            raise ValueError("equilibrium model has no dynamic adsorbed state")
        weights = np.array([item.weight for item in self.populations])
        return np.tensordot(weights, adsorbed, axes=(0, 0))

    def storage(self, m, adsorbed=None):
        p = self.p
        state = self.base.constitutive_state(m)
        solid = 1.0 - state["phi_ma"] - state["phi_ke"] - state["phi_nf"]
        adsorbed_total = (state["m_mu"] if not self.populations
                          else self._adsorbed_total(adsorbed))
        organic = (p.eps_ke * (state["phi_ma"] + state["phi_ke"]) * m[0]
                   + p.eps_kesd * solid * adsorbed_total)
        inorganic = ((1.0 - p.eps_ke)
                     * (state["phi_ma"] + state["phi_ke"]) * m[1])
        natural_fracture = state["phi_nf"] * m[2]
        hydraulic_fracture = p.phi_hf * m[3]
        return np.stack((organic, inorganic, natural_fracture,
                         hydraulic_fracture))

    def rhs(self, m, adsorbed=None, *, disable_well=False):
        if not self.populations:
            return self.base.four_rhs(m, disable_well)
        p = self.p
        state = self.base.constitutive_state(m)
        t_ke_ma, t_ma_nf, t_nf_hf = self.base.transfer_terms(m, state)
        q_r = (np.zeros(self.shape) if disable_well
               else self.base.well_sink(m[3], state["k_hf"]))
        fractional_coefficient = (
            p.eps_ke * (state["phi_ma"] + state["phi_ke"])
            * state["d_ke_s"])
        knudsen = self.base.diffusion_flow(
            m[0], fractional_coefficient, p.s_ke)
        darcy = self.base.pressure_flow(
            state["pressure"][0],
            m[0] * state["k_ke_flow"] / p.viscosity, p.s_ke)
        solid = 1.0 - state["phi_ma"] - state["phi_ke"] - state["phi_nf"]
        surface = self.solver.ordinary_divergence(
            self._adsorbed_total(adsorbed), p.eps_kesd * solid * p.d_surface,
            self.base.dx, self.base.dy)
        organic = knudsen + darcy + surface - t_ke_ma
        return np.stack((
            organic,
            self.base.inorganic_equation_rhs(m, state, t_ke_ma, t_ma_nf),
            self.base.natural_fracture_equation_rhs(
                m, state, t_ma_nf, t_nf_hf),
            self.base.hydraulic_fracture_equation_rhs(m, state, t_nf_hf, q_r),
        )), q_r

    def _encode(self, m, adsorbed=None):
        return np.log(m).ravel()

    def _decode(self, encoded):
        m_size = 4 * self.ncell
        log_min = np.log(max(self.base.mwell * 1.0e-4,
                             np.finfo(float).tiny))
        log_max = np.log(self.base.m0 * 1.2)
        m = np.exp(np.clip(encoded[:m_size], log_min, log_max)).reshape(
            (4,) + self.shape)
        return m, None

    def _adsorbed_candidate(self, m, previous_adsorbed, increments, step,
                            dt_day, weights):
        if not self.populations:
            return None
        equilibrium = self.base.constitutive_state(m)["m_mu"]
        candidates = []
        for index, population in enumerate(self.populations):
            history = 0.0
            if step > 1:
                history_weights = weights[index][1:step]
                history_states = np.stack(increments[index][::-1], axis=0)
                history = np.tensordot(
                    history_weights, history_states, axes=(0, 0))
            coefficient = (population.tau_day ** population.alpha
                           / (gamma(2.0 - population.alpha)
                              * dt_day ** population.alpha))
            candidate = ((equilibrium
                          + coefficient * (previous_adsorbed[index] - history))
                         / (1.0 + coefficient))
            candidates.append(np.clip(
                candidate, 0.0, self.base.max_adsorbed))
        return np.asarray(candidates)

    def _rate(self, m):
        state = self.base.constitutive_state(m)
        q = self.base.well_sink(m[3], state["k_hf"])
        mol_s = (q.sum() * self.base.dx * self.base.dy
                 * self.p.thickness)
        return (mol_s * self.p.standard_molar_volume * self.solver.DAY / 1e5
                * self.p.field_rate_scale)

    def _sensor_pressures(self, m):
        if not self.sensor_cells:
            return np.empty(0, dtype=float)
        pressure = self.base.pressure(m)
        return np.array([pressure[domain, i, j]
                         for domain, i, j in self.sensor_cells], dtype=float)

    def solve(self, end_day: float, dt_day: float, *, disable_well=False,
              max_nfev=80, residual_tolerance=5.0e-4):
        if end_day <= 0.0 or dt_day <= 0.0:
            raise ValueError("end_day and dt_day must be positive")
        step_count = int(np.ceil(end_day / dt_day))
        times = np.arange(step_count + 1, dtype=float) * dt_day
        m = np.full((4,) + self.shape, self.base.m0, dtype=float)
        equilibrium = self.base.constitutive_state(m)["m_mu"]
        adsorbed = (None if not self.populations else np.repeat(
            equilibrium[None, :, :], len(self.populations), axis=0))
        encoded = self._encode(m, adsorbed)
        storage_previous = self.storage(m, adsorbed)
        storage_initial_total = float(storage_previous.sum())
        # Scale a one-step balance by the inventory change rate.  Using the
        # total simulation horizon here would make the same local solve pass
        # or fail solely because a later reporting end time was requested.
        storage_scale = np.maximum(
            np.abs(storage_previous) / dt_day, 1.0e-8)
        weights = [caputo_l1_weights(item.alpha, step_count)
                   for item in self.populations]
        increments = [[] for _ in self.populations]
        states = [m.copy()]
        adsorbed_states = ([] if adsorbed is None else [adsorbed.copy()])
        rates = [self._rate(m)]
        pressures = [self._sensor_pressures(m)]
        records = []
        cumulative_produced = 0.0
        mass_residuals = []
        started = time.perf_counter()

        lower_m = np.log(max(self.base.mwell * 1.0e-4,
                             np.finfo(float).tiny))
        upper_m = np.log(self.base.m0 * 1.2)
        lower = np.full(encoded.size, lower_m)
        upper = np.full(encoded.size, upper_m)

        for step in range(1, step_count + 1):
            previous_m = m.copy()
            previous_adsorbed = (None if adsorbed is None
                                  else adsorbed.copy())
            predictor = solve_ivp(
                lambda t, y: self.base.log_rhs_day(
                    t, y, disable_well=disable_well),
                (0.0, dt_day), np.log(previous_m).ravel(), method="BDF",
                t_eval=[dt_day], rtol=1.0e-4, atol=1.0e-7,
                max_step=max(min(dt_day, 2.0), 0.1))
            if predictor.success:
                predicted_m = np.exp(
                    predictor.y[:, -1].reshape((4,) + self.shape))
                encoded = self._encode(predicted_m, previous_adsorbed)

            def residual(trial_encoded):
                trial_m, _ = self._decode(trial_encoded)
                trial_adsorbed = self._adsorbed_candidate(
                    trial_m, previous_adsorbed, increments, step, dt_day,
                    weights)
                trial_storage = self.storage(trial_m, trial_adsorbed)
                trial_rhs, _ = self.rhs(
                    trial_m, trial_adsorbed, disable_well=disable_well)
                balance = ((trial_storage - storage_previous) / dt_day
                           - self.solver.DAY * trial_rhs)
                return (balance / storage_scale).ravel()

            try:
                nonlinear = root(
                    residual, encoded, method="hybr",
                    options={"xtol": 1.0e-10,
                             "maxfev": max_nfev})
                trial = nonlinear.x
                scaled_residual = residual(trial)
                nonlinear_nfev = int(nonlinear.nfev)
                nonlinear_message = str(nonlinear.message)
                nonlinear_success = bool(nonlinear.success)
            except (ValueError, FloatingPointError) as exc:
                trial = encoded
                scaled_residual = residual(trial)
                nonlinear_nfev = 0
                nonlinear_message = f"hybr exception: {exc}"
                nonlinear_success = False
            if np.max(np.abs(scaled_residual)) > residual_tolerance:
                bounded_start = np.clip(trial, lower + 1.0e-10,
                                        upper - 1.0e-10)
                fallback = least_squares(
                    residual, bounded_start, bounds=(lower, upper),
                    max_nfev=max_nfev, xtol=1.0e-12, ftol=1.0e-12,
                    gtol=1.0e-11, x_scale="jac")
                trial = fallback.x
                scaled_residual = residual(trial)
                success = fallback.success
                nfev = int(nonlinear_nfev + fallback.nfev)
                cost = float(fallback.cost)
                message = (f"hybr={nonlinear_message}; "
                           f"fallback={fallback.message}")
            else:
                success = nonlinear_success
                nfev = nonlinear_nfev
                cost = float(0.5 * scaled_residual @ scaled_residual)
                message = nonlinear_message
            max_residual = float(np.max(np.abs(scaled_residual)))
            if max_residual > residual_tolerance:
                raise RuntimeError(
                    f"memory PDE step {step} failed: success={success}, "
                    f"max_scaled_residual={max_residual:.3e}, "
                    f"message={message}")
            encoded = trial
            m, _ = self._decode(encoded)
            adsorbed = self._adsorbed_candidate(
                m, previous_adsorbed, increments, step, dt_day, weights)
            storage_current = self.storage(m, adsorbed)
            if self.populations:
                for index in range(len(self.populations)):
                    increments[index].append(
                        adsorbed[index] - previous_adsorbed[index])
            _, q_r = self.rhs(m, adsorbed, disable_well=disable_well)
            produced_density = float(
                q_r.sum() * self.base.dx * self.base.dy * self.p.thickness)
            cumulative_produced += (self.solver.DAY * dt_day
                                    * produced_density)
            current_total = float(storage_current.sum())
            domain_volume = self.base.dx * self.base.dy * self.p.thickness
            total_balance = ((current_total - storage_initial_total)
                             * domain_volume + cumulative_produced)
            denominator = max(abs(storage_initial_total * domain_volume), 1.0)
            mass_residuals.append(abs(total_balance) / denominator)
            records.append({
                "step": step, "time_day": float(times[step]),
                "nfev": nfev, "cost": cost,
                "optimizer_success": bool(success),
                "max_scaled_residual": max_residual,
                "global_mass_balance_relative_residual": mass_residuals[-1],
            })
            storage_previous = storage_current
            states.append(m.copy())
            if adsorbed is not None:
                adsorbed_states.append(adsorbed.copy())
            rates.append(self._rate(m))
            pressures.append(self._sensor_pressures(m))

        return MemoryPDESolution(
            times_day=times, states=np.asarray(states),
            adsorbed_states=(np.empty((times.size, 0) + self.shape)
                             if not self.populations
                             else np.asarray(adsorbed_states)),
            rates=np.asarray(rates),
            pressure_observations_pa=np.asarray(pressures),
            solver_records=records,
            elapsed_seconds=float(time.perf_counter() - started),
            max_scaled_residual=float(max(
                (item["max_scaled_residual"] for item in records), default=0.0)),
            max_global_mass_balance_relative_residual=float(
                max(mass_residuals, default=0.0)),
        )


def interpolate_solution(solution, times_day):
    times_day = np.asarray(times_day, dtype=float)
    rates = np.interp(times_day, solution.times_day, solution.rates)
    pressure = np.column_stack([
        np.interp(times_day, solution.times_day,
                  solution.pressure_observations_pa[:, column])
        for column in range(solution.pressure_observations_pa.shape[1])
    ]) if solution.pressure_observations_pa.shape[1] else np.empty(
        (times_day.size, 0))
    return rates, pressure
