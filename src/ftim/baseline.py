"""Adapted four-continuum baseline supplied in the research materials.

The project correction changes the Knudsen porosity exponent to -1/3.
The legacy optimization entry is retained for traceability but is not invoked
by this module. See README.md for contribution and release boundaries.

Original description: standalone solver for the four user-specified Riesz shale-gas equations.

Modified version with improved optimization strategy:
- First calibrate the unreported NF parameters (k_nf0, phi_nf0, well_index_multiplier)
  using the integer model.
- Then perform sequential multistart history matching for fractional orders,
  starting from the improved integer solution.
- No hardcoded multiplier values from previous runs.
"""

from __future__ import annotations

from .paths import REPOSITORY_ROOT, SOURCE_ROOT, DATA_ROOT, CONFIG_ROOT, OUTPUT_ROOT, result_path

import csv
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

ROOT = REPOSITORY_ROOT
FIELD_FILE = DATA_ROOT / 'barnett_digitized.csv'
SOURCE_REPORT = DATA_ROOT / 'model_parameters.json'
OUT = OUTPUT_ROOT / "legacy_barnett_800day"
DAY = 86400.0


@dataclass
class Parameters:
    # Marcellus case, Chapter 4.
    lx: float = 609.6
    ly: float = 304.8
    thickness: float = 52.7
    pi: float = 34.5e6
    pwell: float = 2.4e6
    temperature: float = 353.0
    gas_constant: float = 8.314
    molar_mass: float = 0.016
    z_factor: float = 1.0
    viscosity: float = 1.1e-5
    rock_density: float = 2580.0
    kerogen_density: float = 1280.0
    standard_molar_volume: float = 0.022414
    langmuir_volume: float = 2.5e-3
    langmuir_pressure: float = 3.0e6

    eps_ke: float = 0.10
    eps_kesd: float = 0.10
    phi_ke0: float = 0.01
    phi_ma0: float = 0.03
    phi_nf0: float = 0.003
    phi_hf: float = 1.93e-5
    k_ke0: float = 5.0e-21
    k_ma0: float = 1.0e-19
    k_nf0: float = 5.0e-13
    k_hf0: float = 3.0e-14
    d_surface: float = 1.0e-8
    spacing_ke: float = 1.0e-4
    spacing_nf: float = 30.5
    stress_coefficient: float = 0.01  # MPa^-1
    pore_compressibility: float = 0.003  # MPa^-1
    well_radius: float = 0.10
    well_angle: float = 2.0 * np.pi

    s_ke: float = 1.70
    s_ma: float = 1.80
    s_nf: float = 1.60

    nx: int = 10
    ny: int = 6
    end_day: float = 300.0
    field_rate_scale: float = 4.0

    d_ke_fractional_multiplier: float = 1.0
    d_ma_fractional_multiplier: float = 1.0
    k_nf_multiplier: float = 1.0
    k_hf_multiplier: float = 1.0
    well_index_multiplier: float = 1.0
    t_ke_ma_multiplier: float = 1.0
    t_ma_nf_multiplier: float = 1.0
    t_nf_hf_multiplier: float = 1.0
    usrd_boundary_transfer_m_s: float = 0.0


def grunwald_weights(order: float, count: int):
    g = np.empty(count)
    g[0] = 1.0
    for k in range(1, count):
        g[k] = (1.0 - (order + 1.0) / k) * g[k - 1]
    return g


def reflecting_riesz_matrix(n: int, length: float, order: float):
    if not 1.0 < order <= 2.0:
        raise ValueError("The spatial Riesz order must satisfy 1 < s <= 2")
    h = length / n
    g = grunwald_weights(order, n + 1)
    left = np.zeros((n, n))
    for i in range(n):
        for k in range(i + 2):
            j = i - k + 1
            if 0 <= j < n:
                left[i, j] += g[k]
    matrix = -(left + left.T) / (2.0 * np.cos(np.pi * order / 2.0) * h ** order)
    np.fill_diagonal(matrix, 0.0)
    np.fill_diagonal(matrix, -matrix.sum(axis=1))
    return matrix


def divergence_matrix(n: int, length: float):
    h = length / n
    b = np.zeros((n, n - 1))
    for face in range(n - 1):
        b[face, face] += 1.0 / h
        b[face + 1, face] -= 1.0 / h
    return b


def fractional_gradient_factors(n: int, length: float, order: float):
    b = divergence_matrix(n, length)
    r_s = reflecting_riesz_matrix(n, length, order)
    g = np.linalg.pinv(b) @ r_s
    return b, g


class RieszFlux:
    def __init__(self, p: Parameters):
        self.p = p
        self.cache = {}

    def factors(self, order):
        if order not in self.cache:
            self.cache[order] = (
                *fractional_gradient_factors(self.p.nx, self.p.lx, order),
                *fractional_gradient_factors(self.p.ny, self.p.ly, order),
            )
        return self.cache[order]

    def divergence_of_fractional_gradient(self, m, coefficient, order):
        bx, gx, by, gy = self.factors(order)
        answer = np.zeros_like(m)
        for j in range(self.p.ny):
            coefficient_face = 0.5 * (coefficient[:-1, j] + coefficient[1:, j])
            riesz_gradient_face = gx @ m[:, j]
            answer[:, j] += bx @ (coefficient_face * riesz_gradient_face)
        for i in range(self.p.nx):
            coefficient_face = 0.5 * (coefficient[i, :-1] + coefficient[i, 1:])
            riesz_gradient_face = gy @ m[i, :]
            answer[i, :] += by @ (coefficient_face * riesz_gradient_face)
        return answer


def ordinary_divergence(m, coefficient, dx, dy):
    answer = np.zeros_like(m)
    coefficient_x = 0.5 * (coefficient[:-1] + coefficient[1:])
    flux_x = coefficient_x * (m[1:] - m[:-1]) / dx ** 2
    answer[:-1] += flux_x
    answer[1:] -= flux_x
    coefficient_y = 0.5 * (coefficient[:, :-1] + coefficient[:, 1:])
    flux_y = coefficient_y * (m[:, 1:] - m[:, :-1]) / dy ** 2
    answer[:, :-1] += flux_y
    answer[:, 1:] -= flux_y
    return answer


class FourEquationModel:
    def __init__(self, p: Parameters, *, fractional_pressure=True,
                 fractional_diffusion=True,
                 fractional_nf_pressure=False):
        self.p = p
        self.fractional_pressure = fractional_pressure
        self.fractional_diffusion = fractional_diffusion
        self.fractional_nf_pressure = fractional_nf_pressure
        self.shape = (p.nx, p.ny)
        self.ncell = p.nx * p.ny
        self.dx, self.dy = p.lx / p.nx, p.ly / p.ny
        self.m0 = p.pi / (p.z_factor * p.gas_constant * p.temperature)
        self.mwell = p.pwell / (p.z_factor * p.gas_constant * p.temperature)
        self.max_adsorbed = (
                p.langmuir_volume * p.kerogen_density / p.standard_molar_volume)
        self.riesz = RieszFlux(p)
        self.well_cell = (p.nx // 2, p.ny // 2)

    def unpack(self, flat):
        return flat.reshape(4, self.p.nx, self.p.ny)

    def pressure(self, m):
        p = self.p
        return p.z_factor * p.gas_constant * p.temperature * m

    def pressure_flow(self, pressure, mobility, order):
        if not self.fractional_pressure or abs(order - 2.0) < 1.0e-12:
            return ordinary_divergence(
                pressure, mobility, self.dx, self.dy)
        reference_length = np.sqrt(self.p.lx * self.p.ly)
        fractional_mobility = mobility * reference_length ** (order - 2.0)
        return self.riesz.divergence_of_fractional_gradient(
            pressure, fractional_mobility, order)

    def diffusion_flow(self, density, diffusivity, order):
        if not self.fractional_diffusion or abs(order - 2.0) < 1.0e-12:
            return ordinary_divergence(
                density, diffusivity, self.dx, self.dy)
        return self.riesz.divergence_of_fractional_gradient(
            density, diffusivity, order)

    def porosity_stress(self, pressure, phi0):
        depletion_mpa = (self.p.pi - pressure) / 1e6
        phi_exponent = -self.p.pore_compressibility * depletion_mpa
        stress_exponent = -self.p.stress_coefficient * depletion_mpa
        phi = phi0 * np.exp(np.clip(phi_exponent, -700.0, 700.0))
        stress = np.exp(np.clip(stress_exponent, -700.0, 700.0))
        return phi, stress

    def adsorbed_density(self, pressure):
        return self.max_adsorbed * pressure / (self.p.langmuir_pressure + pressure)

    def adsorbed_derivative(self, pressure):
        p = self.p
        return (self.max_adsorbed * p.langmuir_pressure
                / (p.langmuir_pressure + pressure) ** 2
                * p.z_factor * p.gas_constant * p.temperature)

    def knudsen(self, phi, permeability):
        """Tortuosity-corrected diffusivity from thesis Eqs. (4.10)/(4.20)."""
        p = self.p
        return (16.0 / 3.0 * np.power(phi, -1.0 / 3.0)
                * np.sqrt(permeability * p.gas_constant * p.temperature
                          / (np.pi * p.molar_mass)))

    def constitutive_state(self, m):
        p = self.p
        pressure = self.pressure(m)
        phi_ke, stress_ke = self.porosity_stress(pressure[0], p.phi_ke0)
        phi_ma, stress_ma = self.porosity_stress(pressure[1], p.phi_ma0)
        phi_nf, stress_nf = self.porosity_stress(pressure[2], p.phi_nf0)
        _, stress_hf = self.porosity_stress(pressure[3], p.phi_hf)
        d_ke = self.knudsen(phi_ke, p.k_ke0)
        d_ma = self.knudsen(phi_ma, p.k_ma0)
        zrt = p.z_factor * p.gas_constant * p.temperature

        k_ke_flow = p.k_ke0 * stress_ke
        k_ma_flow = p.k_ma0 * stress_ma
        k_ke_transfer = k_ke_flow * (
                1.0 + p.eps_ke * (phi_ke + phi_ma) * d_ke
                * p.viscosity / (m[0] * zrt * p.k_ke0))
        k_ma_transfer = k_ma_flow * (
                1.0 + phi_ma * d_ma
                * p.viscosity / (m[1] * zrt * p.k_ma0))

        def slip(k0, phi, pressure_i, multiplier):
            d_k = (4.0 * k0 / (2.8284 * np.sqrt(k0 / phi))
                   * np.sqrt(np.pi * p.gas_constant * p.temperature / (2.0 * p.molar_mass)))
            b = d_k * p.viscosity / k0
            return multiplier * k0 * (1.0 + b / pressure_i)

        k_nf = slip(p.k_nf0, phi_nf, pressure[2], p.k_nf_multiplier) * stress_nf
        k_hf = (slip(p.k_hf0, p.phi_hf, pressure[3],
                     p.k_hf_multiplier) * stress_hf)
        reference_length = np.sqrt(p.lx * p.ly)
        d_ke_s = p.d_ke_fractional_multiplier * d_ke * reference_length ** (p.s_ke - 2.0)
        d_ma_s = p.d_ma_fractional_multiplier * d_ma * reference_length ** (p.s_ma - 2.0)
        m_mu = self.adsorbed_density(pressure[0])
        return {"pressure": pressure, "phi_ke": phi_ke, "phi_ma": phi_ma,
                "phi_nf": phi_nf, "k_ke_flow": k_ke_flow,
                "k_ma_flow": k_ma_flow,
                "k_ke_transfer": k_ke_transfer,
                "k_ma_transfer": k_ma_transfer,
                "k_nf": k_nf, "k_hf": k_hf, "d_ke_s": d_ke_s,
                "d_ma_s": d_ma_s, "m_mu": m_mu}

    def transfer_terms(self, m, state):
        p = self.p
        zrt_mu = p.z_factor * p.gas_constant * p.temperature / p.viscosity
        sigma_ke_ma = 8.0 / p.spacing_ke ** 2
        t_ke_ma = (p.t_ke_ma_multiplier * zrt_mu * m[0]
                   * state["k_ke_transfer"]
                   * sigma_ke_ma * (m[0] - m[1]))
        sigma_base = 8.0 / p.spacing_nf ** 2

        def vermeulen_ratio(upstream, downstream):
            denominator = 2.0 * (self.m0 - upstream)
            numerator = 2.0 * self.m0 - upstream - downstream
            ratio = np.ones_like(upstream)
            tolerance = 1.0e-10 * self.m0
            np.divide(numerator, denominator, out=ratio,
                      where=np.abs(denominator) > tolerance)
            return np.maximum(ratio, 0.0)

        sigma_ma_nf = sigma_base * vermeulen_ratio(m[1], m[2])
        sigma_nf_hf = sigma_base * vermeulen_ratio(m[2], m[3])
        t_ma_nf = (p.t_ma_nf_multiplier * zrt_mu * m[1]
                   * state["k_ma_transfer"]
                   * sigma_ma_nf * (m[1] - m[2]))
        t_nf_hf = (p.t_nf_hf_multiplier * zrt_mu * m[2] * state["k_nf"]
                   * sigma_nf_hf * (m[2] - m[3]))
        return t_ke_ma, t_ma_nf, t_nf_hf

    def usrd_boundary_source(self, m_ma):
        h = self.p.usrd_boundary_transfer_m_s
        source = np.zeros(self.shape)
        if h == 0.0:
            return source
        source[0, :] += h * (self.m0 - m_ma[0, :]) / self.dx
        source[-1, :] += h * (self.m0 - m_ma[-1, :]) / self.dx
        source[:, 0] += h * (self.m0 - m_ma[:, 0]) / self.dy
        source[:, -1] += h * (self.m0 - m_ma[:, -1]) / self.dy
        return source

    def well_sink(self, m_hf, k_hf):
        p = self.p
        i, j = self.well_cell
        re = 0.14 * np.sqrt(self.dx ** 2 + self.dy ** 2)
        productivity = (p.well_index_multiplier * k_hf[i, j] * m_hf[i, j]
                        * p.z_factor * p.gas_constant * p.temperature / p.viscosity
                        * p.well_angle / np.log(re / p.well_radius))
        q = np.zeros(self.shape)
        q[i, j] = productivity * (m_hf[i, j] - self.mwell) / (self.dx * self.dy)
        return q

    def organic_equation_rhs(self, m, state, t_ke_ma):
        p = self.p
        fractional_coefficient = p.eps_ke * (state["phi_ma"] + state["phi_ke"]) * state["d_ke_s"]
        riesz_knudsen = self.diffusion_flow(
            m[0], fractional_coefficient, p.s_ke)
        darcy = self.pressure_flow(
            state["pressure"][0], m[0] * state["k_ke_flow"] / p.viscosity,
            p.s_ke)
        solid = 1.0 - state["phi_ma"] - state["phi_ke"] - state["phi_nf"]
        surface = ordinary_divergence(state["m_mu"], p.eps_kesd * solid * p.d_surface,
                                      self.dx, self.dy)
        return riesz_knudsen + darcy + surface - t_ke_ma

    def inorganic_equation_rhs(self, m, state, t_ke_ma, t_ma_nf):
        p = self.p
        coefficient = ((1.0 - p.eps_ke)
                       * (state["phi_ma"] + state["phi_ke"])
                       * state["d_ma_s"])
        riesz_knudsen = self.diffusion_flow(
            m[1], coefficient, p.s_ma)
        darcy = self.pressure_flow(
            state["pressure"][1], m[1] * state["k_ma_flow"] / p.viscosity,
            p.s_ma)
        return (riesz_knudsen + darcy + t_ke_ma - t_ma_nf
                + self.usrd_boundary_source(m[1]))

    def natural_fracture_equation_rhs(self, m, state, t_ma_nf, t_nf_hf):
        p = self.p
        mobility = m[2] * state["k_nf"] / p.viscosity
        if self.fractional_nf_pressure and abs(p.s_nf - 2.0) >= 1.0e-12:
            reference_length = np.sqrt(p.lx * p.ly)
            fractional_flow = self.riesz.divergence_of_fractional_gradient(
                state["pressure"][2],
                mobility * reference_length ** (p.s_nf - 2.0), p.s_nf)
        else:
            fractional_flow = ordinary_divergence(
                state["pressure"][2], mobility, self.dx, self.dy)
        return fractional_flow + t_ma_nf - t_nf_hf

    def hydraulic_fracture_equation_rhs(self, m, state, t_nf_hf, q_r):
        p = self.p
        coefficient = (m[3] * p.z_factor * p.gas_constant * p.temperature
                       * state["k_hf"] / p.viscosity)
        ordinary_flow = ordinary_divergence(m[3], coefficient, self.dx, self.dy)
        return ordinary_flow + t_nf_hf - q_r

    def four_rhs(self, m, disable_well=False):
        state = self.constitutive_state(m)
        t_ke_ma, t_ma_nf, t_nf_hf = self.transfer_terms(m, state)
        q_r = np.zeros(self.shape) if disable_well else self.well_sink(m[3], state["k_hf"])
        return np.stack((
            self.organic_equation_rhs(m, state, t_ke_ma),
            self.inorganic_equation_rhs(m, state, t_ke_ma, t_ma_nf),
            self.natural_fracture_equation_rhs(m, state, t_ma_nf, t_nf_hf),
            self.hydraulic_fracture_equation_rhs(m, state, t_nf_hf, q_r),
        )), q_r

    def storage_jacobian(self, m, state):
        p = self.p
        dp_dm = p.z_factor * p.gas_constant * p.temperature
        dphi_ke = state["phi_ke"] * p.pore_compressibility * dp_dm / 1e6
        dphi_ma = state["phi_ma"] * p.pore_compressibility * dp_dm / 1e6
        dphi_nf = state["phi_nf"] * p.pore_compressibility * dp_dm / 1e6
        dm_mu = self.adsorbed_derivative(state["pressure"][0])
        solid = 1.0 - state["phi_ma"] - state["phi_ke"] - state["phi_nf"]
        j00 = (p.eps_ke * (state["phi_ma"] + state["phi_ke"] + m[0] * dphi_ke)
               + p.eps_kesd * (solid * dm_mu - dphi_ke * state["m_mu"]))
        j01 = p.eps_ke * m[0] * dphi_ma - p.eps_kesd * dphi_ma * state["m_mu"]
        j02 = -p.eps_kesd * dphi_nf * state["m_mu"]
        j10 = (1.0 - p.eps_ke) * m[1] * dphi_ke
        j11 = ((1.0 - p.eps_ke)
               * (state["phi_ma"] + state["phi_ke"] + m[1] * dphi_ma))
        j22 = state["phi_nf"] + m[2] * dphi_nf
        j33 = np.full(self.shape, p.phi_hf)
        return j00, j01, j02, j10, j11, j22, j33

    def dm_dt_second(self, m, disable_well=False):
        rhs, _ = self.four_rhs(m, disable_well)
        state = self.constitutive_state(m)
        j00, j01, j02, j10, j11, j22, j33 = self.storage_jacobian(m, state)
        dm_nf = rhs[2] / j22
        dm_hf = rhs[3] / j33
        b0 = rhs[0] - j02 * dm_nf
        b1 = rhs[1]
        determinant = j00 * j11 - j01 * j10
        dm_ke = (b0 * j11 - j01 * b1) / determinant
        dm_ma = (j00 * b1 - j10 * b0) / determinant
        return np.stack((dm_ke, dm_ma, dm_nf, dm_hf))

    def log_rhs_day(self, _time, log_m_flat, disable_well=False):
        log_m = self.unpack(log_m_flat)
        log_min = np.log(max(self.mwell * 1.0e-6, np.finfo(float).tiny))
        log_max = np.log(self.m0 * 10.0)
        m = np.exp(np.clip(log_m, log_min, log_max))
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            result = DAY * self.dm_dt_second(m, disable_well) / m
        if not np.all(np.isfinite(result)):
            raise FloatingPointError("Non-finite time derivative")
        return result.ravel()

    def solve(self, times, *, max_step=2.0):
        times = np.unique(np.asarray(times, dtype=float))
        initial = np.full((4, self.p.nx, self.p.ny), self.m0)
        solution = solve_ivp(lambda t, y: self.log_rhs_day(t, y),
                             (float(times[0]), float(times[-1])), np.log(initial).ravel(),
                             method="BDF", t_eval=times, rtol=3e-5, atol=1e-7,
                             max_step=max_step)
        if not solution.success:
            raise RuntimeError(solution.message)
        states = np.exp(solution.y.T.reshape(-1, 4, self.p.nx, self.p.ny))
        rates = []
        for m in states:
            state = self.constitutive_state(m)
            q = self.well_sink(m[3], state["k_hf"])
            mol_s = q.sum() * self.dx * self.dy * self.p.thickness
            rates.append(mol_s * self.p.standard_molar_volume * DAY / 1e5
                         * self.p.field_rate_scale)
        return states, np.asarray(rates)


def load_field_data():
    with FIELD_FILE.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    time = np.array([float(r["time_day"]) for r in rows])
    rate = np.array([float(r["gas_rate_1e5_m3_day"]) for r in rows])
    within_800_days = time <= 800.0
    return time[within_800_days], rate[within_800_days]


def history_match(base, field_t, field_q, fit_fractional_orders=True,
                  max_nfev=120, verbose=1, *,
                  fractional_pressure=True,
                  fractional_diffusion=True,
                  fractional_nf_pressure=False):
    """Fit the model with optional fractional orders."""
    log_initial = np.log10([base.d_ke_fractional_multiplier, base.d_ma_fractional_multiplier,
                            base.k_nf_multiplier, base.k_hf_multiplier, base.well_index_multiplier,
                            base.t_ke_ma_multiplier, base.t_ma_nf_multiplier, base.t_nf_hf_multiplier])
    if fit_fractional_orders:
        x0 = np.r_[log_initial, base.s_ke, base.s_ma, base.s_nf]
        lower = np.array([-4.0, -4.0, -12.0, -6.0, -5.0, -6.0, -6.0, -6.0,
                          1.05, 1.05, 1.05])
        upper = np.array([3.0, 3.0, 1.0, 1.0, 2.0, 6.0, 6.0, 6.0,
                          2.00, 2.00, 2.00])
    else:
        x0 = log_initial
        lower = np.array([-4.0, -4.0, -12.0, -6.0, -5.0, -6.0, -6.0, -6.0])
        upper = np.array([3.0, 3.0, 1.0, 1.0, 2.0, 6.0, 6.0, 6.0])

    def make(x):
        v = 10.0 ** x[:8]
        orders = x[8:11] if fit_fractional_orders else np.array([2.0, 2.0, 2.0])
        # Use base.nx and base.ny as they are; do not override with fixed 4x3
        return replace(base, d_ke_fractional_multiplier=v[0],
                       d_ma_fractional_multiplier=v[1], k_nf_multiplier=v[2],
                       k_hf_multiplier=v[3], well_index_multiplier=v[4],
                       t_ke_ma_multiplier=v[5], t_ma_nf_multiplier=v[6],
                       t_nf_hf_multiplier=v[7], s_ke=orders[0], s_ma=orders[1], s_nf=orders[2])

    def residual(x):
        try:
            model = FourEquationModel(
                make(x), fractional_pressure=fractional_pressure,
                fractional_diffusion=fractional_diffusion,
                fractional_nf_pressure=fractional_nf_pressure)
            sample_t = np.unique(np.r_[0.0, field_t])
            _, rate = model.solve(sample_t, max_step=5.0)
            if not np.all(np.isfinite(rate)):
                raise FloatingPointError("Non-finite production rate")
            value = np.interp(field_t, sample_t, rate) - field_q
            if not np.all(np.isfinite(value)):
                raise FloatingPointError("Non-finite residual")
            return value
        except (RuntimeError, FloatingPointError, ValueError,
                np.linalg.LinAlgError):
            return np.full_like(field_q, 1.0e6, dtype=float)

    initial_residual = residual(x0)
    initial_cost = 0.5 * float(initial_residual @ initial_residual)
    fit = least_squares(residual, x0, bounds=(lower, upper),
                        max_nfev=max_nfev, x_scale=1.0, diff_step=3e-3,
                        xtol=1e-8, ftol=1e-8, gtol=1e-8, verbose=verbose)
    return make(fit.x), {
        "success": bool(fit.success), "nfev": int(fit.nfev),
        "status": int(fit.status), "message": str(fit.message),
        "initial_cost": initial_cost, "cost": float(fit.cost),
        "optimality": float(fit.optimality)}


def sequential_multistart_history_match(base, field_t, field_q,
                                        fractional_pressure=True,
                                        fractional_nf_pressure=False,
                                        integer_max_nfev=180,
                                        fractional_max_nfev=180,
                                        verbose=1):
    """Fit integer order first, then warm-start several fractional fits.

    No hardcoded multipliers are used; all parameters come from the passed 'base'.
    """
    # Integer stage: only reset orders to 2, keep all multipliers from base
    integer_base = replace(base, s_ke=2.0, s_ma=2.0, s_nf=2.0)
    integer_p, integer_info = history_match(
        integer_base, field_t, field_q, fit_fractional_orders=False,
        max_nfev=integer_max_nfev, verbose=verbose,
        fractional_pressure=False,  # enforce ordinary integer model
        fractional_diffusion=False,
        fractional_nf_pressure=False)

    order_starts = (
        (2.00, 2.00, 2.00),
        (1.90, 1.90, 1.90),
        (1.70, 1.85, 1.60),
        (1.50, 1.70, 1.40),
        (1.25, 1.50, 1.30),
    )
    runs = []
    for run_index, orders in enumerate(order_starts, start=1):
        print(f"Fractional multistart {run_index}/{len(order_starts)}: "
              f"orders={orders}")
        fractional_base = replace(
            integer_p, s_ke=orders[0], s_ma=orders[1], s_nf=orders[2])
        fitted_p, info = history_match(
            fractional_base, field_t, field_q, fit_fractional_orders=True,
            max_nfev=fractional_max_nfev, verbose=verbose,
            fractional_pressure=fractional_pressure,
            fractional_diffusion=True,
            fractional_nf_pressure=fractional_nf_pressure)
        info = dict(info)
        info["initial_orders"] = list(orders)
        info["fitted_orders"] = [fitted_p.s_ke, fitted_p.s_ma, fitted_p.s_nf]
        runs.append((fitted_p, info))

    finite_runs = [item for item in runs if np.isfinite(item[1]["cost"])]
    if not finite_runs:
        raise RuntimeError("Every fractional multistart optimization failed")
    fractional_p, best_info = min(finite_runs, key=lambda item: item[1]["cost"])
    fractional_info = {
        "strategy": "integer warm start followed by fractional multistart",
        "best_start_index": runs.index((fractional_p, best_info)) + 1,
        "best_cost": best_info["cost"],
        "best_optimality": best_info["optimality"],
        "runs": [info for _, info in runs],
    }
    return integer_p, integer_info, fractional_p, fractional_info


def verify_equations(model: FourEquationModel):
    rng = np.random.default_rng(628)
    m = model.m0 * (0.78 + 0.15 * rng.random((4, model.p.nx, model.p.ny)))
    rhs, _ = model.four_rhs(m, disable_well=True)
    dm = model.dm_dt_second(m, disable_well=True)
    state = model.constitutive_state(m)
    j00, j01, j02, j10, j11, j22, j33 = model.storage_jacobian(m, state)
    lhs = np.stack((j00 * dm[0] + j01 * dm[1] + j02 * dm[2],
                    j10 * dm[0] + j11 * dm[1],
                    j22 * dm[2], j33 * dm[3]))
    equation_residuals = [np.linalg.norm(lhs[i] - rhs[i]) / np.linalg.norm(rhs[i]) for i in range(4)]
    mass_residual = abs(lhs.sum()) / np.abs(lhs).sum()
    return {"organic_equation_residual": float(equation_residuals[0]),
            "inorganic_equation_residual": float(equation_residuals[1]),
            "natural_fracture_equation_residual": float(equation_residuals[2]),
            "hydraulic_fracture_equation_residual": float(equation_residuals[3]),
            "closed_system_mass_residual": float(mass_residual)}


def fit_common_unreported_nf_parameters(base, field_t, field_q,
                                        max_nfev=70):
    """Fit only quantities required by the equations but absent from Table 4.3.

    Table 4.3 reports NF permeability as dynamically calculated without giving
    the initial k_fin used by Eq. (4.29), and gives no NF porosity.  The third
    parameter is the finite-volume grid-to-well connection.  They are fitted
    once with the ordinary model and frozen for both model variants.
    """
    low = replace(base, s_ke=2.0, s_ma=2.0, s_nf=2.0)
    sample_t = np.unique(np.r_[0.0, field_t])

    def make(x):
        return replace(low, k_nf0=10.0 ** x[0], phi_nf0=10.0 ** x[1],
                       well_index_multiplier=10.0 ** x[2])

    def residual(x):
        try:
            model = FourEquationModel(make(x), fractional_pressure=False,
                                      fractional_diffusion=False)
            _, rate = model.solve(sample_t, max_step=12.0)
            value = np.interp(field_t, sample_t, rate) - field_q
            if not np.all(np.isfinite(value)):
                raise FloatingPointError("Non-finite residual")
            return value
        except (RuntimeError, FloatingPointError, ValueError,
                np.linalg.LinAlgError):
            return np.full_like(field_q, 1.0e6, dtype=float)

    original_start = tuple(np.log10(
        [base.k_nf0, base.phi_nf0, base.well_index_multiplier]))
    starts = (original_start,)
    runs = []
    fitted_parameters = []
    for index, start in enumerate(starts, start=1):
        print(f"Common missing-parameter multistart {index}/{len(starts)}")
        initial = residual(np.asarray(start))
        fit = least_squares(
            residual, np.asarray(start),
            bounds=([-21.0, -6.0, -4.0], [-12.0, -1.0, 2.0]),
            max_nfev=max_nfev, x_scale=1.0, diff_step=3e-3,
            xtol=1e-9, ftol=1e-9, gtol=1e-9, verbose=1)
        # Keep the start itself as a candidate.
        fit_cost = float(fit.cost)
        initial_cost = 0.5 * float(initial @ initial)
        use_initial = initial_cost <= fit_cost
        chosen_x = np.asarray(start) if use_initial else fit.x
        chosen_cost = min(initial_cost, fit_cost)
        info = {"success": bool(fit.success), "nfev": int(fit.nfev),
                "initial_log10": list(start), "fitted_log10": fit.x.tolist(),
                "initial_cost": initial_cost, "optimizer_cost": fit_cost,
                "used_initial_instead_of_optimizer": bool(use_initial),
                "chosen_log10": chosen_x.tolist(), "cost": chosen_cost,
                "optimality": float(fit.optimality)}
        runs.append(info)
        fitted_parameters.append(make(chosen_x))
    best_index = int(np.argmin([item["cost"] for item in runs]))
    best_low = fitted_parameters[best_index]
    fitted = replace(base, k_nf0=best_low.k_nf0,
                     phi_nf0=best_low.phi_nf0,
                     well_index_multiplier=best_low.well_index_multiplier,
                     s_ke=2.0, s_ma=2.0, s_nf=2.0)
    return fitted, {
        "fitted_common_parameters": ["k_nf0", "phi_nf0",
                                     "well_index_multiplier"],
        "reason": "required by equations but not numerically specified in Table 4.3",
        "best_start_index": best_index + 1,
        "best_cost": runs[best_index]["cost"], "runs": runs}


def legacy_main():
    OUT.mkdir(parents=True, exist_ok=True)
    field_t, field_q = load_field_data()
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    base_p = Parameters(**source["fractional_parameters"])
    base_p = replace(
        base_p, usrd_boundary_transfer_m_s=0.0,
        d_ke_fractional_multiplier=1.0,
        d_ma_fractional_multiplier=1.0,
        k_nf_multiplier=1.0, k_hf_multiplier=1.0,
        well_index_multiplier=1.0,
        t_ke_ma_multiplier=1.0, t_ma_nf_multiplier=1.0,
        t_nf_hf_multiplier=1.0,
        s_ke=2.0, s_ma=2.0, s_nf=2.0)

    # Screen field rate scale
    scale_screen = {}
    screen_t = np.unique(np.r_[0.0, field_t])
    for scale in (1.0, 4.0):
        candidate = replace(base_p, nx=4, ny=3, field_rate_scale=scale)
        model = FourEquationModel(candidate, fractional_pressure=False,
                                  fractional_diffusion=False)
        _, rate = model.solve(screen_t, max_step=12.0)
        residual = np.interp(field_t, screen_t, rate) - field_q
        scale_screen[str(scale)] = {
            "rmse_1e5_m3_day": float(np.sqrt(np.mean(residual ** 2)))}
    selected_scale = min(
        (1.0, 4.0), key=lambda value:
        scale_screen[str(value)]["rmse_1e5_m3_day"])
    base_p = replace(base_p, field_rate_scale=selected_scale)

    # ------------------------------------------------------------
    # NEW: First calibrate the unreported NF parameters (k_nf0, phi_nf0, well_index)
    # using the integer model. This gives a better starting point for the
    # fractional optimization.
    # ------------------------------------------------------------
    print("=== Calibrating basic NF parameters (integer model) ===")
    base_for_base = replace(base_p, s_ke=2.0, s_ma=2.0, s_nf=2.0)
    improved_base, base_calib = fit_common_unreported_nf_parameters(
        base_for_base, field_t, field_q, max_nfev=100)
    # Update base_p with the improved values
    base_p = improved_base

    # Now perform the sequential multistart for the fractional variants.
    # We will do two variants: diffusion+NF pressure fractional, and full pressure fractional.
    print("\n=== Fitting diffusion+NF fractional model ===")
    int_p_diff, int_info_diff, frac_p_diff, frac_info_diff = (
        sequential_multistart_history_match(
            base_p, field_t, field_q,
            fractional_pressure=False,
            fractional_nf_pressure=True,
            integer_max_nfev=150,  # increased from default
            fractional_max_nfev=200,
            verbose=1
        )
    )
    print("\n=== Fitting full pressure fractional model ===")
    int_p_full, int_info_full, frac_p_full, frac_info_full = (
        sequential_multistart_history_match(
            base_p, field_t, field_q,
            fractional_pressure=True,
            fractional_nf_pressure=False,  # irrelevant when fractional_pressure=True
            integer_max_nfev=150,
            fractional_max_nfev=200,
            verbose=1
        )
    )

    # Use the integer model from the diffusion+NF run as the common integer baseline
    integer_p = int_p_diff
    integer_calibration = int_info_diff
    fractional_p = frac_p_diff
    fractional_calibration = frac_info_diff
    full_fractional_p = frac_p_full
    full_fractional_calibration = frac_info_full

    # Print the best fractional orders found
    print("\n" + "=" * 60)
    print("BEST FRACTIONAL ORDERS FOUND:")
    print(f"Diffusion+NF pressure fractional: s_ke={fractional_p.s_ke:.4f}, "
          f"s_ma={fractional_p.s_ma:.4f}, s_nf={fractional_p.s_nf:.4f}")
    print(f"Full pressure fractional:          s_ke={full_fractional_p.s_ke:.4f}, "
          f"s_ma={full_fractional_p.s_ma:.4f}, s_nf={full_fractional_p.s_nf:.4f}")
    print("=" * 60)

    # Build models and solve
    integer_model = FourEquationModel(integer_p, fractional_pressure=False,
                                      fractional_diffusion=False)
    diffusion_fractional_model = FourEquationModel(
        fractional_p, fractional_pressure=False, fractional_diffusion=True,
        fractional_nf_pressure=True)
    full_fractional_model = FourEquationModel(
        full_fractional_p, fractional_pressure=True,
        fractional_diffusion=True, fractional_nf_pressure=True)
    times = np.linspace(0.0, 800.0, 401)

    _, integer_rate = integer_model.solve(times, max_step=5.0)
    _, diffusion_fractional_rate = diffusion_fractional_model.solve(
        times, max_step=5.0)
    _, full_fractional_rate = full_fractional_model.solve(
        times, max_step=5.0)

    # Nested checks
    nested_p = replace(integer_p, s_ke=2.0, s_ma=2.0, s_nf=2.0)
    nested_model = FourEquationModel(
        nested_p, fractional_pressure=False, fractional_diffusion=True,
        fractional_nf_pressure=True)
    _, nested_rate = nested_model.solve(times, max_step=5.0)
    nested_abs = float(np.max(np.abs(nested_rate - integer_rate)))
    nested_rel = nested_abs / max(float(np.max(np.abs(integer_rate))), 1e-300)
    full_nested_model = FourEquationModel(
        nested_p, fractional_pressure=True, fractional_diffusion=True,
        fractional_nf_pressure=True)
    _, full_nested_rate = full_nested_model.solve(times, max_step=5.0)
    full_nested_abs = float(np.max(np.abs(full_nested_rate - integer_rate)))
    full_nested_rel = full_nested_abs / max(
        float(np.max(np.abs(integer_rate))), 1e-300)

    def fit_metrics(rate, mask, extra_parameter_count):
        prediction = np.interp(field_t[mask], times, rate)
        observed = field_q[mask]
        residual = prediction - observed
        sse = float(residual @ residual)
        rmse = float(np.sqrt(np.mean(residual ** 2)))
        denominator = float(np.sum((observed - observed.mean()) ** 2))
        r2 = float(1.0 - sse / denominator) if denominator > 0.0 else np.nan
        n = observed.size
        aic = float(n * np.log(max(sse / n, 1e-300))
                    + 2 * extra_parameter_count)
        return {"sample_count": int(n), "sse": sse,
                "rmse_1e5_m3_day": rmse, "r_squared": r2, "aic": aic}

    train = np.ones(field_t.shape, dtype=bool)
    integer_metrics = {
        "0_to_800_days": fit_metrics(integer_rate, train, 3)}
    fractional_metrics = {
        "0_to_800_days": fit_metrics(diffusion_fractional_rate, train, 6)}
    full_fractional_metrics = {
        "0_to_800_days": fit_metrics(full_fractional_rate, train, 6)}

    cumulative_gas_m3 = {
        "integer": float(np.trapz(integer_rate, times) * 1.0e5),
        "diffusion_fractional": float(
            np.trapz(diffusion_fractional_rate, times) * 1.0e5),
        "full_fractional": float(
            np.trapz(full_fractional_rate, times) * 1.0e5)}
    checks = verify_equations(diffusion_fractional_model)
    full_checks = verify_equations(full_fractional_model)

    differing_parameters = [
        name for name in asdict(integer_p)
        if asdict(integer_p)[name] != asdict(fractional_p)[name]]
    full_differing_parameters = [
        name for name in asdict(integer_p)
        if asdict(integer_p)[name] != asdict(full_fractional_p)[name]]

    report = {"case": "Barnett shale, first 800 days of Fig. 4.9(b)",
              "field_data_note": "Only observations at or before day 800 are used",
              "standalone_solver": True,
              "parameter_source": str(SOURCE_REPORT),
              "original_equation_conventions": {
                  "outer_boundary": "no transport",
                  "inorganic_matrix_final_equation": "Eq. 4.25, phi_ma + phi_ke",
                  "knudsen_diffusion": (
                      "explicit tortuosity-corrected D_K with phi^(-1/3); "
                      "not duplicated in pressure flow"),
                  "ma_nf_and_nf_hf_transfer": "Vermeulen transient factors",
                  "hydraulic_fracture_stress_correction": True},
              "field_rate_scale_screen": scale_screen,
              "selected_field_rate_scale": selected_scale,
              "base_parameters_before_optimization": asdict(base_p),
              "fractional_parameters": asdict(fractional_p),
              "full_fractional_parameters": asdict(full_fractional_p),
              "integer_parameters": asdict(integer_p),
              "integer_calibration": integer_calibration,
              "fractional_order_calibration": fractional_calibration,
              "full_fractional_order_calibration": full_fractional_calibration,
              "strict_control": True,
              "common_parameter_source": (
                  "thesis Table 4.3 plus common calibration of Table 4.3 omissions"),
              "parameters_that_differ": differing_parameters,
              "full_fractional_parameters_that_differ": full_differing_parameters,
              "transport_structures": {
                  "integer": "ordinary pressure and ordinary diffusion",
                  "diffusion_fractional": (
                      "Riesz kerogen/IM diffusion and Riesz NF slip-pressure transport; other pressure terms ordinary"),
                  "full_fractional": (
                      "Riesz kerogen/IM diffusion plus Riesz kerogen/IM/NF pressure transport; HF ordinary")},
              "simulation_period_days": 800.0,
              "cumulative_gas_production_m3_at_day_800": cumulative_gas_m3,
              "s2_nested_check": {
                  "max_absolute_rate_difference": nested_abs,
                  "max_relative_rate_difference": nested_rel,
                  "passed_1e_minus_10": bool(nested_rel < 1.0e-10)},
              "full_s2_nested_check": {
                  "max_absolute_rate_difference": full_nested_abs,
                  "max_relative_rate_difference": full_nested_rel,
                  "passed_1e_minus_10": bool(full_nested_rel < 1.0e-10)},
              "validation": checks,
              "full_fractional_validation": full_checks,
              "integer_metrics": integer_metrics,
              "diffusion_fractional_metrics": fractional_metrics,
              "full_fractional_metrics": full_fractional_metrics}
    (OUT / "barnett_800_metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    np.savetxt(OUT / "diffusion_fractional_production_curve.csv",
               np.c_[times, diffusion_fractional_rate], delimiter=",",
               header="time_day,gas_rate_1e5_m3_day", comments="")
    np.savetxt(OUT / "integer_production_curve.csv",
               np.c_[times, integer_rate], delimiter=",",
               header="time_day,gas_rate_1e5_m3_day", comments="")
    np.savetxt(OUT / "full_fractional_production_curve.csv",
               np.c_[times, full_fractional_rate], delimiter=",",
               header="time_day,gas_rate_1e5_m3_day", comments="")

    fig, ax = plt.subplots(figsize=(8.4, 5.8), constrained_layout=True)
    ax.scatter(field_t, field_q, s=52, facecolor="white", edgecolor="#202020",
               linewidth=1.1, zorder=5, label="Field data")
    ax.plot(times, integer_rate, color="#275d9f", lw=2.0,
            linestyle="--", label="Integer: ordinary pressure + diffusion")
    ax.plot(times, diffusion_fractional_rate, color="#e18727", lw=2.1,
            linestyle="-.", label="Riesz diffusion + NF transport")
    ax.plot(times, full_fractional_rate, color="#b21f35", lw=2.0,
            label="Riesz diffusion + pressure")
    ax.set(xlim=(0, 800), ylim=(0, 4.0), xlabel="Time (days)",
           ylabel=r"Gas production rate ($10^5$ m$^3$/day)")
    ax.grid(True, color="#d9d9d9", lw=0.7)
    ax.legend(frameon=False, fontsize=9)
    fig.savefig(OUT / "barnett_800_comparison.png", dpi=260)
    plt.close(fig)

    print(json.dumps(checks, indent=2))
    print("Integer:", integer_metrics)
    print("Riesz diffusion + NF transport:", fractional_metrics)
    print("Riesz diffusion + pressure:", full_fractional_metrics)
    print("Cumulative gas at day 800 (m3):", cumulative_gas_m3)
    print("Different parameters:", differing_parameters)
    print("s=2 nested relative difference:", nested_rel)
    print("Full s=2 nested relative difference:", full_nested_rel)
    print(f"Saved: {OUT / 'barnett_800_comparison.png'}")


if __name__ == "__main__":
    raise SystemExit("Baseline is a library. Use python -m ftim.smoke or a documented experiment module.")
