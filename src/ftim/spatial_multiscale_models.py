"""Directional prototypes for finite-horizon NF transport and multiscale flow."""

from __future__ import annotations

from .paths import REPOSITORY_ROOT, SOURCE_ROOT, DATA_ROOT, CONFIG_ROOT, OUTPUT_ROOT, result_path

from dataclasses import dataclass
import time

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu


def truncated_tempered_riesz_matrix(
        base_matrix, length: float, interaction_length_m: float | None,
        tempering_length_m: float | None):
    """Truncate and/or exponentially temper a conservative Riesz matrix.

    The input matrix fixes the underlying reflected-boundary definition. Only
    off-diagonal interactions are modified; the diagonal is then rebuilt so
    constants remain in the null space.
    """
    matrix = np.asarray(base_matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("base_matrix must be square")
    if length <= 0.0:
        raise ValueError("length must be positive")
    if interaction_length_m is not None and interaction_length_m <= 0.0:
        raise ValueError("interaction length must be positive or None")
    if tempering_length_m is not None and tempering_length_m <= 0.0:
        raise ValueError("tempering length must be positive or None")

    count = matrix.shape[0]
    spacing = length / count
    output = matrix.copy()
    np.fill_diagonal(output, 0.0)
    for row in range(count):
        for column in range(count):
            if row == column:
                continue
            distance = abs(row - column) * spacing
            if (interaction_length_m is not None
                    and distance > interaction_length_m + 1.0e-12):
                output[row, column] = 0.0
            elif tempering_length_m is not None:
                output[row, column] *= np.exp(
                    -distance / tempering_length_m)
    np.fill_diagonal(output, -output.sum(axis=1))
    return output


class TruncatedTemperedRieszFlux:
    """Coordinate-separable finite-horizon extension of the project Riesz flux."""

    def __init__(self, parameters, solver_module, *, interaction_length_m=None,
                 tempering_length_m=None):
        self.p = parameters
        self.solver = solver_module
        self.interaction_length_m = interaction_length_m
        self.tempering_length_m = tempering_length_m
        self.cache = {}

    def _factors(self, count, length, order):
        key = (count, length, order, self.interaction_length_m,
               self.tempering_length_m)
        if key not in self.cache:
            base = self.solver.reflecting_riesz_matrix(count, length, order)
            modified = truncated_tempered_riesz_matrix(
                base, length, self.interaction_length_m,
                self.tempering_length_m)
            divergence = self.solver.divergence_matrix(count, length)
            gradient = np.linalg.pinv(divergence) @ modified
            self.cache[key] = divergence, gradient, modified
        return self.cache[key]

    def matrices(self, order):
        return (self._factors(self.p.nx, self.p.lx, order)[2],
                self._factors(self.p.ny, self.p.ly, order)[2])

    def divergence_of_fractional_gradient(self, field, coefficient, order):
        bx, gx, _ = self._factors(self.p.nx, self.p.lx, order)
        by, gy, _ = self._factors(self.p.ny, self.p.ly, order)
        answer = np.zeros_like(field)
        for column in range(self.p.ny):
            coefficient_face = 0.5 * (
                coefficient[:-1, column] + coefficient[1:, column])
            answer[:, column] += bx @ (
                coefficient_face * (gx @ field[:, column]))
        for row in range(self.p.nx):
            coefficient_face = 0.5 * (
                coefficient[row, :-1] + coefficient[row, 1:])
            answer[row, :] += by @ (
                coefficient_face * (gy @ field[row, :]))
        return answer


def make_truncated_four_equation_model(solver_module):
    """Create a FourEquationModel subclass with finite-horizon NF pressure flow."""

    class TruncatedFourEquationModel(solver_module.FourEquationModel):
        def __init__(self, parameters, *, interaction_length_m=None,
                     tempering_length_m=None):
            super().__init__(
                parameters, fractional_pressure=False,
                fractional_diffusion=False, fractional_nf_pressure=True)
            self.finite_horizon_flux = TruncatedTemperedRieszFlux(
                parameters, solver_module,
                interaction_length_m=interaction_length_m,
                tempering_length_m=tempering_length_m)

        def natural_fracture_equation_rhs(
                self, m, state, t_ma_nf, t_nf_hf):
            p = self.p
            mobility = m[2] * state["k_nf"] / p.viscosity
            if abs(p.s_nf - 2.0) < 1.0e-12:
                flow = solver_module.ordinary_divergence(
                    state["pressure"][2], mobility, self.dx, self.dy)
            else:
                reference_length = np.sqrt(p.lx * p.ly)
                flow = self.finite_horizon_flux.divergence_of_fractional_gradient(
                    state["pressure"][2],
                    mobility * reference_length ** (p.s_nf - 2.0), p.s_nf)
            return flow + t_ma_nf - t_nf_hf

    return TruncatedFourEquationModel


def graph_laplacian(permeability):
    """Conservative 2-D nearest-neighbor graph Laplacian with harmonic faces."""
    permeability = np.asarray(permeability, dtype=float)
    if permeability.ndim != 2 or np.any(permeability <= 0.0):
        raise ValueError("permeability must be a positive 2-D array")
    nx, ny = permeability.shape
    rows, columns, values = [], [], []
    diagonal = np.zeros(nx * ny, dtype=float)

    def index(i, j):
        return i * ny + j

    for i in range(nx):
        for j in range(ny):
            current = index(i, j)
            for ni, nj in ((i + 1, j), (i, j + 1)):
                if ni >= nx or nj >= ny:
                    continue
                neighbor = index(ni, nj)
                left = permeability[i, j]
                right = permeability[ni, nj]
                conductance = 2.0 * left * right / (left + right)
                rows.extend((current, neighbor))
                columns.extend((neighbor, current))
                values.extend((-conductance, -conductance))
                diagonal[current] += conductance
                diagonal[neighbor] += conductance
    rows.extend(range(nx * ny))
    columns.extend(range(nx * ny))
    values.extend(diagonal.tolist())
    return sparse.csr_matrix((values, (rows, columns)),
                             shape=(nx * ny, nx * ny))


def weighted_finite_horizon_laplacian(
        permeability, lx: float, ly: float, order: float, solver_module, *,
        interaction_length_m=None, tempering_length_m=None):
    """Build a conservative heterogeneous 2-D finite-horizon Riesz Laplacian.

    Positive off-diagonal weights from the project's reflected Riesz generator
    are multiplied by harmonic permeability. The returned matrix follows the
    positive-semidefinite graph-Laplacian convention used by the transient
    multiscale solver.
    """
    permeability = np.asarray(permeability, dtype=float)
    if permeability.ndim != 2 or np.any(permeability <= 0.0):
        raise ValueError("permeability must be a positive 2-D array")
    if lx <= 0.0 or ly <= 0.0:
        raise ValueError("domain lengths must be positive")
    if not 1.0 < order <= 2.0:
        raise ValueError("order must satisfy 1 < order <= 2")

    nx, ny = permeability.shape
    matrix_x = truncated_tempered_riesz_matrix(
        solver_module.reflecting_riesz_matrix(nx, lx, order), lx,
        interaction_length_m, tempering_length_m)
    matrix_y = truncated_tempered_riesz_matrix(
        solver_module.reflecting_riesz_matrix(ny, ly, order), ly,
        interaction_length_m, tempering_length_m)
    reference_length = np.sqrt(lx * ly)
    dimensional_scale = reference_length ** (order - 2.0)
    rows, columns, values = [], [], []
    diagonal = np.zeros(nx * ny, dtype=float)

    def index(i, j):
        return i * ny + j

    def add_pair(left_index, right_index, base_weight, left_k, right_k):
        if base_weight <= 0.0:
            return
        harmonic_k = 2.0 * left_k * right_k / (left_k + right_k)
        conductance = dimensional_scale * base_weight * harmonic_k
        rows.extend((left_index, right_index))
        columns.extend((right_index, left_index))
        values.extend((-conductance, -conductance))
        diagonal[left_index] += conductance
        diagonal[right_index] += conductance

    for j in range(ny):
        for left in range(nx):
            for right in range(left + 1, nx):
                add_pair(index(left, j), index(right, j),
                         matrix_x[left, right], permeability[left, j],
                         permeability[right, j])
    for i in range(nx):
        for lower in range(ny):
            for upper in range(lower + 1, ny):
                add_pair(index(i, lower), index(i, upper),
                         matrix_y[lower, upper], permeability[i, lower],
                         permeability[i, upper])
    rows.extend(range(nx * ny))
    columns.extend(range(nx * ny))
    values.extend(diagonal.tolist())
    return sparse.csr_matrix((values, (rows, columns)),
                             shape=(nx * ny, nx * ny))


def fracture_permeability(nx: int, ny: int, seed: int):
    """Generate a deterministic fine-scale NF/HF connectivity field."""
    if nx < 12 or ny < 8:
        raise ValueError("fine fracture field needs at least 12x8 cells")
    rng = np.random.default_rng(seed)
    field = np.ones((nx, ny), dtype=float)
    center = ny // 2
    # Hydraulic-fracture backbone through the producer side.
    field[nx // 2:, center] = 180.0
    if center + 1 < ny:
        field[nx // 2:, center + 1] = 90.0
    # Natural-fracture random walks connect the injector side to the backbone.
    for start in (max(1, center - 4), center, min(ny - 2, center + 4)):
        y = start
        for x in range(nx // 2 + 1):
            field[x, y] = max(field[x, y], 25.0)
            if rng.random() < 0.42:
                y = int(np.clip(y + rng.choice((-1, 1)), 1, ny - 2))
                field[x, y] = max(field[x, y], 25.0)
    # A few disconnected natural-fracture segments are negative controls.
    for _ in range(3):
        x0 = int(rng.integers(2, nx - 8))
        y0 = int(rng.integers(1, ny - 1))
        field[x0:x0 + int(rng.integers(3, 8)), y0] = 12.0
    return field


def block_aggregation(nx: int, ny: int, block_x: int, block_y: int,
                      refine_mask=None):
    """Piecewise-constant prolongation with optional fine DOFs in a local patch."""
    if nx % block_x or ny % block_y:
        raise ValueError("block sizes must divide the fine grid")
    refine = (np.zeros((nx, ny), dtype=bool) if refine_mask is None
              else np.asarray(refine_mask, dtype=bool))
    if refine.shape != (nx, ny):
        raise ValueError("refine_mask shape does not match grid")
    labels = np.full((nx, ny), -1, dtype=int)
    next_label = 0
    for coarse_i in range(nx // block_x):
        for coarse_j in range(ny // block_y):
            cells = [(i, j)
                     for i in range(coarse_i * block_x,
                                    (coarse_i + 1) * block_x)
                     for j in range(coarse_j * block_y,
                                    (coarse_j + 1) * block_y)
                     if not refine[i, j]]
            if cells:
                for i, j in cells:
                    labels[i, j] = next_label
                next_label += 1
    for i, j in zip(*np.nonzero(refine)):
        labels[i, j] = next_label
        next_label += 1
    rows = np.arange(nx * ny, dtype=int)
    columns = labels.ravel()
    values = np.ones(nx * ny, dtype=float)
    prolongation = sparse.csr_matrix(
        (values, (rows, columns)), shape=(nx * ny, next_label))
    return prolongation, labels


def local_refinement_mask(permeability, points, radius_cells=4):
    permeability = np.asarray(permeability)
    nx, ny = permeability.shape
    mask = permeability >= 80.0
    ii, jj = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    for point in points:
        mask |= ((ii - point[0]) ** 2 + (jj - point[1]) ** 2
                 <= radius_cells ** 2)
    return mask


def galerkin_system(fine_laplacian, prolongation):
    fine_laplacian = sparse.csr_matrix(fine_laplacian)
    prolongation = sparse.csr_matrix(prolongation)
    coarse_laplacian = (prolongation.T @ fine_laplacian
                        @ prolongation).tocsr()
    mass = np.asarray(prolongation.sum(axis=0)).ravel()
    return coarse_laplacian, mass


def block_average_field(field, block_x, block_y):
    field = np.asarray(field, dtype=float)
    nx, ny = field.shape
    return field.reshape(nx // block_x, block_x,
                         ny // block_y, block_y).mean(axis=(1, 3))


@dataclass
class TransientResult:
    times: np.ndarray
    well_rate: np.ndarray
    sensor_values: np.ndarray
    fine_states: np.ndarray
    elapsed_seconds: float


def simulate_linear_transient(laplacian, mass, prolongation, *,
                              initial_fine, well_fine_index, sensor_fine_indices,
                              times, dt, sink_strength, diffusion_scale=1.0):
    """Implicit-Euler pressure/tracer transient on a reduced graph system."""
    laplacian = sparse.csr_matrix(laplacian)
    prolongation = sparse.csr_matrix(prolongation)
    mass = np.asarray(mass, dtype=float)
    times = np.asarray(times, dtype=float)
    initial_fine = np.asarray(initial_fine, dtype=float)
    if times[0] != 0.0 or np.any(np.diff(times) <= 0.0):
        raise ValueError("times must begin at zero and increase")
    fine_mass_projection = np.asarray(prolongation.T @ initial_fine).ravel()
    reduced = fine_mass_projection / mass
    well_row = prolongation.getrow(int(well_fine_index)).toarray().ravel()
    sink = sink_strength * sparse.csr_matrix(np.outer(well_row, well_row))
    started = time.perf_counter()
    system = (sparse.diags(mass / dt)
              + diffusion_scale * laplacian + sink).tocsc()
    factor = splu(system)
    output_states = []
    output_rates = []
    output_sensors = []
    next_output = 0
    step_count = int(np.ceil(times[-1] / dt))
    for step in range(step_count + 1):
        current_time = step * dt
        while (next_output < times.size
               and current_time + 1.0e-12 >= times[next_output]):
            fine = np.asarray(prolongation @ reduced).ravel()
            output_states.append(fine)
            output_rates.append(float(sink_strength * (well_row @ reduced)))
            output_sensors.append(fine[np.asarray(sensor_fine_indices, dtype=int)])
            next_output += 1
        if step == step_count:
            break
        reduced = factor.solve(mass / dt * reduced)
    elapsed = time.perf_counter() - started
    return TransientResult(
        times=times.copy(), well_rate=np.asarray(output_rates),
        sensor_values=np.asarray(output_sensors),
        fine_states=np.asarray(output_states), elapsed_seconds=float(elapsed))


def relative_rmse(reference, prediction):
    reference = np.asarray(reference, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    return float(np.sqrt(np.mean((prediction - reference) ** 2))
                 / max(np.sqrt(np.mean(reference ** 2)), 1.0e-300))


def first_arrival_time(times, values, fraction=0.05):
    values = np.asarray(values, dtype=float)
    threshold = fraction * float(np.max(values))
    indices = np.flatnonzero(values >= threshold)
    return float(times[indices[0]]) if indices.size else None
