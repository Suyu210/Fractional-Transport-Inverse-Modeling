"""Mathematical and contract tests for spatial mechanism prototypes."""

from __future__ import annotations

from ftim.paths import REPOSITORY_ROOT, SOURCE_ROOT, DATA_ROOT, CONFIG_ROOT, ARCHIVE_ROOT
from historical_provenance import assert_historical_hashes

import importlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import sparse


ROOT = REPOSITORY_ROOT


def load(path, name):
    return importlib.import_module("ftim." + Path(path).stem)


SOLVER = load(SOURCE_ROOT / 'baseline.py', "multiscale_test_solver")
MODULE = load(SOURCE_ROOT / 'spatial_multiscale_models.py', "multiscale_test_module")


class FiniteHorizonRieszTests(unittest.TestCase):
    def test_unbounded_untempered_limit_is_exact(self):
        base = SOLVER.reflecting_riesz_matrix(12, 120.0, 1.5)
        actual = MODULE.truncated_tempered_riesz_matrix(
            base, 120.0, None, None)
        np.testing.assert_allclose(actual, base, rtol=0.0, atol=0.0)

    def test_truncated_tempered_matrix_is_symmetric_and_conservative(self):
        base = SOLVER.reflecting_riesz_matrix(16, 160.0, 1.4)
        actual = MODULE.truncated_tempered_riesz_matrix(
            base, 160.0, 45.0, 30.0)
        np.testing.assert_allclose(actual, actual.T, rtol=0.0, atol=1.0e-15)
        np.testing.assert_allclose(actual.sum(axis=1), 0.0,
                                   rtol=0.0, atol=1.0e-14)
        self.assertTrue(np.all(np.linalg.eigvalsh(actual) <= 1.0e-12))

    def test_tempering_reduces_far_interaction(self):
        base = SOLVER.reflecting_riesz_matrix(20, 200.0, 1.3)
        tempered = MODULE.truncated_tempered_riesz_matrix(
            base, 200.0, None, 25.0)
        self.assertLess(abs(tempered[0, -1]), abs(base[0, -1]))

    def test_constant_coefficient_flux_matches_modified_generator(self):
        parameters = SOLVER.Parameters(nx=6, ny=5, lx=60.0, ly=50.0)
        flux = MODULE.TruncatedTemperedRieszFlux(
            parameters, SOLVER, interaction_length_m=25.0,
            tempering_length_m=30.0)
        rng = np.random.default_rng(17)
        field = rng.normal(size=(parameters.nx, parameters.ny))
        actual = flux.divergence_of_fractional_gradient(
            field, np.ones_like(field), 1.5)
        matrix_x, matrix_y = flux.matrices(1.5)
        expected = matrix_x @ field + field @ matrix_y.T
        np.testing.assert_allclose(actual, expected, rtol=1.0e-12,
                                   atol=1.0e-12)


class MultiscaleGraphTests(unittest.TestCase):
    def test_graph_laplacian_is_symmetric_conservative_psd(self):
        permeability = MODULE.fracture_permeability(24, 8, 11)
        matrix = MODULE.graph_laplacian(permeability).toarray()
        np.testing.assert_allclose(matrix, matrix.T, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(matrix.sum(axis=1), 0.0,
                                   rtol=0.0, atol=1.0e-12)
        self.assertGreaterEqual(np.linalg.eigvalsh(matrix).min(), -1.0e-10)

    def test_galerkin_aggregation_preserves_constant_nullspace(self):
        permeability = MODULE.fracture_permeability(24, 8, 12)
        fine = MODULE.graph_laplacian(permeability)
        prolongation, _ = MODULE.block_aggregation(24, 8, 4, 4)
        coarse, mass = MODULE.galerkin_system(fine, prolongation)
        np.testing.assert_allclose(coarse @ np.ones(coarse.shape[0]), 0.0,
                                   rtol=0.0, atol=1.0e-11)
        self.assertEqual(int(mass.sum()), 24 * 8)

    def test_local_refinement_has_intermediate_dof_count(self):
        permeability = MODULE.fracture_permeability(48, 16, 13)
        coarse, _ = MODULE.block_aggregation(48, 16, 4, 4)
        mask = MODULE.local_refinement_mask(
            permeability, [(4, 8), (42, 8)], radius_cells=4)
        local, _ = MODULE.block_aggregation(48, 16, 4, 4, mask)
        self.assertLess(coarse.shape[1], local.shape[1])
        self.assertLess(local.shape[1], 48 * 16)

    def test_transient_keeps_nonnegative_states(self):
        permeability = np.ones((8, 4))
        laplacian = MODULE.graph_laplacian(permeability)
        identity = sparse.eye(32, format="csr")
        result = MODULE.simulate_linear_transient(
            laplacian, np.ones(32), identity,
            initial_fine=np.ones(32), well_fine_index=15,
            sensor_fine_indices=[1, 10, 20],
            times=np.array([0.0, 0.5, 1.0, 2.0]), dt=0.1,
            sink_strength=2.0, diffusion_scale=0.2)
        self.assertTrue(np.all(result.fine_states >= 0.0))
        self.assertTrue(np.all(result.well_rate >= 0.0))


class SpatialMechanismProtocolTests(unittest.TestCase):
    def test_protocol_has_positive_and_negative_spatial_truths(self):
        protocol = json.loads((
            CONFIG_ROOT / 'spatial_mechanism_direction_protocol.json'
        ).read_text(encoding="utf-8"))
        settings = protocol["synthetic_spatial_data"]
        candidate_ids = {item["id"] for item in settings["candidates"]}
        self.assertIn(settings["finite_truth_id"], candidate_ids)
        self.assertIn(settings["global_truth_id"], candidate_ids)
        self.assertNotEqual(settings["finite_truth_id"],
                            settings["global_truth_id"])

    def test_local_refinement_gates_require_accuracy_and_reduction(self):
        gates = json.loads((
            CONFIG_ROOT / 'spatial_mechanism_direction_protocol.json'
        ).read_text(encoding="utf-8"))["direction_gates"]
        self.assertLessEqual(
            gates["local_pressure_sensor_error_fraction_of_naive_max"], 0.25)
        self.assertLessEqual(
            gates["local_tracer_sensor_error_fraction_of_naive_max"], 0.25)
        self.assertLess(gates["local_dof_fraction_of_fine_max"], 1.0)


if __name__ == "__main__":
    unittest.main()
