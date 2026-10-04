"""Tests for the unified physical-scale and grid-stability validation."""

from __future__ import annotations

from ftim.paths import REPOSITORY_ROOT, SOURCE_ROOT, DATA_ROOT, CONFIG_ROOT, ARCHIVE_ROOT
from historical_provenance import assert_historical_hashes

import importlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = REPOSITORY_ROOT


def load(path, name):
    return importlib.import_module("ftim." + Path(path).stem)


SOLVER = load(SOURCE_ROOT / 'baseline.py', "scale_stability_test_solver")
MODELS = load(SOURCE_ROOT / 'spatial_multiscale_models.py', "scale_stability_test_models")
PROTOCOL = json.loads((
    CONFIG_ROOT / 'spatial_scale_stability_protocol.json'
).read_text(encoding="utf-8"))


class WeightedFiniteHorizonTests(unittest.TestCase):
    def test_weighted_laplacian_is_symmetric_conservative_psd(self):
        permeability = np.ones((12, 6))
        permeability[4:10, 3] = 25.0
        matrix = MODELS.weighted_finite_horizon_laplacian(
            permeability, 240.0, 120.0, 1.35, SOLVER,
            interaction_length_m=40.0, tempering_length_m=40.0)
        dense = matrix.toarray()
        np.testing.assert_allclose(dense, dense.T, rtol=0.0, atol=1.0e-15)
        np.testing.assert_allclose(dense.sum(axis=1), 0.0,
                                   rtol=0.0, atol=1.0e-12)
        self.assertGreaterEqual(np.linalg.eigvalsh(dense).min(), -1.0e-12)

    def test_physical_length_changes_cell_reach_with_grid(self):
        coarse = SOLVER.reflecting_riesz_matrix(12, 240.0, 1.35)
        fine = SOLVER.reflecting_riesz_matrix(24, 240.0, 1.35)
        coarse = MODELS.truncated_tempered_riesz_matrix(
            coarse, 240.0, 40.0, 40.0)
        fine = MODELS.truncated_tempered_riesz_matrix(
            fine, 240.0, 40.0, 40.0)
        coarse_reach = np.max(np.abs(np.argwhere(coarse[6] != 0) - 6))
        fine_reach = np.max(np.abs(np.argwhere(fine[12] != 0) - 12))
        self.assertGreater(fine_reach, coarse_reach)


class StabilityProtocolTests(unittest.TestCase):
    def test_truth_is_in_candidate_grid(self):
        truth = PROTOCOL["finite_truth"]
        self.assertIn(truth["order"], PROTOCOL["candidate_orders"])
        self.assertIn(truth["interaction_length_m"],
                      PROTOCOL["candidate_interaction_lengths_m"])

    def test_protocol_has_spatial_and_temporal_holdout(self):
        self.assertTrue(PROTOCOL["holdout_sensor_indices"])
        self.assertLess(PROTOCOL["train_time_max"], max(PROTOCOL["times"]))

    def test_local_grid_has_resource_and_accuracy_gates(self):
        gates = PROTOCOL["gates"]
        self.assertLess(gates["local_dof_fraction_of_fine_max"], 1.0)
        self.assertGreater(gates["local_holdout_error_fraction_of_fine_max"],
                           1.0)


if __name__ == "__main__":
    unittest.main()
