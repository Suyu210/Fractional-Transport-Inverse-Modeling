"""Unit tests for the resource-bounded spatial grid study."""

from __future__ import annotations

from ftim.paths import REPOSITORY_ROOT, SOURCE_ROOT, DATA_ROOT, CONFIG_ROOT, ARCHIVE_ROOT
from historical_provenance import assert_historical_hashes

import importlib
import hashlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.special import erf


ROOT = REPOSITORY_ROOT
SCRIPT = SOURCE_ROOT / 'validate_spatial_grid_direction.py'
RESULT_DIR = ARCHIVE_ROOT / 'spatial_grid_direction_20260816'
RESULT_FILE = RESULT_DIR / "grid_direction_results.json"
MODULE = importlib.import_module("ftim." + SCRIPT.stem)
from ftim import baseline as SOLVER


class CellAverageTests(unittest.TestCase):
    def test_gaussian_cell_average_preserves_truncated_integral(self):
        count, length, scale = 17, 100.0, 12.0
        average = MODULE.cell_average_gaussian(count, length, scale)
        numerical_integral = float(np.sum(average) * length / count)
        edge = length / (2.0 * np.sqrt(2.0) * scale)
        expected = float(scale * np.sqrt(2.0 * np.pi) * erf(edge))
        self.assertAlmostEqual(numerical_integral, expected, places=12)
        self.assertTrue(np.all(average >= 0.0))

    def test_fractional_and_integer_operators_conserve_closed_domain(self):
        parameters = SOLVER.Parameters(
            lx=120.0, ly=60.0, nx=12, ny=6, s_nf=1.5)
        field = np.outer(
            MODULE.cell_average_gaussian(12, 120.0, 20.0),
            MODULE.cell_average_gaussian(6, 60.0, 20.0))
        coefficient = np.ones_like(field)
        ordinary = SOLVER.ordinary_divergence(
            field, coefficient, parameters.lx / parameters.nx,
            parameters.ly / parameters.ny)
        fractional = SOLVER.RieszFlux(
            parameters).divergence_of_fractional_gradient(
                field,
                coefficient * np.sqrt(parameters.lx * parameters.ly) ** -0.5,
                1.5)
        self.assertLess(abs(float(np.sum(ordinary))), 1.0e-12)
        self.assertLess(abs(float(np.sum(fractional))), 1.0e-12)


class GridProtocolTests(unittest.TestCase):
    def test_current_grid_and_integer_limit_are_mandatory(self):
        protocol = json.loads((
            CONFIG_ROOT / 'spatial_grid_direction_protocol.json'
        ).read_text(encoding="utf-8"))
        grids = {(item["nx"], item["ny"])
                 for item in protocol["production_screen"]["grids"]}
        self.assertIn((10, 6), grids)
        self.assertIn(2.0,
                      protocol["production_screen"]["orders_each_grid"])
        maximum = protocol["production_screen"]["maximum_state_count"]
        self.assertTrue(all(4 * nx * ny <= maximum for nx, ny in grids))

    def test_direction_gates_require_detectable_output(self):
        protocol = json.loads((
            CONFIG_ROOT / 'spatial_grid_direction_protocol.json'
        ).read_text(encoding="utf-8"))
        gates = protocol["direction_gates"]
        self.assertGreater(gates["production_curve_relative_l2_min"], 0.0)
        self.assertGreater(
            gates["validation_rmse_relative_improvement_min"], 0.0)
        self.assertGreaterEqual(
            gates["fractional_signal_over_integer_grid_shift_min"], 1.0)


class GridArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        def reject_nonfinite(value):
            raise ValueError(f"Non-finite JSON value: {value}")

        cls.result = json.loads(
            RESULT_FILE.read_text(encoding="utf-8"),
            parse_constant=reject_nonfinite)

    def test_all_requested_resource_bounded_solves_succeeded(self):
        records = self.result["production_screen"]["records"]
        self.assertEqual(len(records), 12)
        self.assertTrue(all(item["success"] for item in records))
        self.assertLessEqual(max(item["state_count"] for item in records), 540)

    def test_direction_decision_matches_metric_gates(self):
        decision = self.result["direction_decision"]
        analysis = self.result["production_screen"]["analysis"]
        self.assertTrue(decision["small_scale_operator_grid_sensitive"])
        self.assertFalse(decision["bruteforce_production_refinement_value"])
        self.assertFalse(analysis["production_curve_detectability_gate"])
        self.assertFalse(analysis["validation_predictive_gate"])
        self.assertFalse(analysis["signal_over_grid_shift_gate"])

    def test_operator_screen_conserves_and_exceeds_materiality(self):
        screen = self.result["operator_screen"]
        self.assertEqual(screen["material_case_count"], screen["case_count"])
        for record in screen["records"]:
            self.assertLess(record["ordinary_conservation_residual"], 1.0e-12)
            self.assertLess(record["fractional_conservation_residual"], 1.0e-12)

    def test_fractional_signal_is_below_grid_shift(self):
        analysis = self.result["production_screen"]["analysis"]
        self.assertLess(
            analysis["finest_s1_5_signal_over_integer_grid_shift"], 0.01)
        finest = analysis["finest_completed_grid"]
        self.assertEqual((finest["nx"], finest["ny"]), (15, 9))

    def test_recorded_hashes_match_pre_refactor_manifest(self):
        assert_historical_hashes(self, self.result["provenance"]["files_sha256"])

    def test_expected_artifacts_exist(self):
        expected = {
            "grid_direction_results.json",
            "operator_grid_screen.csv", "production_grid_runs.csv",
            "production_fractional_contrasts.csv",
            "production_grid_comparison.png",
            "operator_grid_sensitivity.png", "grid_runtime_scaling.png",
        }
        self.assertTrue(expected.issubset(
            {path.name for path in RESULT_DIR.iterdir()}))


if __name__ == "__main__":
    unittest.main()
