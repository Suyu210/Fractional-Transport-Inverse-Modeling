"""Integrity tests for the complete-PDE kerogen memory delivery."""

from __future__ import annotations

from ftim.paths import REPOSITORY_ROOT, SOURCE_ROOT, DATA_ROOT, CONFIG_ROOT, ARCHIVE_ROOT
from historical_provenance import assert_historical_hashes

import hashlib
import json
import unittest
from pathlib import Path


ROOT = REPOSITORY_ROOT
OUT = ARCHIVE_ROOT / 'ke_time_memory_pde_20260816'
RESULTS = OUT / "ke_time_memory_pde_results.json"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class KerogenMemoryArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = json.loads(RESULTS.read_text(encoding="utf-8"))

    def test_data_boundary_is_explicit(self):
        audit = self.results["data_audit"]
        self.assertEqual(audit["barnett_observations"], 25)
        self.assertEqual(audit["training_observations"], 17)
        self.assertEqual(audit["post_800_development_observations"], 8)
        self.assertEqual(audit["real_new_well_records"], 0)
        self.assertEqual(audit["real_pressure_transient_records"], 0)
        self.assertEqual(audit["real_desorption_records"], 0)
        self.assertEqual(self.results["decision"]["physical_confirmation"],
                         "NOT_ESTABLISHED_DATA_ABSENT")

    def test_complete_pde_matrix_and_numerics_are_complete(self):
        pde = self.results["complete_pde"]
        self.assertEqual(len(pde["primary_runs"]), 4)
        self.assertEqual(len(pde["new_well_runs"]), 4)
        self.assertEqual(len(pde["local_identifiability_records"]), 5)
        self.assertEqual(len(pde["numerical_convergence_records"]), 3)
        for run in pde["primary_runs"] + pde["new_well_runs"]:
            self.assertTrue(run["success"])
            self.assertLessEqual(run["max_scaled_residual"], 1.0e-4)
            self.assertLessEqual(
                run["max_global_mass_balance_relative_residual"], 1.0e-5)
        self.assertTrue(all(pde["numerical_analysis"].values()))

    def test_positive_and_negative_confirmation_controls_are_complete(self):
        records = self.results["desorption_experiment"]["records"]
        self.assertEqual(len(records), 4)
        self.assertTrue(all(item["successful_replicates"] == 120
                            for item in records))
        analysis = self.results["desorption_experiment"]["analysis"]
        self.assertGreaterEqual(
            analysis["positive_caputo_selection_rate"], 0.8)
        self.assertLessEqual(
            analysis["positive_median_alpha_absolute_error"], 0.1)
        self.assertLessEqual(
            analysis["negative_caputo_false_positive_rate"], 0.1)

    def test_decisions_match_recorded_evidence(self):
        decision = self.results["decision"]
        self.assertTrue(decision[
            "barnett_declared_biexponential_comparator_gate"])
        self.assertFalse(decision[
            "barnett_omnibus_integer_superiority_gate"])
        self.assertTrue(decision[
            "desorption_confirmation_capability_gate"])
        self.assertFalse(decision[
            "new_well_pressure_confirmation_capability_gate"])
        self.assertEqual(decision["ke_time_memory_next_stage_direction"],
                         "REVISE_BEFORE_REAL_CONFIRMATION")

    def test_recorded_hashes_match_pre_refactor_manifest(self):
        assert_historical_hashes(self, self.results["provenance"]["files_sha256"])

    def test_expected_delivery_files_exist(self):
        expected = [
            "ke_time_memory_pde_results.json",
            "barnett_complete_pde_models.csv",
            "barnett_complete_pde_predictions.csv",
            "pde_alpha_tau_local_surface.csv",
            "desorption_synthetic_controls.csv",
            "new_well_pressure_selection.csv",
            "pde_time_step_convergence.csv",
            "independent_desorption_data_template.csv",
            "new_well_pressure_data_template.csv",
            "barnett_complete_pde_memory.png",
            "pde_alpha_tau_local_surface.png",
            "desorption_confirmation_controls.png",
            "new_well_pressure_selection.png",
            "new_well_pressure_signatures.png",
            "pde_time_step_convergence.png",
        ]
        for name in expected:
            self.assertTrue((OUT / name).is_file(), name)


if __name__ == "__main__":
    unittest.main()
