"""Artifact integrity for the staged time-fractional validation."""

from __future__ import annotations

from ftim.paths import REPOSITORY_ROOT, SOURCE_ROOT, DATA_ROOT, CONFIG_ROOT, ARCHIVE_ROOT
from historical_provenance import assert_historical_hashes

import hashlib
import json
import unittest
from pathlib import Path


ROOT = REPOSITORY_ROOT
OUT = ARCHIVE_ROOT / 'time_fractional_staged_20260818'
RESULTS = OUT / "time_fractional_staged_results.json"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class StagedTimeFractionalArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = json.loads(RESULTS.read_text(encoding="utf-8"))

    def test_data_and_model_matrix_are_complete(self):
        audit = self.results["data_audit"]
        self.assertEqual(audit["observation_count"], 25)
        self.assertEqual(audit["training_count"], 17)
        self.assertEqual(audit["post_800_development_count"], 8)
        self.assertEqual(len(self.results["model_scores"]), 18)
        profiles = {item["spatial_profile_id"]
                    for item in self.results["model_scores"]}
        self.assertEqual(profiles,
                         {"S0_integer_space", "S1_fixed_nf_space"})

    def test_alpha_profile_returns_to_integer_limit(self):
        for analysis in self.results["spatial_profile_analyses"].values():
            self.assertEqual(analysis["best_constrained_fractional_alpha"],
                             0.95)
            self.assertEqual(analysis[
                "overall_profile_selected_alpha_including_integer"], 1.0)
            self.assertFalse(analysis[
                "constrained_fractional_training_log_sse_improves_same_tau"])
            self.assertFalse(analysis["selected_alpha_is_interior_noninteger"])
            self.assertFalse(analysis["development_gate"])

    def test_decision_separates_capability_development_and_confirmation(self):
        decision = self.results["decision"]
        self.assertTrue(decision["numerical_credibility_gate"])
        self.assertTrue(decision[
            "inherited_desorption_algorithm_capability_gate"])
        self.assertFalse(decision["time_only_development_gate"])
        self.assertFalse(decision[
            "time_increment_on_fixed_nf_space_gate"])
        self.assertEqual(decision["physical_confirmation"],
                         "NOT_ESTABLISHED_DATA_ABSENT")
        self.assertEqual(decision["direction"],
                         "HOLD_FIELD_CLAIM_RETAIN_CONTROLLED_TIME_MEMORY_RESEARCH")

    def test_fixed_nf_space_has_negligible_single_well_effect(self):
        effect = self.results["decision"]["spatial_condition_effect"]
        self.assertLess(effect["selected_integer_prediction_relative_l2"],
                        1.0e-6)
        self.assertLess(effect["selected_caputo_prediction_relative_l2"],
                        1.0e-6)

    def test_recorded_hashes_match_pre_refactor_manifest(self):
        assert_historical_hashes(self, self.results["provenance"]["files_sha256"])

    def test_expected_delivery_files_exist(self):
        expected = [
            "time_fractional_staged_results.json",
            "staged_model_scores.csv",
            "selected_model_predictions.csv",
            "stage_gates.csv",
            "alpha_profiles_by_fixed_space.png",
            "staged_model_matrix_predictions.png",
            "post800_time_increment_comparison.png",
        ]
        for name in expected:
            self.assertTrue((OUT / name).is_file(), name)


if __name__ == "__main__":
    unittest.main()
