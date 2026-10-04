
from ftim.paths import REPOSITORY_ROOT, SOURCE_ROOT, DATA_ROOT, CONFIG_ROOT, ARCHIVE_ROOT
from historical_provenance import assert_historical_hashes
import hashlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = REPOSITORY_ROOT
RESULT_DIR = ARCHIVE_ROOT / 'fractional_value_validation_20260816'
RESULT_FILE = RESULT_DIR / "validation_results.json"


def sha256(path):
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


class FractionalValueArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = RESULT_FILE.read_text(encoding="utf-8")

        def reject_nonfinite(value):
            raise ValueError(f"Non-finite JSON constant: {value}")

        cls.result = json.loads(raw, parse_constant=reject_nonfinite)

    def test_data_and_resampling_counts_are_complete(self):
        audit = self.result["data_audit"]
        self.assertEqual(audit["observation_count"], 25)
        self.assertEqual(audit["primary_training_count"], 17)
        self.assertEqual(audit["primary_post_split_count"], 8)
        bootstrap = self.result["bootstrap"]
        self.assertEqual(bootstrap["requested_replicates"], 120)
        self.assertEqual(bootstrap["successful_replicates"], 120)
        self.assertEqual(bootstrap["failure_count"], 0)

    def test_model_counts_and_decision_gates_are_consistent(self):
        primary = self.result["reduced_model_evidence"]["primary"]
        self.assertEqual(
            primary["single_integer"]["training"]["fitted_parameter_count"],
            2)
        self.assertEqual(
            primary["single_caputo"]["training"]["fitted_parameter_count"],
            3)
        self.assertEqual(
            primary["biexponential_integer"]["training"]["fitted_parameter_count"],
            4)
        decision = self.result["value_decision"]
        self.assertTrue(decision["field_reduced_model_gate"])
        self.assertTrue(decision["synthetic_positive_gate"])
        self.assertTrue(decision["synthetic_negative_gate"])
        self.assertFalse(decision["pde_nf_only_gate"])

    def test_synthetic_stress_levels_have_no_fit_failures(self):
        controls = self.result["synthetic_controls"]
        for scenario in controls.values():
            self.assertEqual(scenario["primary_noise_sigma_log"], 0.18)
            self.assertEqual(len(scenario["noise_levels"]), 3)
            for level in scenario["noise_levels"].values():
                self.assertEqual(level["replicates"], 120)
                self.assertEqual(level["fit_failure_count"], 0)

    def test_nf_integer_limit_matches_integer_baseline(self):
        pde = self.result["pde_evidence"]
        integer = np.asarray(pde["baseline_integer"]["prediction"])
        nested = next(item for item in pde["nf_only_profile"]
                      if item["s_nf"] == 2.0)
        self.assertTrue(nested["success"])
        np.testing.assert_allclose(nested["prediction"], integer,
                                   rtol=0.0, atol=1.0e-12)

    def test_numerical_refinement_is_stable(self):
        convergence = self.result["numerical_convergence"]
        coarse = next(item for item in convergence if item["dt_day"] == 2.0)
        self.assertLess(abs(coarse["alpha_difference_from_dt_0_5"]), 0.002)
        self.assertLess(abs(
            coarse["validation_log_rmse_relative_difference_from_dt_0_5"]),
            0.01)

    def test_recorded_hashes_match_pre_refactor_manifest(self):
        assert_historical_hashes(self, self.result["provenance"]["files_sha256"])

    def test_expected_delivery_files_exist(self):
        expected = {
            "validation_results.json", "rolling_predictions.csv",
            "alpha_profile.csv", "pde_nf_profile.csv",
            "pde_common_sensitivity.csv", "reduced_primary_comparison.png",
            "alpha_profile.png", "synthetic_alpha_recovery.png",
        }
        self.assertTrue(expected.issubset(
            {path.name for path in RESULT_DIR.iterdir()}))


if __name__ == "__main__":
    unittest.main()
