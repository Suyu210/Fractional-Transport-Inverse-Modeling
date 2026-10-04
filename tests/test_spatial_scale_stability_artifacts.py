"""Artifact contract tests for spatial scale stability results."""

from __future__ import annotations

from ftim.paths import REPOSITORY_ROOT, SOURCE_ROOT, DATA_ROOT, CONFIG_ROOT, ARCHIVE_ROOT
from historical_provenance import assert_historical_hashes

import hashlib
import json
import unittest
from pathlib import Path


ROOT = REPOSITORY_ROOT
OUT = ARCHIVE_ROOT / 'spatial_scale_stability_20260817'
RESULT_FILE = OUT / "spatial_scale_stability_results.json"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class SpatialScaleStabilityArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = json.loads(
            RESULT_FILE.read_text(encoding="utf-8"),
            parse_constant=lambda token: (_ for _ in ()).throw(
                ValueError(f"non-finite JSON token: {token}")),
        )

    def test_expected_artifacts_exist(self):
        expected = {
            "spatial_scale_stability_results.json",
            "selection_replicates.csv",
            "resolution_summary.csv",
            "synthetic_parameter_grid_stability.png",
            "synthetic_holdout_by_resolution.png",
            "barnett_selected_order_by_grid.png",
        }
        self.assertTrue(expected.issubset({path.name for path in OUT.iterdir()}))

    def test_experiment_matrix_is_complete(self):
        synthetic = self.results["synthetic"]
        self.assertEqual(
            {"uniform_12x6", "uniform_24x12", "uniform_48x24",
             "local_12x6_on_48x24", "uniform_64x32_self_check"},
            set(synthetic["resolution_meta"]),
        )
        for truth in synthetic["truth_cases"].values():
            self.assertEqual(set(synthetic["resolution_meta"]),
                             set(truth["summaries"]))

    def test_decision_matches_gate_values(self):
        analysis = self.results["synthetic_gate_analysis"]
        expected = ("PASS" if analysis["all_synthetic_gates_pass"]
                    else "FAIL")
        self.assertEqual(
            expected,
            self.results["decision"]["synthetic_finite_horizon_grid_stability"],
        )
        self.assertFalse(
            self.results["barnett_existing_grid_evidence"][
                "field_confirmation"])

    def test_self_grid_control_recovers_exact_finite_candidate(self):
        summary = self.results["synthetic"]["truth_cases"][
            "finite_truth"]["summaries"]["uniform_64x32_self_check"]
        top = summary["noise_free_top_candidates"][0]
        self.assertEqual("finite_s1.35_l40m", top["id"])
        self.assertLess(top["train_rmse"], 1.0e-12)
        self.assertLess(top["holdout_rmse"], 1.0e-12)

    def test_recorded_hashes_match_pre_refactor_manifest(self):
        assert_historical_hashes(self, self.results["provenance"]["files_sha256"])


if __name__ == "__main__":
    unittest.main()
