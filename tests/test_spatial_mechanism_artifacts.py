
from ftim.paths import REPOSITORY_ROOT, SOURCE_ROOT, DATA_ROOT, CONFIG_ROOT, ARCHIVE_ROOT
from historical_provenance import assert_historical_hashes
import hashlib
import json
import unittest
from pathlib import Path


ROOT = REPOSITORY_ROOT
OUT = ARCHIVE_ROOT / 'spatial_mechanism_direction_20260816'
RESULT_FILE = OUT / "spatial_mechanism_results.json"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class SpatialMechanismArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = json.loads(
            RESULT_FILE.read_text(encoding="utf-8"),
            parse_constant=lambda token: (_ for _ in ()).throw(
                ValueError(f"non-finite JSON token: {token}")),
        )

    def test_expected_artifacts_exist(self):
        expected = {
            "spatial_mechanism_results.json",
            "barnett_finite_horizon_runs.csv",
            "spatial_selection_experiments.csv",
            "multiscale_realizations.csv",
            "barnett_finite_horizon_screen.png",
            "spatial_data_selection_rates.png",
            "multiscale_model_errors.png",
            "multiscale_example_transients.png",
        }
        self.assertEqual(expected, {path.name for path in OUT.iterdir()
                                    if path.name in expected})

    def test_all_full_pde_cases_succeeded(self):
        records = self.results["full_pde_barnett_screen"]
        self.assertEqual(7, len(records))
        self.assertTrue(all(record["success"] for record in records))
        self.assertEqual(
            {"integer", "global_riesz", "truncated_30_5m",
             "truncated_61m", "truncated_122m", "tempered_61m",
             "truncated_tempered_61m"},
            {record["id"] for record in records},
        )

    def test_selection_experiment_matrix_is_complete(self):
        records = self.results["synthetic_spatial_data"]["selection_records"]
        self.assertEqual(12, len(records))
        self.assertTrue(all(record["replicates"] == 120 for record in records))
        self.assertEqual(
            {"global", "truncated_tempered_40_7m"},
            {record["truth_id"] for record in records},
        )
        self.assertEqual(
            {"well_rate_only", "pressure_interference",
             "pressure_plus_tracer"},
            {record["role"] for record in records},
        )

    def test_multiscale_realization_matrix_is_complete(self):
        records = self.results["multiscale_screen"]["records"]
        self.assertEqual(48, len(records))
        self.assertEqual(12, len({record["seed"] for record in records}))
        self.assertEqual(
            {"fine_reference", "naive_block_average",
             "global_flux_closure", "nf_hf_local_refinement"},
            {record["model"] for record in records},
        )

    def test_decisions_match_strict_gates(self):
        spatial = self.results["synthetic_spatial_data"]["analysis"]
        multiscale = self.results["multiscale_screen"]["analysis"]
        decision = self.results["direction_decision"]
        self.assertTrue(spatial["finite_truth_spatial_gate"])
        self.assertTrue(spatial["global_truth_spatial_negative_control_gate"])
        self.assertTrue(spatial["spatial_data_increment_gate"])
        self.assertTrue(multiscale["local_refinement_value_gate"])
        self.assertEqual(1.0,
                         multiscale["local_pressure_sensor_pairwise_win_rate"])
        self.assertEqual(1.0,
                         multiscale["local_tracer_sensor_pairwise_win_rate"])
        self.assertGreaterEqual(
            multiscale["local_tracer_producer_pairwise_win_rate"], 0.9)
        self.assertEqual("GO_PROTOTYPE",
                         decision["finite_horizon_operator_direction"])
        self.assertEqual("GO_PROTOTYPE",
                         decision["nf_hf_local_refinement_direction"])
        self.assertEqual(
            "NO_GO_AS_STANDALONE",
            decision["global_piecewise_constant_flux_closure_direction"],
        )
        self.assertEqual(
            "REQUIRED_AND_HIGH_VALUE",
            decision["spatial_pressure_tracer_data_direction"],
        )

    def test_recorded_hashes_match_pre_refactor_manifest(self):
        assert_historical_hashes(self, self.results["provenance"]["files_sha256"])


if __name__ == "__main__":
    unittest.main()
