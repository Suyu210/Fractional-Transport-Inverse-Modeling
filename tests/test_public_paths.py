"""Publication refactoring must not write into archived evidence."""

import importlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ftim import paths


class PublicPathTests(unittest.TestCase):
    def test_result_reads_prefer_fresh_file_and_fall_back_per_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(paths, "OUTPUT_ROOT", root / "outputs"), patch.object(paths, "ARCHIVE_ROOT", root / "archive"):
                self.assertEqual(paths.result_path("study", "result.json"), root / "archive/study/result.json")
                fresh = root / "outputs/study/result.json"
                fresh.parent.mkdir(parents=True)
                fresh.write_text("{}", encoding="utf-8")
                self.assertEqual(paths.result_path("study", "result.json"), fresh)
                self.assertEqual(paths.result_path("study", "another.json"), root / "archive/study/another.json")

    def test_all_experiment_outputs_are_outside_archive(self):
        modules = ("rerun_knudsen_fixed", "validate_fractional_value", "validate_ke_time_memory_pde",
                   "validate_spatial_grid_direction", "validate_spatial_mechanism_directions",
                   "validate_spatial_scale_stability", "validate_time_fractional_staged")
        for name in modules:
            with self.subTest(module=name):
                module = importlib.import_module("ftim." + name)
                self.assertTrue(module.OUT.is_relative_to(paths.OUTPUT_ROOT))
                self.assertFalse(module.OUT.is_relative_to(paths.ARCHIVE_ROOT))


if __name__ == "__main__":
    unittest.main()
