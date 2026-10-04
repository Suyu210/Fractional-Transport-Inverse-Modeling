"""Numerical and contract tests for the reduced Caputo model."""

from __future__ import annotations

from ftim.paths import REPOSITORY_ROOT, SOURCE_ROOT, DATA_ROOT, CONFIG_ROOT, ARCHIVE_ROOT
from historical_provenance import assert_historical_hashes

import importlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.special import erfcx


ROOT = REPOSITORY_ROOT
MODULE_PATH = SOURCE_ROOT / 'fractional_reduced_model.py'
MODULE = importlib.import_module("ftim." + MODULE_PATH.stem)


class CaputoL1Tests(unittest.TestCase):
    def test_integer_limit_is_backward_euler(self):
        actual = MODULE.caputo_relaxation_l1(1.0, 20.0, 10.0, 1.0)
        expected = (1.0 / 1.05) ** np.arange(11)
        np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=0.0)

    def test_half_order_converges_on_observation_window(self):
        errors = []
        for dt in (2.0, 1.0, 0.5):
            actual = MODULE.caputo_relaxation_l1(0.5, 10.0, 20.0, dt)
            times = np.arange(actual.size) * dt
            expected = erfcx(np.sqrt(times / 10.0))
            observed_window = times >= 8.0
            errors.append(float(np.max(
                np.abs(actual[observed_window] - expected[observed_window]))))
        self.assertLess(errors[-1], errors[0])
        self.assertLess(errors[-1], 0.005)

    def test_relaxation_is_nonnegative_and_monotone(self):
        for alpha in (0.25, 0.5, 0.8, 1.0):
            values = MODULE.caputo_relaxation_l1(alpha, 80.0, 300.0, 1.0)
            self.assertTrue(np.all(values >= 0.0))
            self.assertTrue(np.all(np.diff(values) <= 1.0e-13))

    def test_single_caputo_nests_integer_model(self):
        times = np.array([0.0, 8.0, 30.0, 100.0])
        integer_raw = np.log([3.0, 90.0])
        caputo_raw = np.r_[integer_raw, 1.0]
        integer = MODULE.predict_reduced("single_integer", integer_raw, times)
        caputo = MODULE.predict_reduced("single_caputo", caputo_raw, times)
        np.testing.assert_allclose(caputo, integer, rtol=0.0, atol=0.0)


class ParameterGovernanceTests(unittest.TestCase):
    def test_registry_counts_match_code_and_numerical_parameters_are_fixed(self):
        registry_path = CONFIG_ROOT / 'parameter_registry_fractional_value.json'
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
        mapping = {
            "reduced_single_exponential": "single_integer",
            "reduced_biexponential": "biexponential_integer",
            "reduced_single_caputo": "single_caputo",
        }
        for registry_name, code_name in mapping.items():
            self.assertEqual(
                len(registry["models"][registry_name]["free_parameters"]),
                MODULE.MODEL_PARAMETER_COUNTS[code_name])
        numerical = [item for item in registry["parameters"] if item["numerical"]]
        self.assertTrue(numerical)
        self.assertTrue(all(not item["count_in_ic"] for item in numerical))


if __name__ == "__main__":
    unittest.main()
