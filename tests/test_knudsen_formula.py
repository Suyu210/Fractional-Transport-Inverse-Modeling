"""Regression tests for the project Knudsen constitutive convention."""

from __future__ import annotations

from ftim.paths import REPOSITORY_ROOT, SOURCE_ROOT, DATA_ROOT, CONFIG_ROOT, ARCHIVE_ROOT
from historical_provenance import assert_historical_hashes

import importlib
import sys
import unittest
from pathlib import Path

import numpy as np


SCRIPT = SOURCE_ROOT / "baseline.py"
MODULE = importlib.import_module("ftim." + SCRIPT.stem)


class KnudsenFormulaTests(unittest.TestCase):
    def setUp(self):
        self.parameters = MODULE.Parameters(nx=2, ny=2)
        self.model = MODULE.FourEquationModel(self.parameters)

    def expected(self, phi, permeability):
        p = self.parameters
        return (16.0 / 3.0 * np.power(phi, -1.0 / 3.0)
                * np.sqrt(permeability * p.gas_constant * p.temperature
                          / (np.pi * p.molar_mass)))

    def test_matches_source_equations_4_10_and_4_20(self):
        for phi, permeability in (
                (0.01, self.parameters.k_ke0),
                (0.03, self.parameters.k_ma0)):
            actual = self.model.knudsen(phi, permeability)
            self.assertAlmostEqual(actual, self.expected(phi, permeability))

    def test_porosity_scaling_has_negative_one_third_exponent(self):
        phi = np.array([0.01, 0.02, 0.04])
        actual = self.model.knudsen(phi, self.parameters.k_ke0)
        ratio = actual[1:] / actual[:-1]
        np.testing.assert_allclose(ratio, 2.0 ** (-1.0 / 3.0), rtol=1e-14)

    def test_correction_ratio_against_legacy_positive_exponent(self):
        for phi in (0.01, 0.03):
            corrected = self.model.knudsen(phi, self.parameters.k_ke0)
            p = self.parameters
            legacy = (16.0 / 3.0 * np.power(phi, 1.0 / 3.0)
                      * np.sqrt(self.parameters.k_ke0 * p.gas_constant
                                * p.temperature / (np.pi * p.molar_mass)))
            self.assertAlmostEqual(corrected / legacy, phi ** (-2.0 / 3.0))


if __name__ == "__main__":
    unittest.main()
