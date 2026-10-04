"""Contracts for staged fixed-spatial kerogen time-memory validation."""

from __future__ import annotations

from ftim.paths import REPOSITORY_ROOT, SOURCE_ROOT, DATA_ROOT, CONFIG_ROOT, ARCHIVE_ROOT
from historical_provenance import assert_historical_hashes

from dataclasses import replace
import importlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = REPOSITORY_ROOT


def load(path, name):
    return importlib.import_module("ftim." + Path(path).stem)


STAGED = load(SOURCE_ROOT / 'validate_time_fractional_staged.py',
              "time_fractional_staged_test_module")
PROTOCOL = json.loads((
    CONFIG_ROOT / 'time_fractional_staged_protocol.json'
).read_text(encoding="utf-8"))
COMMON = json.loads((
    ARCHIVE_ROOT / 'barnett_knudsen_fixed_strict_20260815' / 'rerun_metrics.json'
).read_text(encoding="utf-8"))["integer_parameters"]


class StagedProtocolTests(unittest.TestCase):
    def test_only_one_time_structure_dimension_is_optimized(self):
        policy = PROTOCOL["parameter_policy"]
        self.assertEqual(policy["time_optimization_dimension"], 1)
        self.assertEqual(policy["time_optimization_variable"], "alpha_ke")
        self.assertEqual(policy["s_ke"], 2.0)
        self.assertEqual(policy["s_ma"], 2.0)

    def test_spatial_profiles_isolate_nf_only(self):
        profiles = PROTOCOL["full_pde"]["spatial_profiles"]
        self.assertEqual([item["id"] for item in profiles],
                         ["S0_integer_space", "S1_fixed_nf_space"])
        self.assertFalse(profiles[0]["fractional_nf_pressure"])
        self.assertTrue(profiles[1]["fractional_nf_pressure"])
        self.assertEqual(profiles[1]["s_nf"], 1.5)

    def test_time_cases_have_strong_integer_controls(self):
        cases = STAGED.build_time_cases(PROTOCOL["full_pde"])
        integer_ids = {item["id"] for item in cases
                       if item["family"] == "integer"}
        self.assertIn("instantaneous_equilibrium", integer_ids)
        self.assertIn("single_integer_same_tau", integer_ids)
        self.assertIn("single_integer_best_tau", integer_ids)
        self.assertIn("biexponential_integer", integer_ids)
        caputo = [item for item in cases if item["family"] == "caputo"]
        self.assertEqual(len(caputo), 5)
        self.assertTrue(all(item["parameter_count"] == 3 for item in caputo))

    def test_data_split_is_17_training_and_8_development(self):
        field_t, _ = STAGED.load_field_data()
        training = field_t <= PROTOCOL["data"]["training_end_day"]
        self.assertEqual(int(training.sum()), 17)
        self.assertEqual(int((~training).sum()), 8)


class FixedNFConservationTests(unittest.TestCase):
    def test_time_memory_preserves_internal_balance_with_fixed_nf_space(self):
        parameters = replace(
            STAGED.solver.Parameters(**COMMON), nx=3, ny=2,
            s_ke=2.0, s_ma=2.0, s_nf=1.5)
        base = STAGED.solver.FourEquationModel(
            parameters, fractional_pressure=False,
            fractional_diffusion=False, fractional_nf_pressure=True)
        population = STAGED.memory.SorptionPopulation(1.0, 0.65, 83.0)
        model = STAGED.memory.KerogenMemoryPDE(
            base, STAGED.solver, (population,))
        rng = np.random.default_rng(818)
        m = base.m0 * (0.84 + 0.12 * rng.random((4,) + base.shape))
        adsorbed = base.constitutive_state(m)["m_mu"][None, :, :]
        rhs, well = model.rhs(m, adsorbed, disable_well=True)
        self.assertEqual(float(well.sum()), 0.0)
        self.assertLess(abs(float(rhs.sum())), 1.0e-11)


if __name__ == "__main__":
    unittest.main()
