"""Mathematical and numerical contracts for kerogen time memory."""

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


SOLVER = load(SOURCE_ROOT / 'baseline.py', "ke_memory_test_solver")
MEMORY = load(SOURCE_ROOT / 'ke_time_memory_pde.py', "ke_memory_test_module")
COMMON = json.loads((
    ARCHIVE_ROOT / 'barnett_knudsen_fixed_strict_20260815' / 'rerun_metrics.json'
).read_text(encoding="utf-8"))["integer_parameters"]


def make_model(populations=(), nx=2, ny=2):
    parameters = replace(SOLVER.Parameters(**COMMON), nx=nx, ny=ny,
                         s_ke=2.0, s_ma=2.0, s_nf=2.0)
    base = SOLVER.FourEquationModel(
        parameters, fractional_pressure=False, fractional_diffusion=False)
    return MEMORY.KerogenMemoryPDE(base, SOLVER, populations), base


class CaputoEmbeddingTests(unittest.TestCase):
    def test_l1_integer_limit_is_backward_difference(self):
        np.testing.assert_array_equal(
            MEMORY.caputo_l1_weights(1.0, 5),
            np.array([1.0, 0.0, 0.0, 0.0, 0.0]))

    def test_alpha_one_adsorption_step_is_backward_euler(self):
        population = MEMORY.SorptionPopulation(1.0, 1.0, 80.0)
        model, base = make_model((population,))
        m = np.full((4,) + base.shape, base.m0 * 0.9)
        previous = np.full((1,) + base.shape, base.max_adsorbed * 0.8)
        actual = model._adsorbed_candidate(
            m, previous, [[]], step=1, dt_day=5.0,
            weights=[MEMORY.caputo_l1_weights(1.0, 1)])
        equilibrium = base.constitutive_state(m)["m_mu"]
        expected = (equilibrium + (80.0 / 5.0) * previous[0]) / 17.0
        np.testing.assert_allclose(actual[0], expected, rtol=1.0e-14)

    def test_dynamic_equilibrium_storage_matches_original_inventory(self):
        population = MEMORY.SorptionPopulation(1.0, 0.65, 80.0)
        dynamic, base = make_model((population,))
        equilibrium, _ = make_model(())
        m = np.full((4,) + base.shape, base.m0 * 0.92)
        adsorbed = base.constitutive_state(m)["m_mu"][None, :, :]
        np.testing.assert_allclose(
            dynamic.storage(m, adsorbed), equilibrium.storage(m),
            rtol=0.0, atol=0.0)

    def test_internal_fluxes_and_transfers_cancel_globally(self):
        population = MEMORY.SorptionPopulation(1.0, 0.65, 80.0)
        model, base = make_model((population,), nx=3, ny=2)
        rng = np.random.default_rng(18)
        m = base.m0 * (0.85 + 0.1 * rng.random((4,) + base.shape))
        adsorbed = base.constitutive_state(m)["m_mu"][None, :, :]
        rhs, well = model.rhs(m, adsorbed, disable_well=True)
        self.assertEqual(float(well.sum()), 0.0)
        self.assertLess(abs(float(rhs.sum())), 1.0e-12)

    def test_short_complete_pde_solve_is_credible(self):
        population = MEMORY.SorptionPopulation(1.0, 0.65, 80.0)
        model, _ = make_model((population,))
        result = model.solve(
            end_day=5.0, dt_day=5.0, max_nfev=250,
            residual_tolerance=1.0e-4)
        self.assertLessEqual(result.max_scaled_residual, 1.0e-4)
        self.assertLessEqual(
            result.max_global_mass_balance_relative_residual, 1.0e-5)
        self.assertTrue(np.all(np.isfinite(result.states)))
        self.assertTrue(np.all(result.rates >= 0.0))


class ProtocolTests(unittest.TestCase):
    def test_protocol_has_strong_integer_controls_and_real_data_boundary(self):
        protocol = json.loads((
            CONFIG_ROOT / 'ke_time_memory_pde_protocol.json'
        ).read_text(encoding="utf-8"))
        model_ids = {item["id"] for item in protocol["full_pde"]["models"]}
        self.assertIn("single_integer_kinetic", model_ids)
        self.assertIn("biexponential_integer_kinetic", model_ids)
        self.assertIn("single_caputo_kinetic", model_ids)
        self.assertIn("not present", protocol["evidence_roles"][
            "real_independent_data"])


if __name__ == "__main__":
    unittest.main()
