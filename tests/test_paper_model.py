"""Check the paper closure and its use of the shared conservative solver."""

import numpy as np

from ftim import baseline
from ftim.paper_model import PaperFourEquationModel, load_paper_cases


def test_paper_knudsen_has_positive_one_third_porosity_scaling():
    p = baseline.Parameters(nx=2, ny=2)
    model = PaperFourEquationModel(p)
    phi = np.array([0.01, 0.02, 0.04])
    diffusivity = model.knudsen(phi, p.k_ke0)
    np.testing.assert_allclose(diffusivity[1:] / diffusivity[:-1], 2.0 ** (1.0 / 3.0), rtol=1e-14)
    corrected = baseline.FourEquationModel(p).knudsen(phi, p.k_ke0)
    np.testing.assert_allclose(corrected / diffusivity, phi ** (-2.0 / 3.0), rtol=1e-14)


def test_paper_constitutive_state_uses_the_paper_coefficient():
    p = baseline.Parameters(nx=2, ny=2, s_ke=2.0, s_ma=2.0)
    model = PaperFourEquationModel(p)
    state = model.constitutive_state(np.full((4, p.nx, p.ny), model.m0))
    for domain in ("ke", "ma"):
        expected = (16.0 / 3.0 * np.cbrt(state[f"phi_{domain}"])
                    * np.sqrt(getattr(p, f"k_{domain}0") * p.gas_constant * p.temperature
                              / (np.pi * p.molar_mass)))
        np.testing.assert_allclose(state[f"d_{domain}_s"], expected, rtol=1e-14)


def test_paper_variant_shares_the_conservation_and_integration_methods():
    for method in ("constitutive_state", "transfer_terms", "four_rhs", "storage_jacobian",
                   "dm_dt_second", "log_rhs_day", "solve"):
        assert getattr(PaperFourEquationModel, method) is getattr(baseline.FourEquationModel, method)


def test_paper_cases_use_the_tabulated_well_connections_and_common_parameters():
    config, cases = load_paper_cases()
    assert config["solver"]["paper_max_step_day"] == 2.0
    expected_wi = {"integer": 2.3265e-4, "diffusion_fractional": 1.9526e-4,
                   "full_fractional": 1.9528e-4}
    for name, model in cases.items():
        assert (model.p.nx, model.p.ny, model.p.end_day) == (10, 6, 800.0)
        assert model.p.k_nf0 == 8.3872e-18
        assert model.p.phi_nf0 == 0.041742
        assert model.p.well_index_multiplier == expected_wi[name]
        assert model.p.usrd_boundary_transfer_m_s == 0.0
