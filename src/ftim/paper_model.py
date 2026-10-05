"""The constitutive convention used for the delivered paper's Figure 2.

The paper calculation uses a positive one-third porosity power in its Knudsen
coefficient. All spatial operators, exchange, storage, well coupling and BDF
integration are shared with the four-continuum solver. The later negative-power
comparison remains available separately in ``ftim.baseline``.
"""

import json

import numpy as np

from .baseline import FourEquationModel, Parameters
from .paths import DATA_ROOT


class PaperFourEquationModel(FourEquationModel):
    def knudsen(self, phi, permeability):
        """Evaluate the paper solver's positive-power Knudsen coefficient."""
        p = self.p
        return (16.0 / 3.0 * np.cbrt(phi)
                * np.sqrt(permeability * p.gas_constant * p.temperature
                          / (np.pi * p.molar_mass)))


def load_paper_cases():
    """Build the three paper variants from their rounded tabulated parameters."""
    config = json.loads((DATA_ROOT / "paper_parameters.json").read_text(encoding="utf-8"))
    models = {}
    for name, case in config["models"].items():
        parameters = Parameters(**(config["common_parameters"] | case["parameters"]))
        models[name] = PaperFourEquationModel(parameters, **case["operators"])
    return config, models
