"""Material and fluid properties.

Air properties are tabulated at 1 atm (Incropera et al., Fundamentals of Heat
and Mass Transfer, Table A.4) and interpolated linearly at the film
temperature.  Solid materials are isotropic; anisotropic materials (PCBs,
composites) must be given an effective conductivity by the user.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SIGMA = 5.670374419e-8  # Stefan-Boltzmann constant, W/m^2/K^4

# T [K], kinematic viscosity nu [m^2/s], conductivity k [W/m/K],
# thermal diffusivity alpha [m^2/s], Prandtl number
_AIR = np.array([
    # T      nu*1e6   k*1e3   alpha*1e6  Pr
    [250.0, 11.44, 22.3, 15.9, 0.720],
    [300.0, 15.89, 26.3, 22.5, 0.707],
    [350.0, 20.92, 30.0, 29.9, 0.700],
    [400.0, 26.41, 33.8, 38.3, 0.690],
    [450.0, 32.39, 37.3, 47.2, 0.686],
    [500.0, 38.79, 40.7, 56.7, 0.684],
    [600.0, 52.69, 46.9, 76.9, 0.685],
    [700.0, 68.10, 52.4, 99.6, 0.695],
])
AIR_T_RANGE = (float(_AIR[0, 0]), float(_AIR[-1, 0]))


@dataclass
class FluidProps:
    k: float
    nu: float
    alpha: float
    Pr: float
    beta: float
    in_range: bool = True


class Fluid:
    """Air by default, or constant user-supplied properties."""

    def __init__(self, spec=None):
        self.user = spec not in (None, "air")
        self.spec = spec

    def props(self, T_film: float) -> FluidProps:
        if self.user:
            s = self.spec
            return FluidProps(s["k"], s["nu"], s["alpha"], s["Pr"],
                              s.get("beta", 1.0 / max(T_film, 1.0)), True)
        T = float(np.clip(T_film, *AIR_T_RANGE))
        row = np.array([np.interp(T, _AIR[:, 0], _AIR[:, c]) for c in range(1, 5)])
        return FluidProps(
            k=row[1] * 1e-3, nu=row[0] * 1e-6, alpha=row[2] * 1e-6, Pr=row[3],
            beta=1.0 / T_film,  # ideal gas
            in_range=AIR_T_RANGE[0] <= T_film <= AIR_T_RANGE[1],
        )


@dataclass
class Material:
    name: str
    k: float      # W/m/K
    rho: float    # kg/m^3
    cp: float     # J/kg/K

    @property
    def alpha(self) -> float:
        return self.k / (self.rho * self.cp)


# Room-temperature values (Incropera Table A.1 / typical datasheets).
MATERIALS = {
    "aluminium_pure": Material("aluminium_pure", 237.0, 2702.0, 903.0),
    "aluminium_6061": Material("aluminium_6061", 167.0, 2700.0, 896.0),
    "copper": Material("copper", 401.0, 8933.0, 385.0),
    "steel_carbon": Material("steel_carbon", 60.5, 7854.0, 434.0),
    "stainless_304": Material("stainless_304", 14.9, 7900.0, 477.0),
    "titanium_6al4v": Material("titanium_6al4v", 6.7, 4430.0, 526.0),
    "fr4": Material("fr4", 0.3, 1850.0, 1100.0),
    "abs": Material("abs", 0.17, 1050.0, 1300.0),
    "glass": Material("glass", 1.4, 2500.0, 750.0),
}


def get_material(spec) -> tuple[Material, bool]:
    """Return (material, user_defined)."""
    if isinstance(spec, str):
        key = spec.lower()
        if key not in MATERIALS:
            raise ValueError(f"Unknown material '{spec}'. Known: {sorted(MATERIALS)}")
        return MATERIALS[key], False
    return Material(spec.get("name", "user"), float(spec["k"]), float(spec["rho"]),
                    float(spec["cp"])), True
