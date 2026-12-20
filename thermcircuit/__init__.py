"""thermcircuit: lumped thermal networks from surface meshes, with validity checks."""
from .case import Case
from .model import ThermalModel
from .report import write_outputs

__version__ = "0.1.0"
__all__ = ["Case", "ThermalModel", "write_outputs"]
