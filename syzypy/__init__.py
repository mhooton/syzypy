"""syzypy: fit secondary eclipses of exoplanets, with linear baselines."""

from .fit import EclipseResult, fit_eclipse
from .model import eclipse_flux, visible_fraction
from .simulate import simulated_eclipse

__version__ = "0.0.1"

__all__ = ["fit_eclipse", "EclipseResult", "eclipse_flux", "visible_fraction",
           "simulated_eclipse"]
