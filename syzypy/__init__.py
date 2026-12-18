"""syzypy: fit transits and secondary eclipses of exoplanets."""

__version__ = "0.1.0.dev0"

from .data import LightCurve
from .fit import Fit
from .model import light_curve_model
from .priors import Fixed, LogUniform, Normal, TruncNormal, Uniform
from .results import Result
from .simulate import PLANET, simulated_eclipse, simulated_light_curve

__all__ = ["LightCurve", "Fit", "Result", "light_curve_model",
           "Fixed", "Uniform", "Normal", "TruncNormal", "LogUniform",
           "PLANET", "simulated_eclipse", "simulated_light_curve"]
